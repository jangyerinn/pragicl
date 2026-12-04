"""
전체 파이프라인 오케스트레이션.

variant
  "prior"   : 제안 방법 — Calibration → Stage 1 환경 선택(임베딩 prior + 쿼리 + 통계 prior)
              → Stage 2 (semantic+ambiguity) + Hard Negative → RSA scoring(L0·S1 + prior cosine)
  "noprior" : baseline — 환경 선택 없이 전체 source pool에서 semantic similarity만으로 검색,
              hard negative 없음, p_cos 없음. S1은 두 조건 모두 같은 설정을 쓴다
              (RSA 채점 자체가 아니라 retrieval/prior의 효과만 비교하기 위해).
K = 0 인 "prior"는 Zero-shot Fallback (전체 pool + semantic retrieval + hard negative).
"""
from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import prompts, rsa
from .ambiguity import AmbiguityEstimator
from .config import FrameworkConfig
from .data import Environment, Exemplar, _stable_seed
from .backends.vl_inputs import load_image
from .multiturn import MultiTurnClarifier, MultiTurnResult
from .prior import compute_pragmatic_prior, prior_similarity
from .retrieval import (EmbeddingStore, env_prior, rank_environments,
                        retrieve_hard_negatives, retrieve_positives, text_prior)


@dataclass
class FoldContext:
    target: Environment
    sources: list[Environment]
    K: int
    calibration: list[Exemplar]
    target_prior: Optional[np.ndarray]          # VLM (image, command) 임베딩 prior
    target_text_prior: Optional[np.ndarray]     # calibration 명령 텍스트 임베딩 prior (p_cos용)
    source_priors: dict[str, np.ndarray]
    stat_sims: dict[str, float]                 # 통계 화용적 사전 유사도 (target ↔ source)
    env_ranking: list[tuple[str, float]]
    source_pool: list[Exemplar]
    by_env: dict[str, list[Exemplar]] = field(default_factory=dict)
    by_id: dict[str, Exemplar] = field(default_factory=dict)
    amb_of: dict[str, list[str]] = field(default_factory=dict)


class PragmaticPipeline:
    def __init__(self, cfg: FrameworkConfig, store: EmbeddingStore, scorer,
                 amb: AmbiguityEstimator, grounding=None, mt_scorer=None,
                 mt_max_pixels: Optional[int] = None, s1_scorer=None):
        self.cfg, self.store, self.scorer, self.amb = cfg, store, scorer, amb
        # RSA 화자(S1) 전용 모델. None이면 L0와 같은 모델. 지정하면 L0는 scorer, S1은 이 모델이 계산한다.
        self.s1_scorer = s1_scorer
        self.grounding = grounding   # GroundingStore | None
        # 멀티턴(Step 4) 전용 모델. None이면 채점 모델을 그대로 쓴다.
        # 지정하면 질문 생성·후보별 Yes 확률·자기응답·self-clarification을 모두 이 모델이 한다.
        self.mt_scorer = mt_scorer
        # 되묻기에서 장면을 다시 볼 때의 해상도. None이면 채점과 같은 해상도(기본 448×448 상한).
        # 크게 주면 "헷갈릴 때 더 자세히 다시 본다" (원본 1280×720 = 921,600 픽셀)
        self.mt_max_pixels = mt_max_pixels

    def _source_prior_exemplars(self, e: Environment, K: int) -> list[Exemplar]:
        k = self.cfg.source_prior_k
        if k is None:
            return e.exemplars
        if k == -1:      # target과 같은 조건: 서로 다른 장면에서 K개
            k = max(1, K)
        rng = random.Random(_stable_seed(self.cfg.seed, e.env_id, "src_prior"))
        by_scene = {}
        for x in e.exemplars:
            by_scene.setdefault(x.image_path or x.exemplar_id, x)
        picks = list(by_scene.values())
        rng.shuffle(picks)
        return picks[:k]

    # fold 준비: calibration + 환경 prior + 예시 모호성 태그
    def prepare_fold(self, target: Environment, sources: list[Environment], K: int,
                     calib_pool: list[Exemplar]) -> FoldContext:
        """calib_pool: data.split_environment 로 얻은 장면 단위 calibration pool (레이블 미사용)."""
        cfg = self.cfg
        calibration = calib_pool[:K]
        target_prior = env_prior(self.store, calibration) if K > 0 else None
        target_text_prior = text_prior(self.store, [x.command for x in calibration]) if K > 0 else None
        src_priors, by_env, stat_sims = {}, {}, {}
        tgt_stat = (compute_pragmatic_prior(calibration, use_labels=False,
                                            smoothing=cfg.stat_prior_smoothing) if K > 0 else None)
        for e in sources:
            src_priors[e.env_id] = env_prior(self.store, self._source_prior_exemplars(e, K))
            by_env[e.env_id] = e.exemplars
            if tgt_stat:
                src_stat = compute_pragmatic_prior(e.exemplars, use_labels=False,
                                                   smoothing=cfg.stat_prior_smoothing)
                stat_sims[e.env_id] = prior_similarity(tgt_stat, src_stat)
        ranking = (rank_environments(target_prior, src_priors, None, 0.0,
                                     stat_sims, cfg.stat_prior_weight)
                   if target_prior is not None else [])
        pool = [x for e in sources for x in e.exemplars]
        amb_of = {x.exemplar_id: self.amb.estimate(x.command)["types"] for x in pool}
        return FoldContext(target, sources, K, calibration, target_prior, target_text_prior,
                           src_priors, stat_sims, ranking, pool, by_env,
                           {x.exemplar_id: x for x in pool}, amb_of)

    # 단일턴: retrieval → L0 + S1 → L1 scoring
    def single_turn(self, query: Exemplar, candidates: list[str], fold: FoldContext,
                    variant: str = "prior") -> dict:
        cfg, t0 = self.cfg, time.time()
        q_img = self.store.image(query)
        q_mm = self.store.mm_vec(query)
        amb = self.amb.estimate(query.command)
        zero_shot = variant == "prior" and fold.target_prior is None

        if variant == "prior" and not zero_shot:
            ranking = rank_environments(fold.target_prior, fold.source_priors, q_mm,
                                        cfg.stage1_query_weight, fold.stat_sims,
                                        cfg.stat_prior_weight)
            selected = [e for e, _ in ranking[: cfg.stage1_top_envs]]
            pool = [x for e in selected for x in fold.by_env[e]]
            alpha, gamma = cfg.alpha, cfg.gamma
            use_hn = cfg.use_hard_negative
            prior_vec = fold.target_text_prior
            lam = cfg.lambda_logp
        else:
            ranking, selected = [], []
            pool = fold.source_pool
            alpha, gamma = 1.0, 0.0
            use_hn = cfg.use_hard_negative if zero_shot else False
            prior_vec, lam = None, 1.0

        mode = cfg.exemplar_mode
        if mode == "none":                      # 분석용: 예시 0개
            pos, use_hn = [], False
        elif mode == "random":                  # 분석용: source 전체에서 무작위 (질의별 고정 시드)
            rng = random.Random(_stable_seed(cfg.seed, query.exemplar_id, "rand_ex"))
            pos = [{"ex": x, "score": 0.0, "sem": 0.0, "amb": 0.0}
                   for x in rng.sample(fold.source_pool, min(cfg.n_positive, len(fold.source_pool)))]
            use_hn = False
        elif mode == "oracle":                  # 분석용 상한선: target 환경 자기 예시 (같은 장면 제외 → 정답 복사 방지)
            own = [x for x in fold.target.exemplars
                   if x.exemplar_id != query.exemplar_id
                   and (not x.image_path or x.image_path != query.image_path)]
            pos = retrieve_positives(q_mm, amb["types"], own, self.store, fold.amb_of,
                                     1.0, 0.0, cfg.n_positive)
            use_hn, selected = False, [fold.target.env_id]
        else:
            pos = retrieve_positives(q_mm, amb["types"], pool, self.store, fold.amb_of,
                                     alpha, gamma, cfg.n_positive)
        neg = []
        if use_hn:
            neg = retrieve_hard_negatives(self.store.text_vec(query.command),
                                          [p["ex"] for p in pos], fold.source_pool,
                                          self.store, cfg.n_negative,
                                          cfg.hn_sim_min, cfg.hn_sim_max, cfg.hn_allow_relaxed)

        env_name = selected[0] if selected else "other environments"
        pos_ex = [p["ex"] for p in pos]
        g_text = (self.grounding.text(cfg.grounding, query.image_path)
                  if self.grounding is not None and cfg.grounding != "none" else "")
        content = prompts.icl_content(env_name, pos_ex, [n["ex"] for n in neg],
                                      q_img, query.command, candidates, self.store.image, g_text)
        lps = self.scorer.candidate_logprobs(prompts.ICL_SYSTEM, content, candidates)
        s1_lps = None
        if cfg.use_s1 and cfg.s1_weight > 0:
            s1c = prompts.s1_content(env_name, pos_ex, q_img, self.store.image, g_text)
            s1_lps = (self.s1_scorer or self.scorer).continuation_logprobs(
                prompts.S1_SYSTEM, s1c, [prompts.s1_pair(c, query.command) for c in candidates])
        p_l0 = rsa.logp_distribution(lps, cfg.length_normalize, cfg.score_temperature)
        p_l1 = rsa.l1_distribution(lps, s1_lps, cfg.s1_weight, cfg.length_normalize,
                                   cfg.score_temperature, getattr(cfg, "s1_norm", "none"))
        p_cos = None
        if prior_vec is not None and lam < 1.0:
            cand_vecs = np.stack([self.store.text_vec(c) for c in candidates])
            p_cos = rsa.cosine_distribution(cand_vecs, prior_vec, cfg.cos_temperature)
        belief = rsa.combine(p_l1, p_cos, lam)

        return {
            "variant": variant, "zero_shot": zero_shot,
            "belief": belief.round(6).tolist(),
            "p_l0": p_l0.round(6).tolist(),
            "p_l1": p_l1.round(6).tolist(),
            "p_cos": None if p_cos is None else p_cos.round(6).tolist(),
            "logprobs": [[round(lp, 4), n] for lp, n in lps],
            "s1_logprobs": None if s1_lps is None else [round(lp, 4) for lp, _ in s1_lps],
            "pred": candidates[int(np.argmax(belief))],
            "pred_l0": candidates[int(np.argmax(p_l0))],
            "margin": rsa.margin(belief), "entropy": rsa.entropy(belief),
            "selected_envs": selected,
            "env_ranking": [[e, round(s, 4)] for e, s in ranking[:3]],
            "ambiguity": amb,
            "exemplar_mode": mode, "grounding": g_text,
            "positives": [{"id": p["ex"].exemplar_id, "env": p["ex"].env_id,
                           "score": round(p["score"], 4), "sem": round(p["sem"], 4),
                           "amb": round(p["amb"], 4)} for p in pos],
            "negatives": [{"id": n["ex"].exemplar_id, "env": n["ex"].env_id,
                           "text_sim": round(n["text_sim"], 4), "relaxed": n["relaxed"]}
                          for n in neg],
            "time_s": round(time.time() - t0, 3),
        }

    # 멀티턴 + Self-clarification
    def multiturn(self, query: Exemplar, candidates: list[str], single: dict,
                  fold: FoldContext, threshold: float,
                  use_self_clarification: Optional[bool] = None,
                  answer_mode: str = "yesno") -> MultiTurnResult:
        cfg = self.cfg
        mt = MultiTurnClarifier(
            self.mt_scorer or self.scorer, threshold=threshold, max_turns=cfg.max_turns, beta=cfg.belief_beta,
            n_questions=cfg.n_question_candidates,
            use_self_clarification=cfg.use_self_clarification if use_self_clarification is None
            else use_self_clarification, self_clar_mode=cfg.self_clar_mode,
            min_info_gain=cfg.min_info_gain, debug=cfg.debug, answer_mode=answer_mode)
        # target 환경 이름은 주지 않는다 (미학습 환경 가정). 대신 각 조건이 자기 retrieval로
        # 찾은 예시를 화용 관습 근거로 넘긴다 → prior/noprior 차이는 retrieval 차이만 반영.
        context = []
        for p in single["positives"][: cfg.mt_context_examples]:
            ex = fold.by_id.get(p["id"])
            if ex is not None:
                context.append((ex.command, ex.resolved_action))
        if self.mt_max_pixels and query.image_path and os.path.exists(query.image_path):
            image = load_image(query.image_path, self.mt_max_pixels, self.store.factor)
        else:
            image = self.store.image(query)
        return mt.run(image, query.command, candidates, single["belief"],
                      context=context or None, amb_types=single["ambiguity"]["types"])
