"""
Leave-one-environment-out 실험 러너.

한 번 실행으로
  - 여러 모드(baseline 4종)       --modes single single_prior multiturn_noprior multiturn
  - 여러 calibration size         --calibration_sizes 0 1 5 10
  - 여러 clarification threshold  --thresholds 0.10 0.15 0.20 0.25 0.30
를 모두 돌린다. 샘플마다 단일턴 결과(retrieval+scoring)를 한 번만 계산하고
모드·threshold별 멀티턴만 다시 돌리므로 따로 실행하는 것보다 훨씬 빠르다.

결과는 샘플 단위로 즉시 jsonl에 기록되므로 중간에 죽어도 --resume 으로 이어서 돈다.

분할: 환경마다 장면(이미지) 단위로 calibration pool(--calibration_pool 장면)과 test를 나눈다
      (data.split_environment). K ablation에서도 test set은 동일하다.

예)
  CUDA_VISIBLE_DEVICES=1 nohup python scripts/run_experiment.py \
      --json_path .../label_filtered.json \
      --image_root .../Image --modes single single_prior multiturn_noprior multiturn \
      --calibration_sizes 5 --thresholds 0.10 0.15 0.20 0.25 0.30 \
      --run_name main > logs/main.txt 2>&1 &
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pragicl.ambiguity import RULE_VERSION, AmbiguityEstimator  # noqa: E402
from pragicl.backends import CacheOnlyEmbedder, make_backends, make_embedder, make_scorer, release  # noqa: E402
from pragicl.config import FrameworkConfig  # noqa: E402
from pragicl.data import build_candidates, load_environments, split_environment  # noqa: E402
from pragicl.metrics import aggregate, aggregate_by_env, full_match, sample_metrics  # noqa: E402
from pragicl.pipeline import PragmaticPipeline  # noqa: E402
from pragicl.retrieval import EmbeddingStore, mm_key  # noqa: E402

MODES = {  # mode → (retrieval variant, multiturn 사용 여부)
    "single": ("noprior", False),
    "single_prior": ("prior", False),
    "multiturn_noprior": ("noprior", True),
    "multiturn": ("prior", True),
    # 멀티턴 응답을 Yes/No 대신 묘사 문장으로
    "multiturn_noprior_ev": ("noprior", True),
    "multiturn_ev": ("prior", True),
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json_path", required=True)
    ap.add_argument("--image_root", default=None)
    ap.add_argument("--mode_filter", default="all", help="all | REASONING | DIRECT")
    ap.add_argument("--backend", default="qwen", choices=["qwen", "gemma", "dummy"],
                    help="gemma: 채점 모델만 Gemma 4로 교체 (임베딩·검색은 Qwen 그대로)")
    ap.add_argument("--score_model", default=None,
                    help="채점 모델 이름 (기본: qwen=Qwen/Qwen3-VL-8B-Instruct, gemma=google/gemma-4-E4B-it)")
    ap.add_argument("--mt_model", default=None,
                    help="멀티턴(Step 4) 전용 모델 (예: Qwen/Qwen3-VL-32B-Instruct). "
                         "Step 1~3 채점은 --score_model 그대로, 되묻기 안의 질문·Yes 확률·자기응답만 이 모델이 한다")
    ap.add_argument("--mt_max_pixels", type=int, default=None,
                    help="되묻기(Step 4)에서 장면을 다시 볼 때의 해상도 상한 (예: 921600 = 원본 1280×720). "
                         "Step 1~3은 기본 448×448 그대로")
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES))
    ap.add_argument("--calibration_sizes", nargs="+", type=int, default=[5])
    ap.add_argument("--thresholds", nargs="+", type=float, default=[0.20])
    ap.add_argument("--envs", nargs="*", default=None, help="평가할 target 환경만 (빠른 테스트용)")
    ap.add_argument("--max_test", type=int, default=50, help="환경당 test 수 (0 = 전부)")
    ap.add_argument("--calibration_pool", type=int, default=10, help="calibration용 장면 수")
    ap.add_argument("--n_dev", type=int, default=10,
                    help="환경당 dev(하이퍼파라미터 보정용) 수. dev가 속한 장면은 test에서 빠진다")
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    ap.add_argument("--n_distractors", type=int, default=5)
    ap.add_argument("--candidate_source", default="same_env", choices=["same_env", "cross_env", "mixed"])
    ap.add_argument("--output_dir", default="./results")
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--cache_dir", default="./cache")
    ap.add_argument("--resume", action="store_true")
    # ablation 스위치
    ap.add_argument("--no_llm_ambiguity", action="store_true")
    ap.add_argument("--no_hard_negative", action="store_true")
    ap.add_argument("--no_self_clarification", action="store_true")
    ap.add_argument("--no_kv_reuse", action="store_true")
    ap.add_argument("--max_turns", type=int, default=2)
    ap.add_argument("--belief_beta", type=float, default=0.35)
    ap.add_argument("--lambda_logp", type=float, default=0.95)
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--gamma", type=float, default=0.4)
    ap.add_argument("--stage1_query_weight", type=float, default=0.3)
    ap.add_argument("--stat_prior_weight", type=float, default=0.2)
    ap.add_argument("--source_prior_k", type=int, default=None, help="None=전부, -1=K와 동일")
    ap.add_argument("--no_s1", action="store_true", help="S1(P(명령|후보)) 채점 끄기")
    ap.add_argument("--s1_weight", type=float, default=0.5)
    ap.add_argument("--s1_model", default=None,
                    help="RSA 화자(S1) 전용 모델 (예: google/gemma-4-E4B-it). L0는 --score_model 그대로")
    ap.add_argument("--s1_norm", default="none", choices=["none", "z"],
                    help="z: L0·S1을 후보 안에서 표준화 후 결합 (--s1_model로 다른 모델을 쓸 때 권장)")
    ap.add_argument("--min_info_gain", type=float, default=0.05)
    ap.add_argument("--score_temperature", type=float, default=8.0,
                    help="belief=softmax(score/T). 결과의 margin_q50을 보고 threshold 구간에 맞게 조정")
    ap.add_argument("--self_clar_mode", default="scene_qa", choices=["scene_qa", "feasibility"])
    ap.add_argument("--exemplar_mode", default="retrieve", choices=["retrieve", "none", "random", "oracle"],
                    help="분석용: 예시 구성 (oracle은 target 환경 예시를 쓰는 상한선, LOEO 위반)")
    ap.add_argument("--grounding", default="none", choices=["none", "catalog", "detect", "both"],
                    help="물체 카탈로그 / OWLv2 검출 결과를 프롬프트에 추가")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no_two_phase", action="store_true",
                    help="임베딩·채점 모델을 동시에 올림 (GPU 메모리가 충분할 때, 약 34GB+)")
    ap.add_argument("--debug", action="store_true")
    return ap.parse_args()


def _done_ids(path: str) -> set[str]:
    if not os.path.exists(path):
        return set()
    ids = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                ids.add(json.loads(line)["exemplar_id"])
            except Exception:
                pass
    return ids


def precompute_embeddings(store: EmbeddingStore, envs, dry: bool = False) -> bool:
    """
    파이프라인이 쓰는 임베딩을 전부 계산한다.
      - (이미지, 명령) 멀티모달: 모든 예시 (query, retrieval pool, calibration)
      - 텍스트: 모든 명령 (hard negative, calibration 텍스트 prior) + 모든 정답 행동 (후보 p_cos)
    dry=True면 계산하지 않고 이미 다 캐시돼 있는지만 돌려준다.
    """
    exs = [x for e in envs for x in e.exemplars]
    texts = sorted({x.command for x in exs} | {x.resolved_action for x in exs})
    miss_mm = [x for x in exs if mm_key(x) not in store.mm]
    miss_txt = [t for t in texts if t not in store.txt]
    if dry:
        return not miss_mm and not miss_txt
    print(f"[embed] 선계산: 멀티모달 {len(miss_mm)}개, 텍스트 {len(miss_txt)}개")
    t0 = time.time()
    for i, x in enumerate(miss_mm, 1):
        store.mm_vec(x)
        if i % 200 == 0:
            print(f"  mm {i}/{len(miss_mm)} ({time.time() - t0:.0f}s)", flush=True)
            store.save()
    for i, t in enumerate(miss_txt, 1):
        store.text_vec(t)
        if i % 500 == 0:
            print(f"  txt {i}/{len(miss_txt)} ({time.time() - t0:.0f}s)", flush=True)
            store.save()
    store.save()
    print(f"[embed] 완료 ({time.time() - t0:.0f}s)")
    return True


def _out_name(mode: str, thr: float | None) -> str:
    return f"{mode}_thr{thr:.2f}.jsonl" if thr is not None else f"{mode}.jsonl"


def main():
    a = parse_args()
    cfg = FrameworkConfig(
        device=a.device, max_test=a.max_test, n_distractors=a.n_distractors,
        candidate_source=a.candidate_source, use_llm_ambiguity=not a.no_llm_ambiguity,
        use_hard_negative=not a.no_hard_negative,
        use_self_clarification=not a.no_self_clarification, kv_reuse=not a.no_kv_reuse,
        max_turns=a.max_turns, belief_beta=a.belief_beta, lambda_logp=a.lambda_logp,
        alpha=a.alpha, gamma=a.gamma, stage1_query_weight=a.stage1_query_weight,
        stat_prior_weight=a.stat_prior_weight, source_prior_k=a.source_prior_k,
        use_s1=not a.no_s1, s1_weight=a.s1_weight, s1_norm=a.s1_norm, score_temperature=a.score_temperature,
        self_clar_mode=a.self_clar_mode, mode_filter=a.mode_filter, min_info_gain=a.min_info_gain,
        calibration_pool=a.calibration_pool, exemplar_mode=a.exemplar_mode,
        grounding=a.grounding, debug=a.debug)
    if a.score_model:
        cfg.score_model = a.score_model
    elif a.backend == "gemma":
        cfg.score_model = "google/gemma-4-E4B-it"
    run_name = a.run_name or time.strftime("run_%Y%m%d_%H%M%S")
    run_dir = os.path.join(a.output_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    cfg.extra = {"argv": sys.argv, "modes": a.modes, "thresholds": a.thresholds,
                 "calibration_sizes": a.calibration_sizes, "backend": a.backend,
                 "split": a.split, "n_dev": a.n_dev}
    cfg.save(os.path.join(run_dir, "config.json"))

    envs = load_environments(a.json_path, a.image_root, a.mode_filter)
    print(f"[data] {len(envs)} envs: " + ", ".join(f"{e.env_id}({len(e.exemplars)})" for e in envs))

    # 캐시 키는 (이미지 파일명, 명령) 내용 기반이고, 파일명에 모델·해상도를 넣어 설정이 바뀌면 분리한다
    tag = a.backend if a.backend == "dummy" else cfg.embed_model.split("/")[-1]
    cache_path = os.path.join(a.cache_dir, f"emb_{tag}_px{cfg.max_pixels}.npz")
    # Visual grounding: OWLv2 검출은 채점 모델을 올리기 전에 끝내고 캐시한다 (이미지 파일명 단위)
    grounding = None
    if cfg.grounding != "none":
        from pragicl.grounding import GroundingStore, build_catalog
        grounding = GroundingStore(build_catalog(envs), a.cache_dir, cfg.owl_model,
                                   cfg.owl_threshold, cfg.owl_max_objects)
        print(f"[grounding] mode={cfg.grounding}  catalog={len(grounding.catalog)}  "
              f"cache={grounding.cache_path}")
        if cfg.grounding in ("detect", "both"):
            imgs = [x.image_path for e in envs for x in e.exemplars]
            if a.backend == "dummy":   # dummy: 검출 없이 빈 결과로 흐름만 확인
                for p in grounding.missing(imgs):
                    grounding.dets[grounding.key(p)] = []
            else:
                grounding.precompute(imgs, cfg.device)

    two_phase = a.backend != "dummy" and not a.no_two_phase
    if two_phase:
        # 1단계: 임베딩 모델만 올려 필요한 임베딩을 전부 계산 → 저장 → 해제
        store = EmbeddingStore(None, cache_path, cfg.max_pixels, cfg.image_factor)
        if not precompute_embeddings(store, envs, dry=True):
            embedder = make_embedder(a.backend, cfg)
            store.embedder = embedder
            precompute_embeddings(store, envs)
            release(embedder)
            del embedder
        embedder = CacheOnlyEmbedder()
        store.embedder = embedder
        # 2단계: 채점 모델
        scorer = make_scorer(a.backend, cfg)
    else:
        embedder, scorer = make_backends(a.backend, cfg)
        store = EmbeddingStore(embedder, cache_path, cfg.max_pixels, cfg.image_factor)
    amb_path = os.path.join(a.cache_dir, f"ambiguity_{a.backend}_{RULE_VERSION}.json")
    qwen_amb = os.path.join(a.cache_dir, f"ambiguity_qwen_{RULE_VERSION}.json")
    if a.backend == "gemma" and not os.path.exists(amb_path) and os.path.exists(qwen_amb):
        # 모호성 유형은 Stage 2 검색(Jaccard)에 쓰이므로 Qwen 결과를 복사해 검색 조건을 똑같이 맞춘다
        import shutil
        shutil.copyfile(qwen_amb, amb_path)
        print(f"[ambiguity] Qwen 모호성 캐시 복사 → {amb_path}")
    mt_scorer = None
    if a.mt_model:
        mt_cfg = copy.copy(cfg)
        mt_cfg.score_model = a.mt_model
        mt_kind = ("dummy" if a.backend == "dummy"
                   else "gemma" if "gemma" in a.mt_model.lower() else "qwen")
        print(f"[mt] 멀티턴 전용 모델 로드: {a.mt_model} ({mt_kind})")
        mt_scorer = make_scorer(mt_kind, mt_cfg)
        cfg.extra["mt_model"] = a.mt_model
        cfg.save(os.path.join(run_dir, "config.json"))
    if a.mt_max_pixels:
        # 같은 모델 가중치를 공유하고 이미지 해상도 상한만 다른 복사본 (GPU 메모리 추가 없음)
        mt_scorer = copy.copy(mt_scorer or scorer)
        mt_scorer.max_pixels = a.mt_max_pixels
        cfg.extra["mt_max_pixels"] = a.mt_max_pixels
        cfg.save(os.path.join(run_dir, "config.json"))
        print(f"[mt] 되묻기 이미지 해상도 상한: {a.mt_max_pixels} 픽셀 (채점은 {cfg.max_pixels})")
    s1_scorer = None
    if a.s1_model:
        s1_cfg = copy.copy(cfg)
        s1_cfg.score_model = a.s1_model
        s1_kind = ("dummy" if a.backend == "dummy"
                   else "gemma" if "gemma" in a.s1_model.lower() else "qwen")
        print(f"[s1] RSA 화자(S1) 전용 모델 로드: {a.s1_model} ({s1_kind}), 결합 방식 {a.s1_norm}")
        s1_scorer = make_scorer(s1_kind, s1_cfg)
        cfg.extra["s1_model"] = a.s1_model
        cfg.save(os.path.join(run_dir, "config.json"))
    amb = AmbiguityEstimator(scorer, cfg.use_llm_ambiguity, amb_path)
    pipe = PragmaticPipeline(cfg, store, scorer, amb, grounding, mt_scorer=mt_scorer,
                             mt_max_pixels=a.mt_max_pixels, s1_scorer=s1_scorer)

    targets = [e for e in envs if not a.envs or e.env_id in a.envs]
    variants_needed = sorted({MODES[m][0] for m in a.modes})

    for K in a.calibration_sizes:
        k_dir = os.path.join(run_dir, f"K{K}")
        os.makedirs(k_dir, exist_ok=True)
        outputs = []  # (mode, thr, path)
        for m in a.modes:
            for thr in (a.thresholds if MODES[m][1] else [None]):
                outputs.append((m, thr, os.path.join(k_dir, _out_name(m, thr))))
        done = {p: (_done_ids(p) if a.resume else set()) for _, _, p in outputs}
        if not a.resume:
            for _, _, p in outputs:
                open(p, "w").close()

        for target in targets:
            sources = [e for e in envs if e.env_id != target.env_id]
            calib_pool, test = split_environment(target, cfg.calibration_pool, cfg.max_test,
                                                 cfg.seed, n_dev=a.n_dev, split=a.split)
            if K > len(calib_pool):
                print(f"[warn] {target.env_id}: K={K} > calibration pool {len(calib_pool)}")
            fold = pipe.prepare_fold(target, sources, K, calib_pool)
            sel = fold.env_ranking[0][0] if fold.env_ranking else "(zero-shot)"
            print(f"\n[K={K}] target={target.env_id}  test={len(test)}  stage1→{sel}")
            t_fold = time.time()

            for qi, q in enumerate(test):
                todo = [(m, thr, p) for m, thr, p in outputs if q.exemplar_id not in done[p]]
                if not todo:
                    continue
                cands = build_candidates(q, target, sources, cfg.n_distractors,
                                         cfg.candidate_source, cfg.seed)
                singles = {v: pipe.single_turn(q, cands, fold, v) for v in variants_needed
                           if any(MODES[m][0] == v for m, _, _ in todo)}

                for m, thr, path in todo:
                    v, use_mt = MODES[m]
                    s = singles[v]
                    mt = (pipe.multiturn(q, cands, s, fold, thr,
                                         answer_mode="evidence" if m.endswith("_ev") else "yesno")
                          if use_mt else None)
                    pred = mt.resolved_action if mt else s["pred"]
                    rec = {
                        "exemplar_id": q.exemplar_id, "env": target.env_id, "K": K,
                        "split": a.split,
                        "mode": m, "threshold": thr, "command": q.command,
                        "gt": q.resolved_action, "candidates": cands,
                        "pred": pred, "single_pred": s["pred"], "image": q.image_path,
                        **sample_metrics(pred, q.resolved_action, cands),
                        "single_fm": float(full_match(s["pred"], q.resolved_action)),
                        "mt_entered": bool(mt and mt.entered),
                        "mt_turns": mt.n_turns if mt else 0,
                        "mt_self_clar": bool(mt and mt.used_self_clarification),
                        "mt_margin_init": s["margin"],
                        "mt_margin_final": mt.final_margin if mt else s["margin"],
                        "mt_entropy_init": s["entropy"],
                        "mt_entropy_final": mt.final_entropy if mt else s["entropy"],
                        "single": s,
                        "multiturn": mt.to_dict() if mt else None,
                    }
                    with open(path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

                if (qi + 1) % 10 == 0:
                    print(f"  {qi + 1}/{len(test)}  ({time.time() - t_fold:.0f}s)")
            store.save()
            amb.save()

        # K별 요약
        summary = {}
        for m, thr, p in outputs:
            recs = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
            summary[os.path.basename(p)] = {"overall": aggregate(recs), "per_env": aggregate_by_env(recs)}
        json.dump(summary, open(os.path.join(k_dir, "summary.json"), "w"), ensure_ascii=False, indent=2)
        print(f"\n===== K={K} 요약 =====")
        print(f"{'output':32s} {'N':>4} {'FM':>7} {'ES':>7} {'MT%':>6} {'turns':>6} {'UR':>7} "
              f"{'ERR':>7} {'margin50':>8}")
        for name, s in summary.items():
            o = s["overall"]
            if not o.get("n"):
                continue
            print(f"{name:32s} {o['n']:>4} {o['full_match']:>7.4f} {o['element_score']:>7.4f} "
                  f"{o['mt_entry_rate']:>6.2f} {o['avg_turns']:>6.2f} "
                  f"{o['uncertainty_reduction']:>7.4f} {o['executable_recovery_rate']:>7.4f} "
                  f"{o['margin_q50']:>8.4f}")

    print(f"\n[ambiguity] {amb.stats}")
    for name, obj in (("embedder", embedder), ("scorer", scorer)):
        if getattr(obj, "n_fallback", 0):
            print(f"[warn] {name}: image token mismatch로 이미지 없이 처리한 횟수 = {obj.n_fallback}")
    print(f"결과 저장 위치: {run_dir}")


if __name__ == "__main__":
    main()
