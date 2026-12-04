"""
Environment Pragmatic Prior(임베딩) + Two-Stage Retrieval.

Stage 1  P_d = normalize(mean_i  E(image_i, command_i))
         score(d) = w_env·z[cos(P̂_target, P_d)] + w_q·z[cos(E_q, P_d)] + w_stat·z[sim_stat(target, d)]
           - cos(P̂_target, P_d)  : 환경 수준 VLM 임베딩 prior (calibration K개 평균)
           - cos(E_q, P_d)       : 쿼리별 선택
           - sim_stat            : 통계 화용적 사전(prior.py, 명령의 모호성 유형 비율)의 유사도
           - z[·]: 환경들 사이에서 표준화 → 척도가 다른 세 항을 같은 단위로 더한다
Stage 2  R(e) = α·cos(E_q, E_e) + γ·Jaccard(A_q, A_e)     (선택된 환경 안에서)
Hard Negative: 명령 텍스트만 임베딩한 cosine이 [hn_min, hn_max] 구간이면서
               positive와 정답 행동이 (요소 수준에서) 다른 예시 (text-only 기준)
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Optional

import numpy as np

from .ambiguity import jaccard
from .backends.vl_inputs import load_image
from .data import Exemplar
from .text_utils import same_elements


def _norm(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def mm_key(ex: Exemplar) -> str:
    """(이미지 파일명, 명령) 내용 기반 키. 순번 id를 쓰면 데이터셋이 바뀔 때 다른 샘플과 섞인다."""
    img = Path(ex.image_path).name if ex.image_path else ""
    return hashlib.md5(f"{img}|{ex.command}".encode("utf-8")).hexdigest()


class EmbeddingStore:
    """(이미지, 명령) / 텍스트 단위 캐시. 디스크(npz)에 저장해 fold·모드·재실행 간 재사용."""

    def __init__(self, embedder, cache_path: Optional[str] = None,
                 max_pixels: int = 448 * 448, factor: int = 32):
        self.embedder = embedder
        self.cache_path = cache_path
        self.max_pixels, self.factor = max_pixels, factor
        self.mm: dict[str, np.ndarray] = {}
        self.txt: dict[str, np.ndarray] = {}
        self._load_into(self.mm, self.txt)
        self._dirty = False

    def _load_into(self, mm: dict, txt: dict) -> None:
        if self.cache_path and os.path.exists(self.cache_path):
            try:
                d = np.load(self.cache_path, allow_pickle=True)
                for k, v in d["mm"].item().items():
                    mm.setdefault(k, v)
                for k, v in d["txt"].item().items():
                    txt.setdefault(k, v)
            except Exception as e:
                print("[warn] 임베딩 캐시를 읽지 못함:", repr(e))

    def image(self, ex: Exemplar):
        if ex.image_path and os.path.exists(ex.image_path):
            return load_image(ex.image_path, self.max_pixels, self.factor)
        return None

    def mm_vec(self, ex: Exemplar) -> np.ndarray:
        k = mm_key(ex)
        if k not in self.mm:
            self.mm[k] = self.embedder.embed([(self.image(ex), ex.command)])[0]
            self._dirty = True
        return self.mm[k]

    def text_vec(self, text: str) -> np.ndarray:
        if text not in self.txt:
            self.txt[text] = self.embedder.embed([(None, text)])[0]
            self._dirty = True
        return self.txt[text]

    def mm_matrix(self, exs: list[Exemplar]) -> np.ndarray:
        return np.stack([self.mm_vec(e) for e in exs])

    def save(self) -> None:
        """다른 프로세스가 같은 캐시에 쓴 내용을 합친 뒤 원자적으로 교체한다."""
        if not (self.cache_path and self._dirty):
            return
        os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
        self._load_into(self.mm, self.txt)
        tmp = self.cache_path[:-4] + ".tmp.npz"
        np.savez(tmp, mm=np.array(self.mm, dtype=object), txt=np.array(self.txt, dtype=object))
        os.replace(tmp, self.cache_path)
        self._dirty = False


# Stage 1
def env_prior(store: EmbeddingStore, exemplars: list[Exemplar]) -> Optional[np.ndarray]:
    if not exemplars:
        return None
    return _norm(store.mm_matrix(exemplars).mean(0))


def text_prior(store: EmbeddingStore, texts: list[str]) -> Optional[np.ndarray]:
    if not texts:
        return None
    return _norm(np.stack([store.text_vec(t) for t in texts]).mean(0))


def _z(x: np.ndarray) -> np.ndarray:
    s = x.std()
    return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)


def rank_environments(target_prior: Optional[np.ndarray], source_priors: dict[str, np.ndarray],
                      query_vec: Optional[np.ndarray] = None, query_weight: float = 0.0,
                      stat_sims: Optional[dict[str, float]] = None,
                      stat_weight: float = 0.0) -> list[tuple[str, float]]:
    names = list(source_priors)
    if not names:
        return []
    P = np.stack([source_priors[n] for n in names])
    parts, weights = [], []
    if target_prior is not None:
        parts.append(_z(P @ target_prior))
        weights.append(max(0.0, 1.0 - query_weight - stat_weight))
    if query_vec is not None and query_weight > 0:
        parts.append(_z(P @ query_vec))
        weights.append(query_weight)
    if stat_sims and stat_weight > 0:
        parts.append(_z(np.array([stat_sims[n] for n in names])))
        weights.append(stat_weight)
    if not parts or sum(weights) <= 0:
        return []
    score = sum(w * p for w, p in zip(weights, parts)) / sum(weights)
    return sorted(zip(names, map(float, score)), key=lambda x: -x[1])


def similarity_matrix(priors: dict[str, np.ndarray]) -> tuple[list[str], np.ndarray]:
    names = list(priors)
    M = np.stack([priors[n] for n in names])
    return names, M @ M.T


# Stage 2
def retrieve_positives(query_vec: np.ndarray, query_amb: list[str], pool: list[Exemplar],
                       store: EmbeddingStore, amb_of: dict[str, list[str]],
                       alpha: float, gamma: float, k: int) -> list[dict]:
    if not pool:
        return []
    sem = store.mm_matrix(pool) @ query_vec
    out = []
    for ex, s in zip(pool, sem):
        a = jaccard(query_amb, amb_of.get(ex.exemplar_id, [])) if gamma > 0 else 0.0
        out.append({"ex": ex, "score": alpha * float(s) + gamma * a,
                    "sem": float(s), "amb": a})
    out.sort(key=lambda r: -r["score"])
    return out[:k]


def retrieve_hard_negatives(query_text_vec: np.ndarray, positives: list[Exemplar],
                            pool: list[Exemplar], store: EmbeddingStore, k: int,
                            lo: float, hi: float, allow_relaxed: bool = False) -> list[dict]:
    """
    allow_relaxed=False(기본): 구간 [lo, hi]에 드는 예시가 없으면 hard negative를 넣지 않는다.
    """
    if k <= 0 or not pool:
        return []
    pos_ids = {p.exemplar_id for p in positives}
    cands = []
    for ex in pool:
        if ex.exemplar_id in pos_ids:
            continue
        if any(same_elements(ex.resolved_action, p.resolved_action) for p in positives):
            continue
        sim = float(store.text_vec(ex.command) @ query_text_vec)
        cands.append((ex, sim))
    in_band = sorted([c for c in cands if lo <= c[1] <= hi], key=lambda c: -c[1])
    relaxed = False
    if allow_relaxed and len(in_band) < k:
        rest = sorted([c for c in cands if c[1] < lo], key=lambda c: -c[1])
        in_band += rest[: k - len(in_band)]
        relaxed = True
    return [{"ex": ex, "text_sim": s, "relaxed": relaxed} for ex, s in in_band[:k]]
