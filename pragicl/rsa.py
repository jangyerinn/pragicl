"""
RSA-inspired Pragmatic Inference.

  L0  P_L0(a | u, img, 예시)        후보 action의 log-likelihood (ICL 프롬프트, 문자 그대로의 해석)
  S1  P_S1(u | a, img, 예시)        후보 a를 의도했을 때 이 환경의 화자가 명령 u를 말할 확률
  L1  P_L1(a | u) ∝ P_S1(u | a)^w · P_L0(a | u)^(1-w)     (log-linear 결합, w = s1_weight)

  score_i = λ · L1_i + (1-λ) · softmax(cos(E_text(a_i), P̂_target_text) / τ)_i
  (P̂_target_text: target 환경 calibration 명령의 텍스트 임베딩 평균, K=0이면 이 항 없음)

  - L0의 mean_lp: 토큰 수로 나눈 평균 log-prob (짧은 후보 유리 편향 제거) × 후보 평균 토큰 수
  - S1은 모든 후보에 대해 같은 명령 u를 채점하므로 길이 보정이 필요 없다
  - temperature T: belief = softmax(log-score / T). 문장 log-prob 합은 후보 간 차이가 수 nat이라
    belief가 거의 one-hot이 되고 margin threshold(0.1~0.3)가 작동하지 않는다 → T로 보정
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def softmax(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def l0_logscores(lp_and_len: list[tuple[float, int]], length_normalize: bool = True) -> np.ndarray:
    lps = np.array([lp for lp, _ in lp_and_len], dtype=float)
    lens = np.array([max(1, n) for _, n in lp_and_len], dtype=float)
    return lps / lens * lens.mean() if length_normalize else lps


def logp_distribution(lp_and_len: list[tuple[float, int]], length_normalize: bool = True,
                      temperature: float = 1.0) -> np.ndarray:
    return softmax(l0_logscores(lp_and_len, length_normalize) / max(temperature, 1e-6))


def _zscore(v: np.ndarray) -> np.ndarray:
    return (v - v.mean()) / (v.std() + 1e-9)


def l1_distribution(l0_lps: list[tuple[float, int]], s1_lps: Optional[list[tuple[float, int]]],
                    s1_weight: float = 0.5, length_normalize: bool = True,
                    temperature: float = 1.0, s1_norm: str = "none") -> np.ndarray:
    """s1_norm="z": L0와 S1을 후보 6개 안에서 각각 표준화한 뒤 섞는다.
    L0와 S1을 서로 다른 모델이 계산할 때(예: L0 Qwen, S1 Gemma) log-prob 척도가 달라서 필요하다."""
    s = l0_logscores(l0_lps, length_normalize)
    if s1_lps is not None and s1_weight > 0:
        s1 = np.array([lp for lp, _ in s1_lps], dtype=float)
        if s1_norm == "z":
            s, s1 = _zscore(s), _zscore(s1)
        s = (1 - s1_weight) * s + s1_weight * s1
    return softmax(s / max(temperature, 1e-6))


def cosine_distribution(cand_vecs: np.ndarray, prior_vec: np.ndarray,
                        temperature: float = 0.05) -> np.ndarray:
    """softmax(cos/τ). 후보 간 cos 차이가 작아서 τ로 대비를 키운다."""
    return softmax((cand_vecs @ prior_vec) / max(temperature, 1e-6))


def combine(p_logp: np.ndarray, p_cos: Optional[np.ndarray], lam: float) -> np.ndarray:
    if p_cos is None or lam >= 1.0:
        return p_logp
    s = lam * p_logp + (1 - lam) * p_cos
    return s / s.sum()


def margin(p) -> float:
    s = np.sort(np.asarray(p, dtype=float))[::-1]
    return float(s[0] - s[1]) if len(s) > 1 else 1.0


def entropy(p) -> float:
    p = np.clip(np.asarray(p, dtype=float), 1e-12, None)
    p = p / p.sum()
    return float(-(p * np.log(p)).sum())
