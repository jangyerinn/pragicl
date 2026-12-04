"""
환경별 화용적 사전(Pragmatic Prior) — 통계 버전.

  p_omit_obj, p_omit_dest, p_pronoun, p_indirect : 기본 4개 스칼라 (명령 중 해당 모호성 비율)
  p_attr, p_category, p_spatial, p_verb_omit      : label_filtered 데이터에 맞춰 추가한 스칼라
  p_task                                          : resolved action의 조작 태스크 분포 (레이블 필요)

용도
  1) Stage 1 환경 선택에 VLM 임베딩 prior와 함께 결합한다 (stat_prior_weight).
     target 환경의 calibration 예시는 레이블이 없으므로(unlabeled) 명령에서 계산되는
     스칼라 항만 쓰고, p_task는 비교에서 빠진다 (use_labels=False).
  2) 환경 간 화용적 특성 차이를 정량적으로 설명·비교하는 분석 (scripts/env_analysis.py).

환경 간 거리: 스칼라는 각각 Bernoulli 분포로 보고 JS를 구한 뒤 (p_task가 양쪽에 있으면 그 JS도)
평균한다 (모두 [0, ln2] 범위의 같은 척도).
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Callable, Iterable, Optional

from .ambiguity import rule_tags
from .text_utils import TASK_CATEGORIES, parse_action

_TAG2KEY = {"object_omission": "p_omit_obj", "destination_omission": "p_omit_dest",
            "pronoun_ambiguity": "p_pronoun", "indirect_instruction": "p_indirect",
            "attribute_reference": "p_attr", "category_reference": "p_category",
            "spatial_reference": "p_spatial", "verb_omission": "p_verb_omit"}
SCALAR_KEYS = list(_TAG2KEY.values())


def compute_pragmatic_prior(exemplars: Iterable,
                            tagger: Optional[Callable[[str], set]] = None,
                            use_labels: bool = True, smoothing: float = 0.0) -> dict:
    """
    smoothing: 표본이 적을 때(K=1 calibration 등) 0/1로 튀지 않도록 하는 가산 평활 α
               p = (count + α) / (n + 2α)
    """
    exemplars = list(exemplars)
    n = len(exemplars)
    if n == 0:
        return {}
    tagger = tagger or rule_tags
    counts = Counter()
    tasks = Counter()
    for ex in exemplars:
        for t in tagger(ex.command):
            if t in _TAG2KEY:
                counts[_TAG2KEY[t]] += 1
        if use_labels:
            tasks[parse_action(ex.resolved_action).verb_canon] += 1
    a = smoothing
    prior = {k: (counts[k] + a) / (n + 2 * a) for k in SCALAR_KEYS}
    if use_labels:
        prior["p_task"] = {c: tasks.get(c, 0) / n for c in TASK_CATEGORIES}
    prior["n_samples"] = n
    return prior


def _js(p: list[float], q: list[float]) -> float:
    m = [(a + b) / 2 for a, b in zip(p, q)]

    def kl(x, y):
        return sum(a * math.log(a / b) for a, b in zip(x, y) if a > 0 and b > 0)

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def prior_divergence(p1: dict, p2: dict) -> float:
    keys = [k for k in SCALAR_KEYS if k in p1 and k in p2]
    parts = [_js([p1[k], 1 - p1[k]], [p2[k], 1 - p2[k]]) for k in keys]
    if "p_task" in p1 and "p_task" in p2:
        parts.append(_js([p1["p_task"][c] for c in TASK_CATEGORIES],
                         [p2["p_task"][c] for c in TASK_CATEGORIES]))
    return sum(parts) / max(1, len(parts))


def prior_similarity(p1: dict, p2: dict) -> float:
    """1 - JS/ln2 ∈ [0, 1]"""
    return 1.0 - prior_divergence(p1, p2) / math.log(2)
