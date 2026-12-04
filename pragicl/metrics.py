"""
평가 지표.

샘플 단위
  Full Match      예측 == 정답 (정규화 문자열)
  Element Score   Target 0.5 + Destination 0.5. Full Match면 1.0.
                  대상·목적지 구는 phrase_same(중심어 일치 + 내용어 포함관계)으로 엄격하게 비교하고
                  목적지는 관계(onto/into/in front of …) 호환도 확인한다.
                  예: 'chocolate chips'와 'potato chips'는 다른 대상으로 본다.

집계
  Uncertainty Reduction (UR)       멀티턴 진입 샘플의 평균 entropy 감소량
  Executable Recovery Rate (ERR)   멀티턴 진입 샘플 중 '단일턴에서 틀렸던' 샘플이 최종적으로
                                   정답이 된 비율 (= 복구율)
  entered_fm / entered_single_fm   멀티턴 진입 샘플의 최종 FM / 같은 샘플의 단일턴 FM
  Ambiguity Reduction Eff. (ARE)   멀티턴 진입 샘플 중 margin이 커진 비율
  flips                            멀티턴이 오답→정답 / 정답→오답으로 바꾼 수
  margin_q25/q50/q75               단일턴 margin 분포 (threshold 0.10~0.30 설정이 의미 있는지 확인용)
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .text_utils import normalize_text, parse_action, phrase_same, relation_compatible


def full_match(pred: str, gold: str) -> bool:
    return bool(pred) and normalize_text(pred) == normalize_text(gold)


def element_score(pred: str, gold: str) -> dict:
    if full_match(pred, gold):
        return {"target": 0.5, "destination": 0.5, "total": 1.0}
    if not pred:
        return {"target": 0.0, "destination": 0.0, "total": 0.0}
    g, p = parse_action(gold), parse_action(pred)
    t = 0.5 if phrase_same(g.target, p.target) else 0.0
    d = 0.5 if (phrase_same(g.destination, p.destination)
                and relation_compatible(g.relation, p.relation)) else 0.0
    return {"target": t, "destination": d, "total": t + d}


def sample_metrics(pred: str, gold: str, candidates: list[str]) -> dict:
    es = element_score(pred, gold)
    return {"fm": float(full_match(pred, gold)), "es": es["total"],
            "es_target": es["target"], "es_dest": es["destination"]}


def _mean(xs):
    return float(np.mean(xs)) if len(xs) else float("nan")


def aggregate(records: list[dict]) -> dict:
    n = len(records)
    if n == 0:
        return {"n": 0}
    margins = np.array([r.get("mt_margin_init", np.nan) for r in records], dtype=float)
    margins = margins[~np.isnan(margins)]
    out = {
        "n": n,
        "full_match": _mean([r["fm"] for r in records]),
        "element_score": _mean([r["es"] for r in records]),
        "es_target": _mean([r["es_target"] for r in records]),
        "es_dest": _mean([r["es_dest"] for r in records]),
        "single_turn_fm": _mean([r["single_fm"] for r in records]),
        "margin_q25": float(np.quantile(margins, 0.25)) if len(margins) else float("nan"),
        "margin_q50": float(np.quantile(margins, 0.50)) if len(margins) else float("nan"),
        "margin_q75": float(np.quantile(margins, 0.75)) if len(margins) else float("nan"),
    }
    entered = [r for r in records if r.get("mt_entered")]
    out["mt_entry_rate"] = len(entered) / n
    out["avg_turns"] = _mean([r.get("mt_turns", 0) for r in records])
    out["self_clar_rate"] = _mean([float(r.get("mt_self_clar", False)) for r in records])
    if entered:
        wrong = [r for r in entered if r["single_fm"] < 1]
        out["uncertainty_reduction"] = _mean([r["mt_entropy_init"] - r["mt_entropy_final"] for r in entered])
        out["executable_recovery_rate"] = _mean([r["fm"] for r in wrong])
        out["entered_fm"] = _mean([r["fm"] for r in entered])
        out["entered_single_fm"] = _mean([r["single_fm"] for r in entered])
        out["ambiguity_reduction_eff"] = _mean([float(r["mt_margin_final"] > r["mt_margin_init"]) for r in entered])
        out["flip_wrong_to_right"] = int(sum(1 for r in entered if r["fm"] > r["single_fm"]))
        out["flip_right_to_wrong"] = int(sum(1 for r in entered if r["fm"] < r["single_fm"]))
    else:
        for k in ("uncertainty_reduction", "executable_recovery_rate", "entered_fm",
                  "entered_single_fm", "ambiguity_reduction_eff"):
            out[k] = float("nan")
        out["flip_wrong_to_right"] = out["flip_right_to_wrong"] = 0
    return out


def aggregate_by_env(records: list[dict]) -> dict[str, dict]:
    groups = defaultdict(list)
    for r in records:
        groups[r["env"]].append(r)
    return {e: aggregate(rs) for e, rs in sorted(groups.items())}
