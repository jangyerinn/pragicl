"""
score temperature 오프라인 보정 — 모델을 다시 돌리지 않고 jsonl에 저장된 log-prob으로 계산한다.

  python scripts/calibrate_temperature.py results/dev/K5 --temps 1 2 4 8 16 32

각 T에 대해 단일턴 belief를 다시 만들어
  - FM (argmax는 T와 무관해야 정상 — p_cos 결합 때문에 약간 달라질 수 있음)
  - margin 분포 (q25 / q50 / q75)
  - threshold 0.10 ~ 0.30 각각에서의 멀티턴 진입률
  - 진입 샘플의 단일턴 정답률 (낮을수록 '틀린 것을 골라' 멀티턴에 보내는 것)
을 출력한다. 진입률이 대략 10~50% 구간에 걸치고, 진입 샘플의 정답률이 전체보다 확실히
낮은 T가 쓸 만하다.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pragicl import rsa  # noqa: E402
from pragicl.config import FrameworkConfig  # noqa: E402
from pragicl.metrics import full_match  # noqa: E402


def rebuild(s: dict, cfg: FrameworkConfig, T: float) -> np.ndarray:
    lps = [tuple(x) for x in s["logprobs"]]
    s1 = [(lp, 0) for lp in s["s1_logprobs"]] if s.get("s1_logprobs") else None
    p = rsa.l1_distribution(lps, s1, cfg.s1_weight, cfg.length_normalize, T)
    if s.get("p_cos") is not None:
        p = rsa.combine(p, np.array(s["p_cos"]), cfg.lambda_logp)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("k_dir")
    ap.add_argument("--temps", nargs="+", type=float, default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--thresholds", nargs="+", type=float, default=[0.10, 0.15, 0.20, 0.25, 0.30])
    a = ap.parse_args()
    cfg = FrameworkConfig()
    for path in sorted(glob.glob(os.path.join(a.k_dir, "single*.jsonl"))):
        recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        print(f"\n## {os.path.basename(path)}  (N={len(recs)})")
        head = "| T | FM | margin q25/q50/q75 | " + " | ".join(f"MT%@{t:.2f} (진입 FM)" for t in a.thresholds) + " |"
        print(head)
        print("|" + "---|" * (3 + len(a.thresholds)))
        for T in a.temps:
            beliefs = [rebuild(r["single"], cfg, T) for r in recs]
            preds = [r["candidates"][int(np.argmax(b))] for r, b in zip(recs, beliefs)]
            fm = np.array([full_match(p, r["gt"]) for p, r in zip(preds, recs)], dtype=float)
            m = np.array([rsa.margin(b) for b in beliefs])
            cells = []
            for thr in a.thresholds:
                ent = m <= thr
                cells.append(f"{ent.mean():.0%} ({fm[ent].mean():.2f})" if ent.any() else "0% (-)")
            q = np.quantile(m, [0.25, 0.5, 0.75])
            print(f"| {T:g} | {fm.mean():.3f} | {q[0]:.3f}/{q[1]:.3f}/{q[2]:.3f} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
