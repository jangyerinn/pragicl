"""
생성형 베이스라인 채점. 생성 문장을 후보 6개 중 단어가 가장 많이 겹치는 것(단어 F1)에 대응시킨 뒤
FM/ES를 계산하고, 같은 샘플의 다른 조건과 McNemar로 비교한다.

  python scripts/eval_generative.py results/generative/gen.jsonl
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pragicl.metrics import element_score, full_match  # noqa: E402

try:
    from scipy.stats import binomtest
except ImportError:
    binomtest = None

STOP = {"the", "a", "an", "it", "and", "of", "to", "on", "in", "up", "please", "robot", "should"}


def words(s):
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]


def f1(a, b):
    ca, cb = Counter(words(a)), Counter(words(b))
    ov = sum((ca & cb).values())
    if ov == 0:
        return 0.0
    p, r = ov / sum(ca.values()), ov / sum(cb.values())
    return 2 * p * r / (p + r)


def load(path):
    d = {}
    for l in open(path, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            d[r["exemplar_id"]] = r
    return d


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "results/generative/gen.jsonl"
    G = load(path)
    keys = sorted(G)
    n = len(keys)
    pred, tie, exact = {}, 0, 0
    for k in keys:
        r = G[k]
        s = [f1(r["gen"], c) for c in r["candidates"]]
        best = max(s)
        if sum(x == best for x in s) > 1:
            tie += 1
        pred[k] = r["candidates"][s.index(best)]
        exact += words(r["gen"]) == words(r["gt"])
    fm = {k: float(full_match(pred[k], G[k]["gt"])) for k in keys}
    es = [element_score(pred[k], G[k]["gt"])["total"] for k in keys]
    print(f"n={n}  생성형 FM {sum(fm.values()) / n * 100:.2f}  ES {sum(es) / n:.3f}  "
          f"(정답 문장과 단어 완전 일치 {exact / n * 100:.1f}%, 최고점 동률 {tie})")

    envs = sorted({G[k]["env"] for k in keys})
    for e in envs:
        ks = [k for k in keys if G[k]["env"] == e]
        print(f"  {e:15s} n={len(ks):4d}  FM {sum(fm[k] for k in ks) / len(ks) * 100:.1f}")

    R = "results"
    refs = [("제로샷 L0 (확률로 고르기)", f"{R}/zero/K5/single.jsonl", True),
            ("전체 제안", f"{R}/main/K5/multiturn_thr0.10.jsonl", False)]
    for name, p, l0 in refs:
        if not os.path.exists(p):
            continue
        D = load(p)
        ks = [k for k in keys if k in D]
        ref = {k: float(full_match(D[k]["single"]["pred_l0"] if l0 else D[k]["pred"], D[k]["gt"])) for k in ks}
        up = sum(ref[k] > fm[k] for k in ks)
        dn = sum(ref[k] < fm[k] for k in ks)
        pv = binomtest(up, up + dn).pvalue if binomtest and up + dn else float("nan")
        print(f"  {name} {sum(ref.values()) / len(ks) * 100:.2f} vs 생성형: "
              f"{(sum(ref.values()) - sum(fm[k] for k in ks)) / len(ks) * 100:+.2f}%p ({up} / {dn}, p={pv:.3g})")

    print("\n예시 (오답 5개):")
    for k in [k for k in keys if not fm[k]][:5]:
        r = G[k]
        print(f"  명령: {r['command']}\n  생성: {r['gen']}\n  대응: {pred[k]}\n  정답: {r['gt']}\n")


if __name__ == "__main__":
    main()
