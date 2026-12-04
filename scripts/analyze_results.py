"""
결과 분석 — jsonl에서 지표를 다시 계산해 표로 정리한다.

  python scripts/analyze_results.py results/main
  python scripts/analyze_results.py results/main results/no_hn --per_env multiturn_thr0.20
  python scripts/analyze_results.py results/main --compare single_prior:single multiturn_thr0.20:single_prior
  python scripts/analyze_results.py results/main --md report.md

표 1  모드 × K × threshold : FM [95% CI], ES, 단일턴 margin, MT 진입률, 평균 턴, UR, ERR, ARE, flip, 시간
표 2  (--compare A:B) 같은 샘플끼리 짝지은 FM 차이 A−B, paired bootstrap 95% CI, P(diff≤0)
      이름은 '출력이름' 또는 'run/출력이름' (예: no_hn/single_prior:main/single_prior)
표 3  (--per_env) 환경별 FM / ES / 선택된 source 환경, 모호성 유형별 FM, 슬롯별 margin 개선율
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pragicl.metrics import aggregate, aggregate_by_env  # noqa: E402

B = 2000  # bootstrap 반복 수


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def fmt(x, nd=4):
    if isinstance(x, float):
        return "-" if x != x else f"{x:.{nd}f}"
    return str(x)


def boot_ci(x: np.ndarray, seed: int = 0) -> tuple[float, float]:
    if len(x) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def paired(a: list[dict], b: list[dict]) -> dict:
    ma = {r["exemplar_id"]: r["fm"] for r in a}
    mb = {r["exemplar_id"]: r["fm"] for r in b}
    ids = sorted(set(ma) & set(mb))
    d = np.array([ma[i] - mb[i] for i in ids], dtype=float)
    if not len(d):
        return {"n": 0}
    rng = np.random.default_rng(1)
    bs = d[rng.integers(0, len(d), size=(B, len(d)))].mean(1)
    return {"n": len(d), "diff": float(d.mean()), "lo": float(np.quantile(bs, 0.025)),
            "hi": float(np.quantile(bs, 0.975)), "p_le0": float((bs <= 0).mean()),
            "win": int((d > 0).sum()), "lose": int((d < 0).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--per_env", default=None, help="환경별 표를 볼 출력 이름 (예: multiturn_thr0.20)")
    ap.add_argument("--compare", nargs="*", default=None,
                    help="A:B 쌍 (같은 K끼리 비교). 기본: 대표 비교 몇 개를 자동으로")
    ap.add_argument("--md", default=None, help="마크다운 보고서 저장 경로")
    a = ap.parse_args()

    lines = []
    cols = ["n", "full_match", "element_score", "es_target", "es_dest",
            "single_turn_fm", "margin_q50", "mt_entry_rate", "avg_turns", "self_clar_rate",
            "uncertainty_reduction", "executable_recovery_rate", "entered_fm", "entered_single_fm",
            "ambiguity_reduction_eff", "flip_wrong_to_right", "flip_right_to_wrong"]
    head = ["run", "K", "output", "N", "FM", "FM 95% CI", "ES", "ES-T", "ES-D", "FM(1턴)", "margin중앙",
            "MT%", "턴", "SC%", "UR", "ERR(복구율)", "FM(진입)", "FM(진입,1턴)", "ARE", "+flip", "-flip",
            "1턴 시간(s)"]
    lines += ["### 표 1. 전체 결과", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    files = {}
    for rd in a.run_dirs:
        run = os.path.basename(rd.rstrip("/\\"))
        for p in sorted(glob.glob(os.path.join(rd, "K*", "*.jsonl"))):
            recs = load(p)
            if not recs:
                continue
            K = os.path.basename(os.path.dirname(p))
            name = os.path.basename(p)[:-6]
            files[(run, K, name)] = recs
            o = aggregate(recs)
            lo, hi = boot_ci(np.array([r["fm"] for r in recs], dtype=float))
            t = np.mean([r["single"].get("time_s", np.nan) for r in recs])
            row = [run, K, name, fmt(o["n"]), fmt(o["full_match"]), f"[{lo:.3f}, {hi:.3f}]"] + \
                  [fmt(o.get(c)) for c in cols[2:]] + [fmt(float(t), 2)]
            lines.append("| " + " | ".join(row) + " |")

    # 표 2: paired 비교
    pairs = a.compare
    if pairs is None:
        pairs = ["single_prior:single", "multiturn_noprior_thr0.20:single",
                 "multiturn_thr0.20:single_prior", "multiturn_thr0.20:single"]

    def find(spec, K):
        if "/" in spec:
            run, name = spec.split("/", 1)
            return files.get((run, K, name))
        hits = [v for (r, k, n), v in files.items() if k == K and n == spec]
        return hits[0] if len(hits) == 1 else None

    comp = []
    for K in sorted({k for _, k, _ in files}):
        for spec in pairs:
            A, Bn = spec.split(":")
            ra, rb = find(A, K), find(Bn, K)
            if ra is None or rb is None:
                continue
            r = paired(ra, rb)
            if r["n"]:
                comp.append(f"| {K} | {A} − {Bn} | {r['n']} | {r['diff']:+.4f} | "
                            f"[{r['lo']:+.4f}, {r['hi']:+.4f}] | {r['p_le0']:.3f} | {r['win']} / {r['lose']} |")
    if comp:
        lines += ["", "### 표 2. 같은 샘플끼리 짝지은 비교 (paired bootstrap)", "",
                  "| K | 비교 | N | FM 차이 | 95% CI | P(차이≤0) | A만 정답 / B만 정답 |",
                  "|---|---|---|---|---|---|---|"] + comp

    # 표 3: 환경별 / 모호성 유형별
    if a.per_env:
        for (run, K, name), recs in files.items():
            if name != a.per_env:
                continue
            lines += ["", f"### 표 3. 환경별 — {run} {K} {name}", "",
                      "| env | N | FM | FM 95% CI | ES | MT% | 선택된 source 환경(최빈) |",
                      "|---|---|---|---|---|---|---|"]
            sel = defaultdict(Counter)
            for r in recs:
                s = r["single"].get("selected_envs") or ["(pool)"]
                sel[r["env"]][s[0]] += 1
            for env, o in aggregate_by_env(recs).items():
                top = sel[env].most_common(1)[0][0] if sel[env] else "-"
                lo, hi = boot_ci(np.array([r["fm"] for r in recs if r["env"] == env], dtype=float))
                lines.append(f"| {env} | {o['n']} | {fmt(o['full_match'])} | [{lo:.3f}, {hi:.3f}] "
                             f"| {fmt(o['element_score'])} | {fmt(o['mt_entry_rate'], 2)} | {top} |")

            by_type = defaultdict(list)
            for r in recs:
                for t in r["single"]["ambiguity"]["types"]:
                    by_type[t].append(r)
            lines += ["", "| 모호성 유형(추정) | N | FM | FM(1턴) | MT% |", "|---|---|---|---|---|"]
            for t, rs in sorted(by_type.items(), key=lambda x: -len(x[1])):
                o = aggregate(rs)
                lines.append(f"| {t} | {o['n']} | {fmt(o['full_match'])} | {fmt(o['single_turn_fm'])} "
                             f"| {fmt(o['mt_entry_rate'], 2)} |")

            slot_tot, slot_imp, slot_gold = Counter(), Counter(), Counter()
            for r in recs:
                mt = r.get("multiturn") or {}
                gi = r["candidates"].index(r["gt"]) if r["gt"] in r["candidates"] else None
                for t in mt.get("turns", []):
                    key = f"{t['kind']}:{t['slot']}"
                    slot_tot[key] += 1
                    slot_imp[key] += int(t["margin_after"] > t["margin_before"])
                    if gi is not None:
                        slot_gold[key] += int(t["belief_after"][gi] > t["belief_before"][gi] + 1e-9)
            if slot_tot:
                lines += ["", "| 단계:슬롯 | 턴 수 | margin 개선율 | 정답 belief 상승률 |", "|---|---|---|---|"]
                for k, n in slot_tot.most_common():
                    lines.append(f"| {k} | {n} | {slot_imp[k] / n:.2%} | {slot_gold[k] / n:.2%} |")

    text = "\n".join(lines)
    print(text)
    if a.md:
        open(a.md, "w", encoding="utf-8").write(text + "\n")
        print(f"\n저장: {a.md}")


if __name__ == "__main__":
    main()
