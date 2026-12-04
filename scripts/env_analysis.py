"""
환경 수준 분석 — 모델 추론 없이 빠르게 돌아가는 분석 모음.

  prior     : 환경별 화용적 사전 5항목 표 + 환경 간 화용적 유사도 매트릭스 (통계 prior)
  embedding : VLM 임베딩 prior 9×9 cosine 매트릭스 + 환경 식별 정확도 (Stage 1 검증)
  ambiguity : 모호성 유형 분포, 규칙 적중률/LLM fallback 비율, (gold 레이블이 있으면) P/R/F1

  python scripts/env_analysis.py --json_path ... --image_root ... --what prior ambiguity
  python scripts/env_analysis.py --json_path ... --image_root ... --what embedding --K 5
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pragicl.ambiguity import (AMBIGUITY_TYPES, BASE_TYPES, CLEAR, RULE_VERSION,  # noqa: E402
                               AmbiguityEstimator, rule_tags)
from pragicl.config import FrameworkConfig  # noqa: E402
from pragicl.data import load_environments, split_environment  # noqa: E402
from pragicl.prior import SCALAR_KEYS, compute_pragmatic_prior, prior_similarity  # noqa: E402


def write_matrix(path, names, M):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([""] + names)
        for n, row in zip(names, M):
            w.writerow([n] + [f"{x:.4f}" for x in row])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(1 + 0.8 * len(names), 0.8 + 0.7 * len(names)))
        im = ax.imshow(M, cmap="Blues")
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
        ax.set_yticks(range(len(names)), names)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if M[i, j] > (M.max() + M.min()) / 2 else "black")
        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.tight_layout()
        fig.savefig(path.replace(".csv", ".png"), dpi=150)
        plt.close(fig)
    except Exception as e:
        print("[warn] heatmap 생략:", e)


def do_prior(envs, out):
    priors = {e.env_id: compute_pragmatic_prior(e.exemplars) for e in envs}
    print("\n[환경별 화용적 사전]")
    print(f"{'env':18s} {'N':>4} " + " ".join(f"{k:>11s}" for k in SCALAR_KEYS) + "  top task")
    rows = []
    for env, p in priors.items():
        top = max(p["p_task"].items(), key=lambda x: x[1])
        print(f"{env:18s} {p['n_samples']:>4} " + " ".join(f"{p[k]:>11.3f}" for k in SCALAR_KEYS)
              + f"  {top[0]}({top[1]:.2f})")
        rows.append({"env": env, **{k: p[k] for k in SCALAR_KEYS + ['n_samples']},
                     **{f"task_{c}": v for c, v in p["p_task"].items()}})
    with open(os.path.join(out, "pragmatic_prior_stats.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    names = list(priors)
    M = np.array([[prior_similarity(priors[a], priors[b]) for b in names] for a in names])
    write_matrix(os.path.join(out, "prior_stat_similarity.csv"), names, M)
    json.dump(priors, open(os.path.join(out, "pragmatic_prior_stats.json"), "w"), indent=2)


def do_embedding(envs, out, K, backend, cache_dir):
    from pragicl.backends import make_embedder
    from pragicl.retrieval import EmbeddingStore, env_prior, similarity_matrix
    cfg = FrameworkConfig()
    emb = make_embedder(backend, cfg)   # 캐시에 다 있으면 실제로는 거의 호출되지 않음
    tag = backend if backend == "dummy" else cfg.embed_model.split("/")[-1]
    store = EmbeddingStore(emb, os.path.join(cache_dir, f"emb_{tag}_px{cfg.max_pixels}.npz"),
                           cfg.max_pixels, cfg.image_factor)
    splits = {e.env_id: split_environment(e, cfg.calibration_pool, 0, cfg.seed, n_dev=10) for e in envs}
    # 환경 prior: 장면 단위 calibration pool에서 K개 (서로 다른 장면)
    priors = {e.env_id: env_prior(store, splits[e.env_id][0][:K]) for e in envs}
    names, M = similarity_matrix(priors)
    write_matrix(os.path.join(out, f"env_embedding_similarity_K{K}.csv"), names, M)

    # 환경 식별 정확도: (calibration과 장면이 겹치지 않는) test 명령이 자기 환경 prior와 가장 가까운가.
    # LOEO Stage 1에는 '정답 source 환경'이 없으므로, 이것은 임베딩 prior가 환경을 구분하는지에 대한 대리 지표다.
    correct = Counter()
    total = Counter()
    for e in envs:
        for x in splits[e.env_id][1]:
            v = store.mm_vec(x)
            pred = max(names, key=lambda n: float(v @ priors[n]))
            correct[e.env_id] += int(pred == e.env_id)
            total[e.env_id] += 1
    store.save()
    print(f"\n[환경 식별 정확도, K={K}]")
    for n in names:
        print(f"  {n:18s} {correct[n]}/{total[n]} = {correct[n] / max(1, total[n]):.3f}")
    print(f"  overall           {sum(correct.values()) / max(1, sum(total.values())):.3f}")
    off = M[~np.eye(len(names), dtype=bool)]
    print(f"  환경 간 cosine: min {off.min():.3f} / mean {off.mean():.3f} / max {off.max():.3f}")


def _prf(tp, fp, fn):
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    return p, r, 2 * p * r / max(1e-9, p + r)


def _load_gold(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    gold = {}
    for r in rows:
        g = {t for t in AMBIGUITY_TYPES if str(r.get(t, "")).strip() in ("1", "o", "O", "y", "Y")}
        labeled = g or str(r.get("clear", "")).strip() in ("1", "o", "O", "y", "Y")
        if labeled:
            gold[r["command"]] = g
    return gold, len(rows)


def do_ambiguity(envs, out, use_llm, backend, cache_dir, gold_csv=None):
    """
    분포 + (gold_csv가 있으면) 유형별 P/R/F1.
    LLM 추정 결과는 실험 때 저장된 캐시(cache_dir/ambiguity_<backend>_<ver>.json)를 재사용한다.
    --use_llm 이면 캐시에 없는 명령만 모델을 올려 추정한다.
    """
    scorer = None
    if use_llm:
        from pragicl.backends import make_scorer
        scorer = make_scorer(backend, FrameworkConfig())
    cache = os.path.join(cache_dir, f"ambiguity_{backend}_{RULE_VERSION}.json")
    est = AmbiguityEstimator(scorer, use_llm, cache)
    dist = {}
    for e in envs:
        c = Counter()
        for x in e.exemplars:
            c.update(est.estimate(x.command)["types"])
        dist[e.env_id] = {t: c[t] / len(e.exemplars) for t in AMBIGUITY_TYPES + ["clear"]}
    print("\n[모호성 유형 분포 (규칙 → 캐시된 LLM 추정)]")
    for env, d in dist.items():
        print(f"  {env:18s} " + "  ".join(f"{t[:10]}={v:.2f}" for t, v in d.items()))
    print(f"  추정 경로: {est.stats}")
    result = {"distribution": dist, "stats": est.stats}

    if gold_csv:
        gold, n_rows = _load_gold(gold_csv)
        print(f"\n[탐지 정확도 vs gold] 라벨된 {len(gold)} / {n_rows}개  ({gold_csv})")
        systems = {"rule_only": lambda cmd: rule_tags(cmd),
                   "hybrid(rule→LLM)": lambda cmd: set(est.estimate(cmd)["types"]) - {CLEAR}}
        rows = []
        for sname, fn in systems.items():
            preds = {cmd: fn(cmd) for cmd in gold}
            print(f"\n  ── {sname}")
            print(f"  {'type':22s}  {'gold N':>6}  {'P':>6}  {'R':>6}  {'F1':>6}")
            TP = FP = FN = 0
            for t in AMBIGUITY_TYPES:
                tp = sum(1 for c, g in gold.items() if t in g and t in preds[c])
                fp = sum(1 for c, g in gold.items() if t not in g and t in preds[c])
                fn_ = sum(1 for c, g in gold.items() if t in g and t not in preds[c])
                TP, FP, FN = TP + tp, FP + fp, FN + fn_
                p, r, f1 = _prf(tp, fp, fn_)
                n_g = sum(1 for g in gold.values() if t in g)
                base = "" if t in BASE_TYPES else " (추가 유형)"
                print(f"  {t:22s}  {n_g:>6}  {p:>6.3f}  {r:>6.3f}  {f1:>6.3f}{base}")
                rows.append({"system": sname, "type": t, "gold_n": n_g, "P": p, "R": r, "F1": f1})
            p, r, f1 = _prf(TP, FP, FN)
            print(f"  {'micro':22s}  {'':>6}  {p:>6.3f}  {r:>6.3f}  {f1:>6.3f}")
            any_acc = np.mean([bool(g) == bool(preds[c]) for c, g in gold.items()])
            exact = np.mean([g == preds[c] for c, g in gold.items()])
            print(f"  모호/명확 판별 정확도 {any_acc:.3f},  유형 집합 완전일치 {exact:.3f}")
            rows.append({"system": sname, "type": "micro", "gold_n": "", "P": p, "R": r, "F1": f1})
        with open(os.path.join(out, "ambiguity_detection_prf.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        result["gold_csv"] = gold_csv
    else:
        print("  (gold 라벨이 없어 P/R/F1 생략 — scripts/make_ambiguity_labelsheet.py 로 시트를 만들어 채운 뒤 --gold_csv)")
    est.save()
    json.dump(result, open(os.path.join(out, "ambiguity_stats.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json_path", required=True)
    ap.add_argument("--image_root", default=None)
    ap.add_argument("--mode_filter", default="all")
    ap.add_argument("--what", nargs="+", default=["prior", "ambiguity"],
                    choices=["prior", "embedding", "ambiguity"])
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--backend", default="qwen", choices=["qwen", "dummy"])
    ap.add_argument("--use_llm", action="store_true", help="캐시에 없는 명령을 LLM으로 추정 (GPU)")
    ap.add_argument("--gold_csv", default=None, help="채운 라벨링 시트 (make_ambiguity_labelsheet.py)")
    ap.add_argument("--cache_dir", default="./cache")
    ap.add_argument("--out", default="./analysis_v2")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    envs = load_environments(a.json_path, a.image_root, a.mode_filter)
    if "prior" in a.what:
        do_prior(envs, a.out)
    if "ambiguity" in a.what:
        do_ambiguity(envs, a.out, a.use_llm, a.backend, a.cache_dir, a.gold_csv)
    if "embedding" in a.what:
        do_embedding(envs, a.out, a.K, a.backend, a.cache_dir)
    print(f"\n저장: {a.out}")


if __name__ == "__main__":
    main()
