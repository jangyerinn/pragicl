"""
저장된 후보별 log-prob(L0, S1)만으로 채점 설정을 다시 계산한다 (GPU 불필요).
설정은 LOEO로 고른다: 8개 환경에서 가장 좋은 설정을 남은 1개 환경에 적용 → test에 맞춘 선택이 아님.

  python scripts/offline_sweep.py results/main/K5 results/gemma/K5
"""
import itertools, json, sys
import numpy as np
from scipy.stats import binomtest


def load(path):
    R = {}
    for l in open(path, encoding="utf-8"):
        r = json.loads(l); s = r["single"]
        lp = np.array([a for a, _ in s["logprobs"]], float)
        n = np.array([max(1, b) for _, b in s["logprobs"]], float)
        R[r["exemplar_id"]] = dict(env=r["env"], g=r["candidates"].index(r["gt"]),
                                  l0n=lp / n * n.mean(), l0r=lp, s1=np.array(s["s1_logprobs"], float),
                                  cos=None if s.get("p_cos") is None else np.log(np.clip(s["p_cos"], 1e-12, None)),
                                  base=r["fm"])
    return R


def score(x, w, ln):
    return (1 - w) * (x["l0n"] if ln else x["l0r"]) + w * x["s1"]


def loeo(keys, envs, grid, correct):
    """correct(k, cfg) -> bool. 반환: (예측 정답 dict, fold별 선택 cfg)"""
    out, chosen = {}, []
    for e in envs:
        tr = [k for k in keys if envs[k] != e] if False else None
    env_of = envs
    E = sorted(set(env_of.values()))
    for e in E:
        tr = [k for k in keys if env_of[k] != e]; te = [k for k in keys if env_of[k] == e]
        best = max(grid, key=lambda c: sum(correct(k, c) for k in tr))
        chosen.append(best)
        for k in te:
            out[k] = correct(k, best)
    return out, chosen


def report(name, out, base, keys):
    a = np.mean([out[k] for k in keys]); b = np.mean([base[k] for k in keys])
    up = sum(out[k] and not base[k] for k in keys); dn = sum(base[k] and not out[k] for k in keys)
    p = binomtest(up, up + dn).pvalue if up + dn else 1.0
    print(f"| {name} | {a:.4f} | {100*(a-b):+.2f}%p | {up} / {dn} | {p:.3g} |")


def main(dirs):
    W = [round(0.1 * i, 1) for i in range(0, 8)]
    print("| 설정 (LOEO로 선택) | FM | 현재 대비 | 오답→정답 / 정답→오답 | McNemar p |")
    print("|---|---|---|---|---|")
    data = {}
    for d in dirs:
        tag = d.rstrip("/").split("/")[-2]
        for mode in ["single", "single_prior"]:
            try:
                R = load(f"{d}/{mode}.jsonl")
            except FileNotFoundError:
                continue
            data[(tag, mode)] = R
            keys = sorted(R); envs = {k: R[k]["env"] for k in keys}; base = {k: bool(R[k]["base"]) for k in keys}
            # 1) S1 가중치 × 길이 보정
            grid = list(itertools.product(W, [True, False]))
            out, ch = loeo(keys, envs, grid, lambda k, c: int(np.argmax(score(R[k], *c))) == R[k]["g"])
            report(f"{tag}/{mode}: S1 가중치·길이보정 {sorted(set(ch))}", out, base, keys)
            # 2) + p_cos 가중치 (prior만)
            if mode == "single_prior":
                L = [0.0, 0.02, 0.05, 0.1, 0.2]
                def c2(k, c):
                    x = R[k]; w, lam = c
                    T = 8.0 if tag == "main" else 4.0
                    s = score(x, w, True) / T
                    p = np.exp(s - s.max()); p /= p.sum()
                    q = np.exp(x["cos"]); q /= q.sum()
                    return int(np.argmax((1 - lam) * p + lam * q)) == x["g"]
                out, ch = loeo(keys, envs, list(itertools.product(W, L)), c2)
                report(f"{tag}/{mode}: S1 가중치 + p_cos 비중 {sorted(set(ch))}", out, base, keys)
    # 3) 두 백본 앙상블 (같은 샘플)
    for mode in ["single", "single_prior"]:
        if ("main", mode) in data and ("gemma", mode) in data:
            Q, G = data[("main", mode)], data[("gemma", mode)]
            keys = sorted(set(Q) & set(G)); envs = {k: Q[k]["env"] for k in keys}
            base = {k: bool(Q[k]["base"]) for k in keys}
            grid = list(itertools.product([0.2, 0.3, 0.4, 0.5], [0.3, 0.4, 0.5], [0.3, 0.4, 0.5, 0.6, 0.7]))
            def c3(k, c):
                wq, wg, a = c
                sq = score(Q[k], wq, True); sg = score(G[k], wg, True)
                sq = sq - np.logaddexp.reduce(sq); sg = sg - np.logaddexp.reduce(sg)
                return int(np.argmax(a * sq + (1 - a) * sg)) == Q[k]["g"]
            out, ch = loeo(keys, envs, grid, c3)
            report(f"Qwen+Gemma 앙상블 ({mode}) {sorted(set(ch))}", out, base, keys)


if __name__ == "__main__":
    main(sys.argv[1:])
