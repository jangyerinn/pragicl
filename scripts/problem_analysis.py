"""
본 실험(main) 결과 jsonl을 샘플 단위로 분석해 "어디서 왜 효과가 없었는지"를 표로 낸다.
GPU 불필요 (jsonl만 읽음).

    python scripts/problem_analysis.py results/main/K5 > results/PROBLEM_ANALYSIS.md

분석 항목
  A. 검색: 제안 검색(single_prior)이 baseline(single)과 다른 예시를 골랐는가, 그게 예측을 바꿨는가
  B. 채점: L0 / L1(S1 결합) / 임베딩 cosine 각각의 정확도, S1이 바꾼 예측의 득실
  C. 오류 구조: 대상/목적지 중 무엇을 틀리는가, 어떤 방해 후보에 속는가
  D. 확신도: margin이 오답을 가려내는가 (멀티턴 gate가 작동할 수 있는 조건)
  E. 멀티턴: 진입·질문·자기응답·갱신 단계별로 어디서 득실이 생기는가
  F. 환경: 환경별 FM과 선택된 source 환경
"""
import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pragicl.text_utils import parse_action, phrase_same, relation_compatible  # noqa: E402


def load(path):
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                out[r["exemplar_id"]] = r
    return out


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "-"


def argmax(v):
    return max(range(len(v)), key=lambda i: v[i])


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")
    print()


def elem_match(cand, gt):
    """(대상 일치, 목적지 일치)"""
    a, b = parse_action(cand), parse_action(gt)
    t = phrase_same(a.target, b.target)
    d = phrase_same(a.destination, b.destination) and relation_compatible(a.relation, b.relation)
    return t, d


POS_WORDS = re.compile(r"\b(left|right|center|middle|front|back|behind|top|bottom|upper|lower|first|second|third)\b")
def sec_A(S, P):
    print("## A. 검색: 제안 검색이 실제로 무엇을 바꿨나\n")
    ids = sorted(set(S) & set(P))
    n = len(ids)
    same_set = overlap = 0
    same_env_as_sem = 0
    pred_same = 0
    win = loss = both_ok = both_ng = 0
    sem_s, sem_p = [], []
    gtp_diff = []
    for i in ids:
        s, p = S[i]["single"], P[i]["single"]
        ps = {x["id"] for x in s.get("positives", [])}
        pp = {x["id"] for x in p.get("positives", [])}
        if ps == pp:
            same_set += 1
        if ps & pp:
            overlap += 1
        envs_s = {x.get("env") for x in s.get("positives", [])}
        if set(p.get("selected_envs") or []) & envs_s:
            same_env_as_sem += 1
        sem_s.append(sum(x.get("sem", 0) for x in s.get("positives", [])) / max(1, len(s.get("positives", []))))
        sem_p.append(sum(x.get("sem", 0) for x in p.get("positives", [])) / max(1, len(p.get("positives", []))))
        if S[i]["pred"] == P[i]["pred"]:
            pred_same += 1
        a, b = S[i]["fm"], P[i]["fm"]
        if a and b: both_ok += 1
        elif not a and not b: both_ng += 1
        elif b: win += 1
        else: loss += 1
        g = S[i]["candidates"].index(S[i]["gt"]) if S[i]["gt"] in S[i]["candidates"] else None
        if g is not None:
            gtp_diff.append(abs(s["belief"][g] - p["belief"][g]))
    table(["항목", "값"], [
        ["비교 샘플 수", n],
        ["두 방법이 고른 예시 2개가 완전히 같음", pct(same_set, n)],
        ["예시가 1개 이상 겹침", pct(overlap, n)],
        ["제안 검색이 고른 환경이 baseline 예시의 환경과 겹침", pct(same_env_as_sem, n)],
        ["예시 평균 의미 유사도 (baseline / 제안)", f"{sum(sem_s)/n:.3f} / {sum(sem_p)/n:.3f}"],
        ["**최종 예측이 같음**", f"**{pct(pred_same, n)}**"],
        ["정답 후보 확률의 평균 변화량 |Δ|", f"{sum(gtp_diff)/max(1,len(gtp_diff)):.3f}"],
        ["둘 다 정답 / 둘 다 오답", f"{both_ok} / {both_ng}"],
        ["제안만 정답 / baseline만 정답", f"{win} / {loss}"],
    ])

    # 예시 유사도가 높을수록 맞히는가
    print("**예시 유사도 구간별 FM** — 예시가 질의와 비슷할수록 정확도가 오르는지 (오르지 않으면 모델이 예시 내용을 거의 쓰지 않는다는 뜻)\n")
    rows = []
    for name, R, sems in [("baseline", S, sem_s), ("제안", P, sem_p)]:
        pairs = sorted(zip(sems, [R[i]["fm"] for i in ids]))
        q = len(pairs) // 4
        cells = []
        for k in range(4):
            chunk = pairs[k * q:(k + 1) * q] if k < 3 else pairs[3 * q:]
            if chunk:
                cells.append(f"{chunk[0][0]:.2f}~{chunk[-1][0]:.2f}: {sum(x[1] for x in chunk)/len(chunk):.3f}")
        rows.append([name] + cells)
    table(["검색", "하위 25%", "25~50%", "50~75%", "상위 25%"], rows)

    # 선택 환경 분포
    sel = Counter()
    per_target = defaultdict(Counter)
    for i in ids:
        for e in P[i]["single"].get("selected_envs") or []:
            sel[e] += 1
            per_target[P[i]["env"]][e] += 1
    print("**Stage 1이 고른 source 환경 분포 (전체)**\n")
    table(["source 환경", "선택 비율"], [[e, pct(c, n)] for e, c in sel.most_common()])
    print("**target 환경별 상위 선택 환경**\n")
    rows = []
    for t in sorted(per_target):
        tot = sum(per_target[t].values())
        top = per_target[t].most_common(3)
        rows.append([t, ", ".join(f"{e} {pct(c, tot)}" for e, c in top), len(per_target[t])])
    table(["target", "상위 3개", "선택된 환경 종류 수"], rows)
def sec_B(R, name):
    print(f"## B. 채점 구성 — {name}\n")
    n = 0
    acc = Counter()
    s1_win = s1_loss = s1_flip = 0
    for r in R.values():
        s = r["single"]
        if r["gt"] not in r["candidates"]:
            continue
        g = r["candidates"].index(r["gt"])
        n += 1
        for k in ["p_l0", "p_l1", "p_cos", "belief"]:
            if s.get(k):
                acc[k] += argmax(s[k]) == g
        if s.get("p_l0") and s.get("p_l1"):
            a, b = argmax(s["p_l0"]), argmax(s["p_l1"])
            if a != b:
                s1_flip += 1
                if b == g: s1_win += 1
                elif a == g: s1_loss += 1
    rows = [["L0 (명령→행동 확률만)", f"{acc['p_l0']/n:.4f}", "VLM이 후보를 직접 고르는 확률"],
            ["L1 (L0 + S1)", f"{acc['p_l1']/n:.4f}", "S1(행동→명령 확률)을 0.5 가중으로 결합"]]
    has_cos = any(r["single"].get("p_cos") for r in R.values())
    if has_cos:
        rows.append(["p_cos 단독", f"{acc['p_cos']/n:.4f}",
                     "후보와 target 환경 calibration 명령(텍스트 prior)의 임베딩 유사도 — 질의를 보지 않음"])
    rows.append(["최종" + (" (L1 0.95 + p_cos 0.05)" if has_cos else " (= L1)"), f"{acc['belief']/n:.4f}", ""])
    table(["점수", "정확도", "설명"], rows)
    if has_cos:
        fl = w = l = 0
        for r in R.values():
            s = r["single"]
            if r["gt"] not in r["candidates"] or not s.get("p_l1"):
                continue
            g = r["candidates"].index(r["gt"])
            a, b = argmax(s["p_l1"]), argmax(s["belief"])
            if a != b:
                fl += 1
                w += b == g
                l += a == g
        print(f"p_cos 결합이 L1의 1위를 바꾼 샘플: {fl}개 → 오답→정답 {w}, 정답→오답 {l}\n")
    print(f"S1이 L0의 1위를 바꾼 샘플: {s1_flip}개 ({pct(s1_flip, n)}) → 오답→정답 {s1_win}, 정답→오답 {s1_loss}\n")
def sec_C(R, name):
    print(f"## C. 오류 구조 — {name}\n")
    n = len(R)
    err = [r for r in R.values() if not r["fm"]]
    kind = Counter()
    hard_pick = 0
    for r in err:
        t, d = elem_match(r["pred"], r["gt"])
        if t and not d: kind["목적지만 틀림"] += 1
        elif d and not t: kind["대상만 틀림"] += 1
        elif not t and not d: kind["둘 다 틀림"] += 1
        else: kind["표현 차이(사실상 같음)"] += 1
        if t != d:
            hard_pick += 1
    print(f"오답 {len(err)}개 / {n}개 (FM {1 - len(err)/n:.4f})\n")
    table(["오답 유형", "개수", "비율"], [[k, c, pct(c, len(err))] for k, c in kind.most_common()])
    print(f"정답과 한 요소만 다른 '어려운' 방해 후보를 고른 비율: {pct(hard_pick, len(err))}\n")

    # 위치어 포함 여부
    rows = []
    for lab, f in [("정답에 위치어 있음 (left/right/front...)", lambda r: bool(POS_WORDS.search(r["gt"].lower()))),
                   ("정답에 위치어 없음", lambda r: not POS_WORDS.search(r["gt"].lower())),
                   ("명령에 위치어 있음", lambda r: bool(POS_WORDS.search(r["command"].lower()))),
                   ("명령에 위치어 없음", lambda r: not POS_WORDS.search(r["command"].lower()))]:
        sub = [r for r in R.values() if f(r)]
        if sub:
            rows.append([lab, len(sub), f"{sum(r['fm'] for r in sub)/len(sub):.4f}"])
    table(["조건", "N", "FM"], rows)

    # 같은 물체 이름이 후보에 여러 번 (예: milk on the left / milk on the right)
    def dup_target(r):
        heads = [parse_action(c).target.split()[-1] if parse_action(c).target else "" for c in r["candidates"]]
        gt_head = parse_action(r["gt"]).target.split()[-1] if parse_action(r["gt"]).target else ""
        return heads.count(gt_head) >= 2 and gt_head
    sub1 = [r for r in R.values() if dup_target(r)]
    sub0 = [r for r in R.values() if not dup_target(r)]
    table(["후보 구성", "N", "FM"], [
        ["정답 물체와 같은 이름의 물체가 다른 후보에도 있음 (위치·속성으로 구분해야 함)", len(sub1),
         f"{sum(r['fm'] for r in sub1)/max(1,len(sub1)):.4f}"],
        ["정답 물체 이름이 후보 중 유일", len(sub0), f"{sum(r['fm'] for r in sub0)/max(1,len(sub0)):.4f}"],
    ])

    print("**오답 예시 (무작위 10개)**\n")
    import random
    rng = random.Random(0)
    rows = []
    for r in rng.sample(err, min(10, len(err))):
        rows.append([r["env"], r["command"].replace("|", "/"), r["gt"], r["pred"],
                     f"{r['single']['margin']:.2f}", os.path.basename(str(r.get("image", "")).replace("\\", "/"))])
    table(["env", "명령", "정답", "예측", "margin", "이미지"], rows)
def sec_D(R, name):
    print(f"## D. 확신도(margin)가 오답을 가려내는가 — {name}\n")
    bins = [0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.01]
    rows = []
    n = len(R)
    n_err = sum(1 for r in R.values() if not r["fm"])
    for lo, hi in zip(bins, bins[1:]):
        sub = [r for r in R.values() if lo <= r["single"]["margin"] < hi]
        if not sub:
            continue
        e = sum(1 for r in sub if not r["fm"])
        rows.append([f"{lo:.1f}~{min(hi,1):.1f}", len(sub), f"{sum(r['fm'] for r in sub)/len(sub):.3f}",
                     f"{e} ({pct(e, n_err)})"])
    table(["margin 구간", "N", "FM", "오답 수 (전체 오답 중)"], rows)
    conf_err = sum(1 for r in R.values() if not r["fm"] and r["single"]["margin"] > 0.3)
    print(f"margin > 0.3 인 '확신 있는 오답': {conf_err}개 = 전체 오답의 {pct(conf_err, n_err)} "
          f"→ threshold 0.30까지 올려도 멀티턴에 들어가지 못하는 오답\n")
def sec_E(M, name):
    print(f"## E. 멀티턴 단계별 분석 — {name}\n")
    ent = [r for r in M.values() if r["mt_entered"]]
    if not ent:
        print("진입 샘플 없음\n")
        return
    n = len(M)
    ok0 = [r for r in ent if r["single_fm"]]
    ng0 = [r for r in ent if not r["single_fm"]]
    table(["단계", "값"], [
        ["진입", f"{len(ent)} / {n} ({pct(len(ent), n)})"],
        ["진입 시 이미 정답이던 샘플", f"{len(ok0)} ({pct(len(ok0), len(ent))})"],
        ["  → 멀티턴 후 오답으로 바뀜 (-flip)", f"{sum(1 for r in ok0 if not r['fm'])}"],
        ["진입 시 오답이던 샘플", f"{len(ng0)} ({pct(len(ng0), len(ent))})"],
        ["  → 정답으로 회복 (+flip)", f"{sum(1 for r in ng0 if r['fm'])}"],
        ["  → 정답 후보가 1·2위 안에 있었음 (회복 가능)", f"{sum(1 for r in ng0 if _gt_rank(r) <= 2)}"],
        ["최종 1위가 처음 1위와 같음", pct(sum(1 for r in ent if _top(r, 'initial_belief') == _top(r, 'final_belief')), len(ent))],
    ])

    # 턴 단위
    turns = []
    for r in ent:
        g = r["candidates"].index(r["gt"]) if r["gt"] in r["candidates"] else None
        for t in (r["multiturn"] or {}).get("turns", []):
            turns.append((r, t, g))
    if not turns:
        return
    rows = []
    by = defaultdict(list)
    for r, t, g in turns:
        by[(t.get("kind"), t.get("slot"))].append((r, t, g))
    for (k, s), L in sorted(by.items(), key=lambda x: -len(x[1])):
        up = sum(1 for r, t, g in L if g is not None and t["belief_after"][g] > t["belief_before"][g])
        conf_yes = sum(1 for r, t, g in L if t.get("answer_p_yes", 0.5) > 0.9 or t.get("answer_p_yes", 0.5) < 0.1)
        top_up = sum(1 for r, t, g in L if t["belief_after"][argmax(t["belief_before"])] >= t["belief_before"][argmax(t["belief_before"])])
        rows.append([f"{k}:{s}", len(L), pct(up, len(L)), pct(top_up, len(L)), pct(conf_yes, len(L)),
                     f"{sum(t.get('info_gain', 0) for _, t, _ in L)/len(L):.3f}"])
    table(["단계:슬롯", "턴 수", "정답 확률 상승", "기존 1위 확률 유지·상승", "자기응답 확신(p<0.1 또는 >0.9)", "평균 정보이득"], rows)

    # 자기응답이 맞았는가: 질문 대상이 정답이면 yes가 맞는 답
    right = wrong = 0
    for r, t, g in turns:
        lik = t.get("lik_yes")
        if g is None or not lik or abs(lik[g] - 0.5) < 0.1:   # 정답 후보와 무관한 질문은 제외
            continue
        truth_yes = lik[g] > 0.5          # 정답 후보 기준으로 yes여야 하는 질문인가
        ans_yes = t.get("answer_p_yes", 0.5) > 0.5
        if truth_yes == ans_yes: right += 1
        else: wrong += 1
    print(f"**자기응답 정확도**(정답 후보 기준으로 맞는 yes/no를 했는가): {right}/{right + wrong} = {pct(right, right + wrong)}\n")

    print("**-flip 예시 (맞던 답을 멀티턴이 틀리게 바꾼 경우, 최대 8개)**\n")
    rows = []
    for r in [r for r in ok0 if not r["fm"]][:8]:
        t0 = (r["multiturn"] or {}).get("turns", [{}])[0]
        rows.append([r["command"].replace("|", "/"), r["gt"], r["pred"], t0.get("question", "").replace("|", "/"),
                     f"{t0.get('answer_p_yes', float('nan')):.2f}"])
    table(["명령", "정답", "멀티턴 후 예측", "첫 질문", "P(yes)"], rows)


def _top(r, key):
    return argmax(r["multiturn"][key])


def _gt_rank(r):
    if r["gt"] not in r["candidates"]:
        return 99
    b = r["multiturn"]["initial_belief"]
    g = r["candidates"].index(r["gt"])
    return 1 + sum(1 for x in b if x > b[g])
def sec_F(S, P):
    print("## F. 환경별\n")
    envs = sorted({r["env"] for r in S.values()})
    rows = []
    for e in envs:
        s = [r for r in S.values() if r["env"] == e]
        p = [P[r["exemplar_id"]] for r in s if r["exemplar_id"] in P]
        sel = Counter(x for r in p for x in (r["single"].get("selected_envs") or []))
        rows.append([e, len(s), f"{sum(r['fm'] for r in s)/len(s):.3f}", f"{sum(r['fm'] for r in p)/max(1,len(p)):.3f}",
                     f"{(sum(r['fm'] for r in p)/max(1,len(p)) - sum(r['fm'] for r in s)/len(s))*100:+.1f}%p",
                     sel.most_common(1)[0][0] if sel else "-"])
    table(["target 환경", "N", "baseline FM", "제안 FM", "차이", "최빈 선택 환경"], rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="예: results/main/K5")
    ap.add_argument("--thr", default="0.10", help="멀티턴 분석할 threshold")
    a = ap.parse_args()
    d = a.run_dir
    S = load(os.path.join(d, "single.jsonl"))
    P = load(os.path.join(d, "single_prior.jsonl"))
    MN = load(os.path.join(d, f"multiturn_noprior_thr{a.thr}.jsonl"))
    MP = load(os.path.join(d, f"multiturn_thr{a.thr}.jsonl"))
    M20 = load(os.path.join(d, "multiturn_noprior_thr0.20.jsonl"))
    print(f"# 문제 분석 ({d})\n")
    print(f"single {len(S)} · single_prior {len(P)} · multiturn_noprior_thr{a.thr} {len(MN)} · multiturn_thr{a.thr} {len(MP)}\n")
    if S and P:
        sec_A(S, P)
    if S:
        sec_B(S, "baseline(single)")
    if P:
        sec_B(P, "제안(single_prior)")
    if S:
        sec_C(S, "baseline(single)")
        sec_D(S, "baseline(single)")
    if MN:
        sec_E(MN, f"multiturn_noprior thr {a.thr}")
    if M20:
        sec_E(M20, "multiturn_noprior thr 0.20")
    if MP:
        sec_E(MP, f"multiturn(prior) thr {a.thr}")
    if S and P:
        sec_F(S, P)


if __name__ == "__main__":
    main()
