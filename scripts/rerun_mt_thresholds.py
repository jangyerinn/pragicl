"""
최종 설정(S1 = Gemma)의 단일턴 결과를 그대로 두고, 되묻기 기준값(threshold)만 바꿔 다시 돌린다.

되묻기는 단일턴 belief와 되묻기 모델(Qwen3-VL-8B, 원본 해상도)만 쓰므로, 저장된 single_prior 기록의
belief에서 시작하면 L0·S1을 다시 계산하지 않아도 run_experiment.py와 같은 결과가 나온다.
한 샘플 안에서 같은 질문은 threshold가 달라도 같으므로, 모델 호출을 샘플 단위로 캐시해 재사용한다.

  python scripts/rerun_mt_thresholds.py --src results/main/K5/single_prior.jsonl \
      --out results/thresholds/multiturn_prior.jsonl
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pragicl.backends import make_scorer  # noqa: E402
from pragicl.backends.vl_inputs import load_image  # noqa: E402
from pragicl.config import FrameworkConfig  # noqa: E402
from pragicl.data import load_environments  # noqa: E402
from pragicl.metrics import full_match  # noqa: E402
from pragicl.multiturn import MultiTurnClarifier, margin  # noqa: E402

THRS = [0.10, 0.15, 0.20, 0.25, 0.30]


class Memo:
    """샘플 하나 안에서 같은 입력의 generate / yes_no 호출을 재사용 (greedy라 결과가 같다)."""

    def __init__(self, scorer):
        self.s, self.cache, self.hits, self.calls = scorer, {}, 0, 0

    def reset(self):
        self.cache = {}

    @staticmethod
    def _key(name, system, content, extra=None):
        parts = tuple((c["type"], c.get("text") if c["type"] == "text" else id(c.get("image")))
                      for c in content)
        return (name, system, parts, extra)

    def _call(self, key, fn):
        self.calls += 1
        if key in self.cache:
            self.hits += 1
            return self.cache[key]
        v = fn()
        self.cache[key] = v
        return v

    def generate(self, system, content, max_new_tokens=64):
        return self._call(self._key("gen", system, content, max_new_tokens),
                          lambda: self.s.generate(system, content, max_new_tokens))

    def yes_no(self, system, content):
        return self._call(self._key("yn", system, content), lambda: self.s.yes_no(system, content))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="results/main/K5/single_prior.jsonl")
    ap.add_argument("--out", default="results/thresholds/multiturn_prior.jsonl")
    ap.add_argument("--json_path", default="label_filtered.json")
    ap.add_argument("--image_root", default="Image")
    ap.add_argument("--mt_max_pixels", type=int, default=921600)
    ap.add_argument("--thresholds", nargs="+", type=float, default=THRS)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    cfg = FrameworkConfig()
    envs = load_environments(a.json_path, a.image_root, "all")
    by_id = {ex.exemplar_id: ex for e in envs for ex in e.exemplars}

    recs = [json.loads(l) for l in open(a.src, encoding="utf-8") if l.strip()]
    tmax = max(a.thresholds)
    todo = [r for r in recs if margin(r["single"]["belief"]) <= tmax]
    if a.limit:
        todo = todo[:a.limit]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["exemplar_id"] for l in open(a.out, encoding="utf-8") if l.strip()}
    todo = [r for r in todo if r["exemplar_id"] not in done]
    print(f"[thr] 전체 {len(recs)}개 중 margin ≤ {tmax}: 남은 {len(todo)}개 (완료 {len(done)}개)")

    scorer = make_scorer("qwen", cfg)
    scorer = copy.copy(scorer)
    scorer.max_pixels = a.mt_max_pixels
    memo = Memo(scorer)

    t0 = time.time()
    with open(a.out, "a", encoding="utf-8") as f:
        for i, r in enumerate(todo, 1):
            s = r["single"]
            context = []
            for p in s["positives"][: cfg.mt_context_examples]:
                ex = by_id.get(p["id"])
                if ex is not None:
                    context.append((ex.command, ex.resolved_action))
            image = load_image(r["image"], a.mt_max_pixels, cfg.image_factor)
            memo.reset()
            out = {"exemplar_id": r["exemplar_id"], "env": r["env"], "gt": r["gt"],
                   "single_pred": r["pred"], "single_fm": r["fm"], "init_margin": margin(s["belief"]),
                   "by_thr": {}}
            for thr in sorted(a.thresholds):
                mt = MultiTurnClarifier(
                    memo, threshold=thr, max_turns=cfg.max_turns, beta=cfg.belief_beta,
                    n_questions=cfg.n_question_candidates,
                    use_self_clarification=cfg.use_self_clarification, self_clar_mode=cfg.self_clar_mode,
                    min_info_gain=cfg.min_info_gain)
                res = mt.run(image, r["command"], r["candidates"], s["belief"],
                             context=context or None, amb_types=s["ambiguity"]["types"])
                out["by_thr"][f"{thr:.2f}"] = {
                    "pred": res.resolved_action, "fm": float(full_match(res.resolved_action, r["gt"])),
                    "entered": res.entered, "n_turns": res.n_turns,
                    "self_clar": res.used_self_clarification, "turns": res.turns}
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()
            if i % 25 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"[thr] {i}/{len(todo)}  {el / i:.1f}초/개  남은 약 {el / i * (len(todo) - i) / 60:.0f}분  "
                      f"캐시 재사용 {memo.hits}/{memo.calls}", flush=True)
    print("[thr] 완료:", a.out)


if __name__ == "__main__":
    main()
