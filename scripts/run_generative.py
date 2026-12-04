"""
가장 단순한 VLM 베이스라인 (생성형): 예시·후보 목록·시스템 프롬프트 없이
장면 이미지 + 명령만 주고, 실행할 행동을 한 문장으로 직접 쓰게 한다 (greedy).

test 샘플과 후보는 기존 실행 기록(기본: results/zero 제로샷 실행)에서 그대로 가져온다.
후보는 프롬프트에 넣지 않고, 채점(scripts/eval_generative.py)에서만 쓴다.

  python scripts/run_generative.py --out results/generative/gen.jsonl
  python scripts/run_generative.py --backend dummy --limit 5   # 로컬 점검
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pragicl.backends import make_scorer  # noqa: E402
from pragicl.backends.vl_inputs import load_image  # noqa: E402
from pragicl.config import FrameworkConfig  # noqa: E402

PROMPT = ("Command: {cmd}\n"
          "What exact action should the robot perform? "
          "Answer with one explicit action sentence only.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="results/zero/K5/single.jsonl")
    ap.add_argument("--out", default="results/generative/gen.jsonl")
    ap.add_argument("--backend", default="qwen", choices=["qwen", "dummy"])
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--max_pixels", type=int, default=448 * 448,
                    help="다른 조건과 같은 이미지 크기 (원본은 921600)")
    ap.add_argument("--max_new_tokens", type=int, default=48)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    cfg = FrameworkConfig(score_model=a.model, max_pixels=a.max_pixels)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["exemplar_id"] for l in open(a.out, encoding="utf-8") if l.strip()}
    recs = [json.loads(l) for l in open(a.src, encoding="utf-8") if l.strip()]
    if a.limit:
        recs = recs[:a.limit]
    todo = [r for r in recs if r["exemplar_id"] not in done]
    print(f"[gen] 원본 {len(recs)}개, 완료 {len(done)}개, 남은 {len(todo)}개, 이미지 상한 {a.max_pixels}")

    scorer = make_scorer(a.backend, cfg)
    t0 = time.time()
    with open(a.out, "a", encoding="utf-8") as f:
        for i, r in enumerate(todo, 1):
            img = load_image(r["image"], a.max_pixels, cfg.image_factor) if r.get("image") and a.backend != "dummy" else None
            content = ([{"type": "image", "image": img}] if img is not None else []) + \
                      [{"type": "text", "text": PROMPT.format(cmd=r["command"])}]
            gen = scorer.generate(None, content, a.max_new_tokens)
            f.write(json.dumps({k: r[k] for k in ["exemplar_id", "env", "command", "gt", "candidates", "image"]}
                               | {"gen": gen}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 100 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"[gen] {i}/{len(todo)}  {el / i:.2f}초/개  예: {r['command']!r} -> {gen!r}")
    print("[gen] 완료:", a.out)


if __name__ == "__main__":
    main()
