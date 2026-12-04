"""
데이터 JSON 구조 확인 + 로더가 제대로 읽는지 점검.
  python scripts/inspect_data.py --json_path ... --image_root ...
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pragicl.data import load_environments  # noqa: E402
from pragicl.text_utils import parse_action  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json_path", required=True)
    ap.add_argument("--image_root", default=None)
    ap.add_argument("--mode_filter", default="all")
    a = ap.parse_args()

    raw = json.load(open(a.json_path, encoding="utf-8"))
    first = raw[0] if isinstance(raw, list) else raw
    print("[raw] top-level type:", type(raw).__name__,
          "| len:", len(raw) if hasattr(raw, "__len__") else "-")
    print("[raw] first record (앞 1500자):")
    print(json.dumps(first, ensure_ascii=False, indent=1)[:1500])

    envs = load_environments(a.json_path, a.image_root, a.mode_filter)
    print(f"\n[parsed] {len(envs)} environments")
    for e in envs:
        n_img = sum(1 for x in e.exemplars if x.image_path and os.path.exists(x.image_path))
        print(f"  {e.env_id:20s} N={len(e.exemplars):4d}  images found={n_img}")
    x = envs[0].exemplars[0]
    print("\n[sample]")
    print("  command :", x.command)
    print("  action  :", x.resolved_action)
    print("  image   :", x.image_path)
    print("  elements:", parse_action(x.resolved_action).as_dict())


if __name__ == "__main__":
    main()
