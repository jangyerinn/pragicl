"""더미 백엔드 검증용 합성 데이터 (3개 환경 × 22개, 장면 이미지 포함)."""
from __future__ import annotations

import json
import os
import random
import sys

from PIL import Image, ImageDraw

ENVS = {
    "Kitchen": {"color": (230, 200, 160),
                "objects": ["ketchup", "mayonnaise", "salt", "cup", "plate"],
                "dests": ["black tray", "sink", "frying pan", "basket"]},
    "Office": {"color": (180, 200, 230),
               "objects": ["pen holder", "stapler", "mug", "notebook", "tape"],
               "dests": ["desk", "shelf", "drawer", "tablet"]},
    "Unmanned_Store": {"color": (200, 230, 180),
                       "objects": ["snack", "drink", "ramen", "gum", "water bottle"],
                       "dests": ["display rack", "basket", "counter", "fridge"]},
}
TEMPLATES = [
    ("Move the {o} {rel} the {d}", "Pick up the {o} and move it {rel} the {d}."),
    ("Put it {rel} the {d}", "Pick up the {o} and move it {rel} the {d}."),
    ("Move the {o} up there", "Pick up the {o} and move it {rel} the {d}."),
    ("The {o} should be {rel} the {d}", "Pick up the {o} and move it {rel} the {d}."),
    ("Clean up", "Pick up the {o} and move it {rel} the {d}."),
]
RELS = ["onto", "into", "in front of"]


def main(out_dir):
    rng = random.Random(0)
    img_dir = os.path.join(out_dir, "Image")
    data = []
    for env, spec in ENVS.items():
        os.makedirs(os.path.join(img_dir, env), exist_ok=True)
        for i in range(22):
            o, d = rng.choice(spec["objects"]), rng.choice(spec["dests"])
            rel = rng.choice(RELS)
            cmd_t, act_t = rng.choice(TEMPLATES)
            scene = i % 6
            path = os.path.join(img_dir, env, f"scene_{scene}.png")
            if not os.path.exists(path):
                im = Image.new("RGB", (320, 240), spec["color"])
                dr = ImageDraw.Draw(im)
                dr.text((10, 10), f"{env} scene {scene}", fill=(0, 0, 0))
                dr.rectangle([40 + scene * 20, 80, 120 + scene * 20, 160], outline=(0, 0, 0), width=3)
                im.save(path)
            data.append({"id": f"{env}_{i:03d}", "env": env, "mode": "REASONING",
                         "image": os.path.relpath(path, img_dir),
                         "command": cmd_t.format(o=o, d=d, rel=rel),
                         "resolved_action": act_t.format(o=o, d=d, rel=rel)})
    json.dump(data, open(os.path.join(out_dir, "synthetic.json"), "w"), indent=1)
    print("written", len(data), "records to", out_dir)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/synth")
