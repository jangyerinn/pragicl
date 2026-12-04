"""
Visual grounding — 물체 카탈로그 + open-vocabulary detection .

  카탈로그: 로봇이 다룰 물체 이름 목록. label_filtered의 target_object 필드 + 정답 행동의 짧은
            목적지 구(tray, basket …)로 만든다. 9개 환경 전체를 합친 하나의 목록을 모든 장면에
            똑같이 준다 (물체 이름 목록은 미리 등록돼 있다고 가정하고, 어떤 물체가 이 장면에
            있는지는 알려주지 않는다).
  검출    : OWLv2로 카탈로그 이름을 텍스트 질의로 써서 장면의 물체를 찾고, 위치를 이미지 가로
            3등분(left / center / right)으로 말로 바꾼다. 결과는 이미지 파일명 단위로 캐시한다.
  프롬프트: "Objects the robot knows: …" (catalog) / "Objects detected in the scene: cola (left), …"
            (detect) 를 장면 이미지 뒤에 텍스트로 넣는다. 이미지에 표시는 하지 않는다.

이 모듈의 동기 (최종 실험 결과): 남은 오류가 범주·대명사·속성 지칭("the drink", "the red one")에
몰려 있고, 이는 예시 선택이 아니라 '장면 속 어떤 물체인가'의 문제다.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Optional

from .text_utils import parse_action


_POS_WORDS = {"left", "right", "front", "back", "middle", "center", "far"}


def _strip_position(name: str) -> str:
    """'left black shoe' → 'black shoe'. 위치는 검출 박스에서 따로 붙인다."""
    ws = name.split()
    while ws and ws[0] in _POS_WORDS:
        ws = ws[1:]
    return " ".join(ws)


def build_catalog(envs) -> list[str]:
    names = set()
    for e in envs:
        for x in e.exemplars:
            t = _strip_position(str(x.meta.get("target_object", "") or "").strip().lower())
            if t:
                names.add(t)
            d = _strip_position(parse_action(x.resolved_action).destination.lower())
            if 0 < len(d.split()) <= 2:
                names.add(d)
    return sorted(names)


def _position(box, width: float) -> str:
    cx = (box[0] + box[2]) / 2.0
    if cx < width / 3:
        return "left"
    if cx > 2 * width / 3:
        return "right"
    return "center"


class OwlDetector:
    def __init__(self, model_name: str = "google/owlv2-base-patch16-ensemble",
                 device: str = "cuda", threshold: float = 0.2, max_objects: int = 8,
                 per_name: int = 2):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.torch = torch
        self.processor = Owlv2Processor.from_pretrained(model_name)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_name).to(device).eval()
        self.device = device
        self.threshold, self.max_objects, self.per_name = threshold, max_objects, per_name
        self.model_name = model_name

    def detect(self, image, queries: list[str]) -> list[dict]:
        torch = self.torch
        image = image.convert("RGB")
        inputs = self.processor(text=[queries], images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model(**inputs)
        # OWLv2는 이미지를 정사각형으로 패딩하므로 긴 변 기준 정사각형 크기로 후처리한다
        side = max(image.size)
        sizes = torch.tensor([[side, side]], device=self.device)
        post = (getattr(self.processor, "post_process_grounded_object_detection", None)
                or self.processor.post_process_object_detection)   # transformers 5.x / 4.x
        res = post(out, threshold=self.threshold, target_sizes=sizes)[0]
        dets = []
        for score, label, box in zip(res["scores"].tolist(), res["labels"].tolist(),
                                     res["boxes"].tolist()):
            dets.append({"name": queries[label], "score": round(score, 4),
                         "box": [round(v, 1) for v in box],
                         "pos": _position(box, image.size[0])})
        dets.sort(key=lambda d: -d["score"])
        kept, count = [], {}
        for d in dets:   # 이름별 상위 per_name개, 같은 이름·같은 위치 중복 제거
            if count.get(d["name"], 0) >= self.per_name:
                continue
            if any(k["name"] == d["name"] and k["pos"] == d["pos"] for k in kept):
                continue
            kept.append(d)
            count[d["name"]] = count.get(d["name"], 0) + 1
            if len(kept) >= self.max_objects:
                break
        return kept


class GroundingStore:
    """이미지 파일명 → 검출 결과 캐시 (json). 설정(모델·임계값·카탈로그)이 바뀌면 파일이 분리된다."""

    def __init__(self, catalog: list[str], cache_dir: str, model_name: str,
                 threshold: float, max_objects: int):
        self.catalog = catalog
        key = hashlib.md5(json.dumps([catalog, model_name, threshold, max_objects]).encode()).hexdigest()[:8]
        self.cache_path = os.path.join(cache_dir, f"grounding_{key}.json")
        self.model_name, self.threshold, self.max_objects = model_name, threshold, max_objects
        self.dets: dict[str, list] = {}
        if os.path.exists(self.cache_path):
            self.dets = json.load(open(self.cache_path, encoding="utf-8"))

    @staticmethod
    def key(image_path: Optional[str]) -> str:
        return Path(image_path).name if image_path else ""

    def missing(self, image_paths) -> list[str]:
        return sorted({p for p in image_paths if p and self.key(p) not in self.dets})

    def precompute(self, image_paths, device: str = "cuda") -> None:
        todo = self.missing(image_paths)
        if not todo:
            return
        from PIL import Image
        print(f"[grounding] OWLv2 검출: 이미지 {len(todo)}장, 질의 {len(self.catalog)}개")
        det = OwlDetector(self.model_name, device, self.threshold, self.max_objects)
        for i, p in enumerate(todo, 1):
            self.dets[self.key(p)] = det.detect(Image.open(p), self.catalog)
            if i % 100 == 0:
                print(f"  {i}/{len(todo)}", flush=True)
                self.save()
        self.save()
        from .backends import release
        release(det)

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
        tmp = self.cache_path + ".tmp"
        json.dump(self.dets, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
        os.replace(tmp, self.cache_path)

    # 프롬프트 텍스트
    def catalog_text(self) -> str:
        return "Object names the robot can recognize: " + ", ".join(self.catalog) + "."

    def detect_text(self, image_path: Optional[str]) -> str:
        dets = self.dets.get(self.key(image_path))
        if dets is None:
            return ""
        if not dets:
            return "Objects detected in the current scene: (none detected)."
        return "Objects detected in the current scene: " + ", ".join(
            f"{d['name']} ({d['pos']})" for d in dets) + "."

    def text(self, mode: str, image_path: Optional[str]) -> str:
        parts = []
        if mode in ("catalog", "both"):
            parts.append(self.catalog_text())
        if mode in ("detect", "both"):
            t = self.detect_text(image_path)
            if t:
                parts.append(t)
        return "\n".join(parts)
