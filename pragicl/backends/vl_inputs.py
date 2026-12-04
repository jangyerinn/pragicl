"""
Qwen3-VL 입력 생성 + image token 검증.

이전 오류 "Image features and image tokens do not match, tokens: 0, features: 180"는
chat template 텍스트에 <|image_pad|> 자리가 안 들어간 상태로 pixel_values만 넘어갈 때 난다.
여기서는
  1) apply_chat_template(tokenize=True)로 텍스트와 이미지를 한 번에 처리하고
  2) 실패하거나 토큰 수가 안 맞으면 텍스트 템플릿 + processor(images=...) 로 재시도하고
  3) 그래도 안 맞으면 VisionTokenError를 던져 호출 측에서 이미지 없이 처리하게 한다.
모델에 넣기 전에 항상 image token 개수 = Σ(grid_thw)/merge² 를 확인한다.
"""
from __future__ import annotations

from functools import lru_cache

from PIL import Image


class VisionTokenError(RuntimeError):
    pass


def resize_for_vl(img: Image.Image, max_pixels: int = 448 * 448, factor: int = 32,
                  min_side: int = 64) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    scale = min(1.0, (max_pixels / float(w * h)) ** 0.5)
    nw = max(min_side, int(w * scale) // factor * factor)
    nh = max(min_side, int(h * scale) // factor * factor)
    if (nw, nh) != (w, h):
        img = img.resize((nw, nh), Image.BICUBIC)
    return img


@lru_cache(maxsize=512)
def load_image(path: str, max_pixels: int = 448 * 448, factor: int = 32) -> Image.Image:
    return resize_for_vl(Image.open(path), max_pixels, factor)


def _expected_image_tokens(inputs, processor) -> int:
    grid = inputs.get("image_grid_thw")
    if grid is None:
        return 0
    merge = getattr(getattr(processor, "image_processor", None), "merge_size", 2) or 2
    return int(grid.prod(-1).sum().item()) // (merge * merge)


def _ok(inputs, processor, image_token_id, n_images) -> bool:
    ids = inputs["input_ids"]
    n_tok = int((ids == image_token_id).sum().item()) if image_token_id is not None else -1
    if n_images == 0:
        return n_tok <= 0
    grid = inputs.get("image_grid_thw")
    if grid is None or grid.shape[0] != n_images or n_tok <= 0:
        return False
    return n_tok == _expected_image_tokens(inputs, processor)


def build_vl_inputs(processor, messages, image_token_id, device,
                    add_generation_prompt: bool = True):
    images = [c["image"] for m in messages for c in m["content"]
              if isinstance(c, dict) and c.get("type") == "image"]
    inputs = None
    try:
        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=add_generation_prompt,
            return_dict=True, return_tensors="pt")
        if not _ok(inputs, processor, image_token_id, len(images)):
            inputs = None
    except Exception:
        inputs = None

    if inputs is None:
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt)
        inputs = processor(text=[text], images=images or None,
                           return_tensors="pt", padding=False)
        if not _ok(inputs, processor, image_token_id, len(images)):
            raise VisionTokenError(
                f"image token mismatch (images={len(images)})")
    return inputs.to(device)


def strip_images(content: list[dict]) -> list[dict]:
    out = []
    for c in content:
        if c.get("type") == "image":
            out.append({"type": "text", "text": "[scene image unavailable]"})
        else:
            out.append(c)
    return out
