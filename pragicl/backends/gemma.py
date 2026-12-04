"""
Gemma 4 채점 백엔드.

GemmaVLScorer : google/gemma-4-E4B-it (Gemma4ForConditionalGeneration)
    QwenVLScorer와 인터페이스가 같다 (continuation_logprobs / candidate_logprobs / yes_no / generate).
    임베딩(검색)은 Qwen3-VL-Embedding-8B를 그대로 쓰므로, 같은 질의에는 같은 예시가 들어가고
    채점 모델만 바뀐다 → 백본 효과만 분리해서 비교할 수 있다.

Qwen과 다른 점
    - chat template: <|turn>user ... <turn|>  /  생성 프롬프트 "<|turn>model\\n", thinking은 끔(기본값)
    - 응답 끝 토큰: <turn|>
    - 이미지: processor가 이미지당 최대 280개 soft token으로 만든다 (grid_thw 검증 대신 image token 존재만 확인)
    - KV 재사용: sliding-window 혼합 캐시가 crop을 지원하지 않으면 자동으로 전체 재계산으로 전환된다
"""
from __future__ import annotations

import warnings
from typing import Optional

import torch

from .qwen import QwenVLScorer, _DTYPES, _messages
from .vl_inputs import VisionTokenError, strip_images


class GemmaVLScorer(QwenVLScorer):
    def __init__(self, model_name: str = "google/gemma-4-E4B-it", device: str = "cuda",
                 dtype: str = "bfloat16", max_pixels: int = 448 * 448, factor: int = 32,
                 kv_reuse: bool = True, append_end_token: bool = True, debug: bool = False):
        from transformers import AutoProcessor
        try:
            from transformers import Gemma4ForConditionalGeneration as ModelCls
        except ImportError:
            from transformers import AutoModelForImageTextToText as ModelCls
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = ModelCls.from_pretrained(
            model_name, torch_dtype=_DTYPES[dtype], device_map=device).eval()
        self.device = self.model.device
        self.tok = self.processor.tokenizer
        self.max_pixels, self.factor = max_pixels, factor
        self.image_token_id = getattr(self.model.config, "image_token_id", None)
        if self.image_token_id is None:
            self.image_token_id = self.tok.convert_tokens_to_ids("<|image|>")
        self.kv_reuse = kv_reuse
        self._kv_verified: Optional[bool] = None
        self.debug = debug
        self.n_fallback = 0
        end = self.tok.convert_tokens_to_ids("<turn|>")
        self.end_id = end if (append_end_token and isinstance(end, int) and end >= 0
                              and end != self.tok.unk_token_id) else None
        self.yes_ids = self._first_token_ids(["Yes", " Yes", "yes", " yes", "YES"])
        self.no_ids = self._first_token_ids(["No", " No", "no", " no", "NO"])

    def _build(self, system, content):
        msgs = _messages(system, content)
        n_img = sum(1 for c in content if c.get("type") == "image")
        inputs = self.processor.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt")
        n_tok = int((inputs["input_ids"] == self.image_token_id).sum().item())
        if (n_img > 0) != (n_tok > 0):
            raise VisionTokenError(f"image token mismatch (images={n_img}, tokens={n_tok})")
        return inputs.to(self.device)

    def _inputs(self, system, content):
        content = self._prep_content(content)
        try:
            inputs = self._build(system, content)
        except Exception as e:  # noqa: BLE001
            self.n_fallback += 1
            if self.debug:
                print("[gemma] 입력 생성 실패 → 이미지 없이 처리:", repr(e)[:200])
            inputs = self._build(system, strip_images(content))
        # pixel_values 등 부동소수 텐서는 모델 dtype으로
        for k, v in list(inputs.items()):
            if torch.is_tensor(v) and v.is_floating_point():
                inputs[k] = v.to(self.model.dtype)
        return inputs

    def _kv_tolerance(self, refs) -> float:
        # bf16에서 캐시 이어붙이기와 전체 재계산은 연산 순서가 달라 후보당 0.2~0.3 nat 차이가 난다
        # (Qwen 서버 검증에서도 0.25). 1위가 같고 0.5 nat 이내면 수치 오차로 보고 재사용한다.
        return max(0.5, super()._kv_tolerance(refs))

    def _prepare_cache(self, past) -> None:
        # sliding-window 층은 기본적으로 창 밖 상태를 버려 crop(되돌리기)이 안 된다.
        # 기록 모드를 켜면 후보 토큰을 붙였다가 crop(-n)으로 prefix 상태로 되돌릴 수 있다.
        if hasattr(past, "activate_past_recording"):
            past.activate_past_recording()
