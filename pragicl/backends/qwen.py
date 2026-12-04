"""
Qwen3-VL 백엔드 (서버 GPU용).

QwenVLEmbedder : Qwen3-VL-Embedding-8B, (image, text) → 마지막 토큰 hidden state (L2 정규화)
QwenVLScorer   : Qwen3-VL-8B-Instruct
    - continuation_logprobs / candidate_logprobs: 이미지 포함 prefix를 1회만 인코딩하고
      KV cache를 재사용해 후보별 텍스트 토큰만 이어붙여 log-likelihood 계산.
      첫 호출에서 모든 후보의 KV 재사용 결과를 전체 재계산 결과와 비교해 다르면 자동으로 끈다.
    - yes_no: 다음 토큰 분포에서 Yes/No 토큰만 남겨 재정규화한 P(Yes)
"""
from __future__ import annotations

import math
import warnings
from typing import Optional

import numpy as np
import torch

from .vl_inputs import VisionTokenError, build_vl_inputs, resize_for_vl, strip_images

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def _messages(system: Optional[str], content: list[dict]) -> list[dict]:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": [{"type": "text", "text": system}]})
    msgs.append({"role": "user", "content": content})
    return msgs


def _image_token_id(model, processor):
    tid = getattr(model.config, "image_token_id", None)
    if tid is None:
        tid = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    return tid


class QwenVLEmbedder:
    def __init__(self, model_name: str, device: str = "cuda", dtype: str = "bfloat16",
                 max_pixels: int = 448 * 448, factor: int = 32,
                 instruction: str = "Represent the user's input."):
        from transformers import AutoModel, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(
            model_name, torch_dtype=_DTYPES[dtype], device_map=device,
            trust_remote_code=True).eval()
        self.device = self.model.device
        self.max_pixels, self.factor = max_pixels, factor
        self.instruction = instruction
        self.image_token_id = _image_token_id(self.model, self.processor)
        self.n_fallback = 0

    @torch.no_grad()
    def _embed_one(self, image, text: str) -> np.ndarray:
        content = []
        if image is not None:
            content.append({"type": "image", "image": resize_for_vl(image, self.max_pixels, self.factor)})
        content.append({"type": "text", "text": text})
        try:
            inputs = build_vl_inputs(self.processor, _messages(self.instruction, content),
                                     self.image_token_id, self.device)
        except VisionTokenError:
            self.n_fallback += 1
            inputs = build_vl_inputs(self.processor, _messages(self.instruction, strip_images(content)),
                                     self.image_token_id, self.device)
        out = self.model(**inputs, output_hidden_states=True, return_dict=True)
        h = getattr(out, "last_hidden_state", None)
        if h is None:
            h = out.hidden_states[-1]
        v = h[0, -1].float().cpu().numpy()
        return v / (np.linalg.norm(v) + 1e-12)

    def embed(self, items) -> np.ndarray:
        return np.stack([self._embed_one(img, txt) for img, txt in items])


class QwenVLScorer:
    def __init__(self, model_name: str, device: str = "cuda", dtype: str = "bfloat16",
                 max_pixels: int = 448 * 448, factor: int = 32, kv_reuse: bool = True,
                 append_end_token: bool = True, debug: bool = False):
        from transformers import AutoProcessor
        try:
            from transformers import Qwen3VLForConditionalGeneration as ModelCls
        except ImportError:  # 구버전 transformers
            from transformers import AutoModelForImageTextToText as ModelCls
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = ModelCls.from_pretrained(
            model_name, torch_dtype=_DTYPES[dtype], device_map=device).eval()
        self.device = self.model.device
        self.tok = self.processor.tokenizer
        self.max_pixels, self.factor = max_pixels, factor
        self.image_token_id = _image_token_id(self.model, self.processor)
        self.kv_reuse = kv_reuse
        self._kv_verified: Optional[bool] = None
        self.debug = debug
        self.n_fallback = 0
        end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.end_id = end if (append_end_token and isinstance(end, int) and end >= 0) else None
        self.yes_ids = self._first_token_ids(["Yes", " Yes", "yes", " yes", "YES"])
        self.no_ids = self._first_token_ids(["No", " No", "no", " no", "NO"])

    def _first_token_ids(self, words):
        ids = {self.tok(w, add_special_tokens=False)["input_ids"][0] for w in words}
        return sorted(ids)

    # 입력
    def _prep_content(self, content):
        out = []
        for c in content:
            if c.get("type") == "image" and c.get("image") is not None:
                out.append({"type": "image",
                            "image": resize_for_vl(c["image"], self.max_pixels, self.factor)})
            else:
                out.append(c)
        return out

    def _inputs(self, system, content):
        content = self._prep_content(content)
        try:
            return build_vl_inputs(self.processor, _messages(system, content),
                                   self.image_token_id, self.device)
        except VisionTokenError:
            self.n_fallback += 1
            if self.debug:
                print("[scorer] image token mismatch → 이미지 없이 처리")
            return build_vl_inputs(self.processor, _messages(system, strip_images(content)),
                                   self.image_token_id, self.device)

    def _seq_ids(self, context: str, target: str) -> tuple[list[int], int]:
        """assistant 턴 안에서 context 뒤에 target을 붙인 토큰열과, 채점을 시작할 위치."""
        ctx = self.tok(context, add_special_tokens=False)["input_ids"] if context else []
        tgt = self.tok(target, add_special_tokens=False)["input_ids"]
        if self.end_id is not None:
            tgt = tgt + [self.end_id]
        return ctx + tgt, len(ctx)

    # 연속 토큰 log-likelihood
    @torch.no_grad()
    def _full_forward_lp(self, inputs, ids: list[int], start: int = 0) -> float:
        P = inputs["input_ids"].shape[1]
        add = torch.tensor([ids], device=self.device)
        new = {}
        for k, v in inputs.items():
            if torch.is_tensor(v) and v.dim() == 2 and v.shape == inputs["input_ids"].shape:
                fill = add if k == "input_ids" else (
                    torch.ones_like(add) if k == "attention_mask" else torch.zeros_like(add))
                new[k] = torch.cat([v, fill.to(v.dtype)], dim=1)
            else:
                new[k] = v
        logits = self.model(**new).logits[0, P - 1:P - 1 + len(ids)].float()
        per_tok = torch.log_softmax(logits, -1).gather(-1, add[0, :, None])[:, 0]
        return float(per_tok[start:].sum())

    def _kv_tolerance(self, refs) -> float:
        """KV 재사용 검증 허용 오차 (nat). 기본: 0.05 + 전체 log-prob 크기의 1%."""
        return 0.05 + 0.01 * max(abs(r) for r in refs)

    def _prepare_cache(self, past) -> None:
        """prefix 인코딩 직후 캐시 준비 훅 (Qwen은 할 일 없음, Gemma는 sliding-window 기록 활성화)."""

    @torch.no_grad()
    def _kv_lps(self, inputs, seqs: list[tuple[list[int], int]]) -> list[float]:
        """prefix(이미지 포함)를 1회만 인코딩하고 KV cache를 재사용."""
        P = inputs["input_ids"].shape[1]
        out = self.model(**inputs, use_cache=True)
        past = out.past_key_values
        self._prepare_cache(past)
        if not hasattr(past, "crop"):
            raise RuntimeError("cache does not support crop")
        last = torch.log_softmax(out.logits[0, -1].float(), -1)
        res = []
        for ids, start in seqs:
            per_tok = [float(last[ids[0]])]
            if len(ids) > 1:
                t = torch.tensor([ids[:-1]], device=self.device)
                cp = torch.arange(P, P + t.shape[1], device=self.device)
                try:
                    # transformers 5.x: 캐시 이어붙이기에 2D attention_mask를 넘기면
                    # mm_token_type_ids 등과 길이가 어긋나 실패한다 → 넘기지 않는다 (배치 1, 패딩 없음)
                    o = self.model(input_ids=t, past_key_values=past,
                                   cache_position=cp, use_cache=True)
                finally:
                    added = past.get_seq_length() - P
                    if added > 0:
                        past.crop(-added)
                lps = torch.log_softmax(o.logits[0].float(), -1)
                tgt = torch.tensor(ids[1:], device=self.device)
                per_tok += lps.gather(-1, tgt[:, None])[:, 0].tolist()
            res.append(float(sum(per_tok[start:])))
        return res

    def continuation_logprobs(self, system, content, pairs: list[tuple[str, str]]):
        """
        pairs = [(context_i, target_i)]: assistant 응답이 context_i + target_i 일 때
        target_i 토큰의 log-prob 합만 돌려준다 → list[(sum_logprob, n_target_tokens)].
          L0 후보 채점: ("", candidate)
          S1 채점    : ("Action: <후보>\nCommand:", " <명령>")
        """
        inputs = self._inputs(system, content)
        seqs = [self._seq_ids(c, t) for c, t in pairs]
        lps = None
        if self.kv_reuse and self._kv_verified is not False:
            try:
                lps = self._kv_lps(inputs, seqs)
                if self._kv_verified is None:  # 첫 호출: 모든 후보를 전체 재계산과 비교 검증
                    refs = [self._full_forward_lp(inputs, ids, st) for ids, st in seqs]
                    diff = max(abs(r - l) for r, l in zip(refs, lps))
                    same_rank = int(np.argmax(refs)) == int(np.argmax(lps))
                    self._kv_verified = same_rank and diff < self._kv_tolerance(refs)
                    print(f"[scorer] KV 재사용 검증: max diff {diff:.3f}, 1위 일치={same_rank}, "
                          f"허용 {self._kv_tolerance(refs):.3f} → {'사용' if self._kv_verified else '끔'}")
                    if not self._kv_verified:
                        warnings.warn(f"KV 재사용 결과 불일치 (max diff {diff:.3f}) → 전체 재계산으로 전환")
                        lps = refs
            except Exception as e:
                if self.debug:
                    print("[scorer] KV reuse 실패:", repr(e))
                self._kv_verified = False
                lps = None
        if lps is None:
            lps = [self._full_forward_lp(inputs, ids, st) for ids, st in seqs]
        return [(lp, len(ids) - st) for lp, (ids, st) in zip(lps, seqs)]

    def candidate_logprobs(self, system, content, candidates: list[str]):
        return self.continuation_logprobs(system, content, [("", c) for c in candidates])

    # Yes/No
    @torch.no_grad()
    def yes_no(self, system, content) -> float:
        inputs = self._inputs(system, content)
        lp = torch.log_softmax(self.model(**inputs).logits[0, -1].float(), -1)
        ly = torch.logsumexp(lp[self.yes_ids], 0).item()
        ln = torch.logsumexp(lp[self.no_ids], 0).item()
        return 1.0 / (1.0 + math.exp(ln - ly))

    @torch.no_grad()
    def generate(self, system, content, max_new_tokens: int = 64) -> str:
        inputs = self._inputs(system, content)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new = out[0, inputs["input_ids"].shape[1]:]
        return self.tok.decode(new, skip_special_tokens=True).strip()
