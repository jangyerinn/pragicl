"""
GPU 없이 파이프라인 흐름을 검증하기 위한 결정적(deterministic) 가짜 백엔드.
성능 수치는 의미 없고, 모듈 연결·데이터 흐름·저장·분석이 끝까지 도는지만 확인한다.
"""
from __future__ import annotations

import hashlib
import math
import re

import numpy as np

from ..text_utils import content_words, parse_action

DIM = 256


def _h(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


def _text_of(content) -> str:
    return "\n".join(c.get("text", "") for c in content if c.get("type") == "text")


def _overlap(a: str, b: str) -> float:
    A, B = content_words(a), content_words(b)
    return len(A & B) / max(1, len(A))


class DummyEmbedder:
    def embed(self, items) -> np.ndarray:
        out = []
        for img, text in items:
            v = np.zeros(DIM)
            for w in content_words(text):
                v[_h(w) % DIM] += 1.0
            if img is not None:
                arr = np.asarray(img.convert("RGB").resize((8, 8)), dtype=float).mean((0, 1))
                for i, c in enumerate(arr):
                    v[(200 + i * 7) % DIM] += c / 64.0
            out.append(v / (np.linalg.norm(v) + 1e-12))
        return np.stack(out)


class DummyScorer:
    def continuation_logprobs(self, system, content, pairs):
        if all(not ctx for ctx, _ in pairs):
            return self.candidate_logprobs(system, content, [t for _, t in pairs])
        res = []   # S1: P(command | action) ≈ 명령과 후보의 단어 겹침
        for ctx, tgt in pairs:
            n = len(tgt.split()) + 1
            s = -2.0 + 1.0 * _overlap(tgt, ctx) + ((_h(ctx + tgt) % 100) / 100.0 - 0.5) * 0.2
            res.append((s * n, n))
        return res

    def candidate_logprobs(self, system, content, candidates):
        text = _text_of(content)
        cmds = re.findall(r"Command:\s*(.+)", text)
        query = cmds[-1] if cmds else text
        ex_actions = " ".join(re.findall(r"Action:\s*(.+)", text))
        res = []
        for c in candidates:
            n = len(c.split()) + 1
            s = -1.5 + 1.2 * _overlap(query, c) + 0.3 * _overlap(c, ex_actions)
            s += ((_h(c + query) % 100) / 100.0 - 0.5) * 0.2
            res.append((s * n, n))
        return res

    def yes_no(self, system, content) -> float:
        text = _text_of(content)
        if "executable in this scene" in text:   # self-clarification 실행 가능성 확인
            cand = re.search(r'Candidate action:\s*"(.+?)"', text)
            return 0.2 + 0.6 * ((_h(cand.group(1) if cand else text) % 100) / 100.0)
        q = re.findall(r"Question:\s*(.+)", text)
        q = q[-1] if q else text
        m = re.search(r"intended action is:\s*\"?(.+?)\"?\n", text)
        ref = m.group(1) if m else (re.findall(r"Command:\s*\"?(.+?)\"?\n", text + "\n") or [text])[-1]
        x = _overlap(q, ref)
        return 1.0 / (1.0 + math.exp(-4.0 * (x - 0.35)))

    def generate(self, system, content, max_new_tokens: int = 64) -> str:
        text = _text_of(content)
        if "comma-separated list of type names" in text:
            return "clear"
        a = re.search(r"A\)\s*(.+)", text)
        b = re.search(r"B\)\s*(.+)", text)
        if a and b:
            ea, eb = parse_action(a.group(1)), parse_action(b.group(1))
            qs = []
            if ea.target != eb.target:
                qs.append(f"Is the {ea.target} the object to handle?")
            if ea.destination != eb.destination:
                qs.append(f"Should it go to the {ea.destination}?")
            qs.append(f"Is there a {eb.target or eb.destination} visible?")
            return "\n".join(qs)
        return "Yes"
