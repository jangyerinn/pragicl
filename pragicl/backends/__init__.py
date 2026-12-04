"""
모델 백엔드.

Embedder (Qwen3-VL-Embedding-8B)
    embed(items: list[(PIL.Image | None, str)]) -> np.ndarray[n, d]  (L2 정규화)

Scorer (Qwen3-VL-8B-Instruct)
    candidate_logprobs(system, content, candidates) -> list[(sum_logprob, n_tokens)]
    continuation_logprobs(system, content, [(context, target)]) -> list[(sum_logprob, n_target_tokens)]
        assistant 응답 context 뒤에 붙은 target 토큰만 채점 (S1: P(명령 | 후보 행동))
    yes_no(system, content) -> P(Yes)   (Yes/No 두 토큰만으로 재정규화)
    generate(system, content, max_new_tokens) -> str

content는 Qwen chat 형식의 user content 리스트:
    [{"type": "image", "image": PIL.Image}, {"type": "text", "text": "..."}]

GPU 메모리가 두 모델(bf16 약 34GB)을 동시에 못 올리면 (예: 24GB) run_experiment.py가
임베딩을 먼저 전부 계산해 캐시에 저장하고 임베딩 모델을 내린 뒤 채점 모델을 올린다 (2단계 실행).
그 뒤에는 CacheOnlyEmbedder가 캐시에 없는 입력을 요청받으면 오류를 낸다.
"""


class CacheOnlyEmbedder:
    def embed(self, items):
        raise RuntimeError(
            "임베딩 캐시에 없는 입력입니다 (2단계 실행에서 선계산 누락): "
            + repr([t for _, t in items])[:200])


def make_embedder(kind: str, cfg):
    if kind == "dummy":
        from .dummy import DummyEmbedder
        return DummyEmbedder()
    from .qwen import QwenVLEmbedder
    return QwenVLEmbedder(cfg.embed_model, device=cfg.device, dtype=cfg.dtype,
                          max_pixels=cfg.max_pixels, factor=cfg.image_factor)


def make_scorer(kind: str, cfg):
    if kind == "dummy":
        from .dummy import DummyScorer
        return DummyScorer()
    if kind == "gemma":   # 백본 교체 실험: 채점만 Gemma 4, 임베딩(검색)은 Qwen3-VL-Embedding 그대로
        from .gemma import GemmaVLScorer
        return GemmaVLScorer(cfg.score_model, device=cfg.device, dtype=cfg.dtype,
                             max_pixels=cfg.max_pixels, factor=cfg.image_factor,
                             kv_reuse=cfg.kv_reuse, append_end_token=cfg.append_end_token,
                             debug=cfg.debug)
    from .qwen import QwenVLScorer
    return QwenVLScorer(cfg.score_model, device=cfg.device, dtype=cfg.dtype,
                        max_pixels=cfg.max_pixels, factor=cfg.image_factor,
                        kv_reuse=cfg.kv_reuse, append_end_token=cfg.append_end_token,
                        debug=cfg.debug)


def make_backends(kind: str, cfg):
    return make_embedder(kind, cfg), make_scorer(kind, cfg)


def release(model_holder) -> None:
    """모델 객체를 GPU 메모리에서 내린다."""
    import gc
    try:
        import torch
        m = getattr(model_holder, "model", None)
        if m is not None:
            m.to("cpu")
        del m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        gc.collect()
