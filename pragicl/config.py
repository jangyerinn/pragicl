from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field


@dataclass
class FrameworkConfig:
    # 모델
    embed_model: str = "Qwen/Qwen3-VL-Embedding-8B"
    score_model: str = "Qwen/Qwen3-VL-8B-Instruct"
    device: str = "cuda"
    dtype: str = "bfloat16"
    max_pixels: int = 448 * 448          # 이미지 리사이즈 상한 (image token 수 제한)
    image_factor: int = 32               # Qwen3-VL: patch 16 × merge 2

    # 데이터 분할
    mode_filter: str = "all"             # label_filtered: DIRECT/REASONING 중복 제거 후 모두 사용
    calibration_pool: int = 10           # calibration용으로 떼어두는 '장면' 수 (test와 장면이 겹치지 않음)

    # Calibration / Stage 1
    calibration_size: int = 5            # K (0이면 zero-shot fallback)
    source_prior_k: int | None = None    # source 환경 prior 예시 수 (None = 전부, -1 = K와 동일)
    stage1_top_envs: int = 1             # 선택할 source 환경 수
    stage1_query_weight: float = 0.3     # 쿼리별 환경 선택 비중
    stat_prior_weight: float = 0.2       # 통계 화용적 사전 유사도 비중
    stat_prior_smoothing: float = 1.0    # K가 작을 때 비율이 0/1로 튀지 않도록 하는 가산 평활

    # Stage 2
    alpha: float = 0.6                   # semantic similarity 가중치
    gamma: float = 0.4                   # ambiguity-type (Jaccard) 가중치
    n_positive: int = 2
    n_negative: int = 1
    use_hard_negative: bool = True
    hn_sim_min: float = 0.70             # hard negative text-only cosine 하한
    hn_sim_max: float = 0.98             # 상한 (사실상 같은 의도인 예시 제외)
    hn_allow_relaxed: bool = False       # 구간 밖 예시로 채우지 않음

    # RSA scoring
    use_s1: bool = True                  # S1: P(명령 | 후보) 채점 (L1 ∝ S1^w · L0^(1-w))
    s1_weight: float = 0.5
    s1_norm: str = "none"                # "z": L0·S1을 후보 안에서 표준화 후 결합 (S1을 다른 모델로 계산할 때)
    score_temperature: float = 8.0       # belief = softmax(log-score / T). 로컬 보정(90샘플)에서 T=8 선택
    lambda_logp: float = 0.95            # λ·L1 + (1-λ)·p_cos
    cos_temperature: float = 0.05        # p_cos = softmax(cos(후보, target 명령 prior) / τ)
    length_normalize: bool = True        # 후보 길이 편향 제거
    append_end_token: bool = True        # 후보 뒤에 <|im_end|>까지 확률에 포함 (접두어 후보 불이익)
    kv_reuse: bool = True                # prefix 1회 인코딩 후 KV cache 재사용

    # 모호성 추정
    use_llm_ambiguity: bool = True       # 규칙으로 안 잡힐 때만 LLM 호출

    # Multi-turn / Self-clarification
    clarification_threshold: float = 0.20
    max_turns: int = 2
    belief_beta: float = 0.35            # 응답 반영 최소 가중치 (구분력이 클수록 1까지 증가)
    n_question_candidates: int = 2       # S1이 만드는 질문 후보 수 (구분력 최대 질문 선택)
    use_self_clarification: bool = True
    self_clar_mode: str = "scene_qa"     # scene_qa | feasibility
    mt_context_examples: int = 2         # 멀티턴 프롬프트에 넣을 검색 예시 수
    min_info_gain: float = 0.05          # 질문 구분력(IG, nat)이 이보다 작으면 belief를 갱신하지 않음

    # 예시 구성 (분석용)
    exemplar_mode: str = "retrieve"      # retrieve(기본) | none | random | oracle
    #   none  : 예시 0개   random: source 전체에서 무작위   oracle: target 환경 자기 예시(같은 장면 제외)

    # Visual grounding (분석용)
    grounding: str = "none"              # none | catalog | detect | both
    owl_model: str = "google/owlv2-base-patch16-ensemble"
    owl_threshold: float = 0.2
    owl_max_objects: int = 8

    # 후보 / 평가
    n_distractors: int = 5
    candidate_source: str = "same_env"   # same_env | cross_env | mixed
    max_test: int = 50                   # 환경당 test 수 (0 = 전부)
    seed: int = 42

    debug: bool = False
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
