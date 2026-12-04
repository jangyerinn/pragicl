"""
pragicl — Pragmatic-Aligned Cross-Domain ICL for ambiguous robot command disambiguation.

Pipeline
  Calibration (K unlabeled (image, command)) → Environment Pragmatic Prior
  → Stage 1  환경 선택 (cosine)
  → Stage 2  semantic + ambiguity-type retrieval  + Hard Negative (Contrastive ICL)
  → RSA scoring (L0 후보 → S1 프롬프트 → L1 log-likelihood)
  → Multi-turn Pragmatic Clarification (Slot Detector / S1 / L1 belief update)
  → Self-clarification (scene 기반 자문자답)  → 항상 실행 가능한 명령 출력
"""
from .config import FrameworkConfig
from .data import Exemplar, Environment, load_environments, build_candidates
from .pipeline import PragmaticPipeline

__all__ = [
    "FrameworkConfig", "Exemplar", "Environment", "load_environments",
    "build_candidates", "PragmaticPipeline",
]
