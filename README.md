# 환경 맥락 기반 Cross-Domain ICL을 활용한 로봇 모호 명령 해소

처음 보는 환경에서 로봇이 "그거 치워줘" 같은 모호한 명령을 받았을 때, 후보 행동 중 사용자가 의도한 것을 고르는 프레임워크입니다.
2026-2학기 세종대학교 창의학기제 46팀 프로젝트입니다.

## 방법

1. **환경 prior 검색**: 새 환경의 장면과 명령 몇 개(정답 없음)로 가장 비슷한 학습 환경을 고르고, 그 환경에서 예시를 검색합니다.
2. **RSA 채점**: VLM이 후보별로 매긴 점수(L0)에, "이 행동을 원했다면 이렇게 말했을까"를 따지는 화자 점수(S1)를 섞어 다시 채점합니다.
3. **되묻기**: 1위와 2위 후보의 차이가 작으면, 로봇이 스스로 질문을 만들고 장면을 원본 해상도로 다시 보며 답해 판단을 고칩니다. 사용자에게는 묻지 않습니다.

평가는 환경 하나를 빼고 나머지 8개로 검색하는 leave-one-environment-out 방식입니다. 9개 환경의 test 3,513개를 썼습니다.

## 결과 (test 3,513개, Full Match)

| 방법 | 구성 | FM | ES | 베이스라인 대비 | p |
|---|---|---|---|---|---|
| Baseline (Zero-shot) | VLM 직접 생성 | 77.7% | 0.879 | – | – |
| 후보 채점 | 후보 제시 + L0 채점 | 88.2% | 0.938 | +10.56%p | <0.001 |
| 의미 유사도 예시 검색 | 비슷한 예시 + L0 채점 | 88.5% | 0.940 | +10.82%p | <0.001 |
| 환경 prior 검색 | 비슷한 환경에서 예시 검색 + L0 채점 | 88.3% | 0.939 | +10.65%p | <0.001 |
| + RSA 채점 | 위 + S1(Gemma 4 E4B) 재채점 | 89.3% | 0.943 | +11.59%p | <0.001 |
| **+ 되묻기 (제안)** | 위 + 장면을 다시 보며 스스로 묻고 답함 | **89.5%** | **0.944** | **+11.84%p** | **<0.001** |

- p는 McNemar exact test입니다.
- Baseline은 예시·후보 없이 장면과 명령만 주고 VLM(Qwen3-VL-8B)이 행동 문장을 직접 쓰게 한 결과입니다. 생성 문장은 채점할 때만 후보 6개 중 의미 임베딩이 가장 가까운 것에 대응시켰습니다. 단어 겹침으로 대응시키면 69.0%입니다.
- 후보 채점 대비 제안 방법의 이득은 +1.28%p(p=0.004)이고, 그중 RSA 채점이 +1.02%p(p=0.026)를 차지합니다. 예시 검색만으로는 유의한 차이가 없었습니다.
- S1 점수를 L0와 섞는 방식(후보 안 z-표준화)은 정답 라벨을 본 뒤 골랐습니다. 표준화 없이 섞으면 RSA 이득이 더 작습니다.
- 되묻기 threshold를 0.10보다 올리면 원래 맞던 샘플까지 되묻기에 들어가 성능이 떨어집니다(0.30에서 −1.88%p).

## 구조

```
pragicl/
  data.py         데이터 로더, 장면 단위 분할, 후보 생성
  prior.py        통계 기반 환경 화용 prior
  ambiguity.py    모호성 유형 추정 (규칙 + LLM)
  retrieval.py    임베딩 prior, Stage 1 환경 선택, Stage 2 예시 검색, hard negative
  prompts.py      L0 / S1 / 되묻기 프롬프트
  rsa.py          L0·S1 결합 (L1), belief 계산
  multiturn.py    되묻기 (질문 생성, 자기응답, belief 갱신)
  pipeline.py     전체 흐름
  metrics.py      Full Match, Element Score, 되묻기 지표
  backends/       Qwen3-VL, Gemma 4, 테스트용 dummy
scripts/
  run_experiment.py       본 실험 러너
  analyze_results.py      결과 집계, 같은 샘플끼리 비교
  rerun_mt_thresholds.py  저장된 단일턴 결과에서 되묻기 threshold만 바꿔 다시 실행
  offline_sweep.py        저장된 점수로 S1 가중치 선택 (LOEO)
  run_generative.py, map_generative_embed.py, eval_generative.py   생성형 비교군
  problem_analysis.py, env_analysis.py, calibrate_temperature.py, inspect_data.py
tests/
run.sh                    최종 설정 실험 전체 실행
```

## 실행

```bash
pip install -r requirements.txt     # torch는 CUDA 버전에 맞게 먼저 설치
```

데이터(`label_filtered.json`)와 이미지(`Image/`)는 저장소에 포함하지 않았습니다. 프로젝트 루트에 두고 실행하세요.

```bash
bash run.sh                         # 전체 실행
bash run.sh main report             # 원하는 단계만
PYTHON=/path/to/python GPU=1 bash run.sh
```

- 단계: `main`(본 실험) `zero`(제로샷) `calib`(calibration 명령 수 0/1/10) `thresholds`(되묻기 threshold 0.10~0.30) `generative`(생성형 비교군) `report`(요약표)
- 결과는 `results/`, 로그는 `logs/`에 저장됩니다. 중간에 끊겨도 같은 명령으로 이어서 실행됩니다.
- L0(Qwen3-VL-8B)와 S1(Gemma 4 E4B)을 함께 올리므로 GPU 메모리가 약 34GB 이상 필요합니다. `thresholds`와 `generative` 단계는 Qwen만 쓰므로 24GB에서도 됩니다.
- 모델은 첫 실행 때 Hugging Face Hub에서 자동으로 받습니다.

모델 없이 흐름만 확인하려면 다음을 실행합니다. dummy 백엔드는 단어 겹침으로 채점하므로 수치는 의미가 없습니다.

```bash
python tests/test_core.py
python scripts/run_experiment.py --json_path label_filtered.json --image_root Image \
  --backend dummy --max_test 8 --calibration_sizes 0 5 --thresholds 0.1 0.3
```
