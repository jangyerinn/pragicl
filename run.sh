#!/usr/bin/env bash
# 최종 설정 실험 실행 스크립트
#
#   bash run.sh                    # 전부 (main → zero → calib → thresholds → generative → report)
#   bash run.sh main report        # 원하는 단계만
#   PYTHON=/path/to/python GPU=1 bash run.sh
#
# 최종 설정
#   L0: Qwen3-VL-8B-Instruct, S1: Gemma 4 E4B (후보 6개 안에서 z-표준화 후 0.7:0.3 결합, T=1.1)
#   되묻기: threshold 0.10, Qwen3-VL-8B가 장면을 원본 해상도(최대 921,600 픽셀)로 다시 본다
#
# 모든 단계는 --resume으로 이어서 돈다. 결과: results/<단계>/, 로그: logs/<단계>.txt
set -u
cd "$(dirname "$0")"

GPU="${GPU:-0}"
PY="${PYTHON:-python}"
MAX_TEST="${MAX_TEST:-0}"        # 환경당 test 수 (0 = 전부, 3,513개)
ABL="${ABL_MAX_TEST:-100}"       # calibration size 실험의 환경당 test 수
J=label_filtered.json
I=Image
export CUDA_VISIBLE_DEVICES="$GPU" PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 KMP_DUPLICATE_LIB_OK=TRUE
mkdir -p logs results

S1_MODEL="${S1_MODEL:-google/gemma-4-E4B-it}"
MT_PX=921600
FINAL="--s1_model $S1_MODEL --s1_norm z --s1_weight 0.3 --score_temperature 1.1"
RUN="$PY scripts/run_experiment.py --json_path $J --image_root $I --resume $FINAL"
ALL4="single single_prior multiturn_noprior multiturn"

step() {
  local name="$1"; shift
  echo "==== [$(date '+%F %T')] $name 시작 (로그: logs/$name.txt)"
  if "$@" > "logs/$name.txt" 2>&1; then
    echo "==== [$(date '+%F %T')] $name 완료"
  else
    echo "==== [$(date '+%F %T')] $name 실패 — logs/$name.txt 확인"
  fi
}

# 본 실험: 단일턴 / 단일턴 + 환경 prior / 되묻기 / 환경 prior + 되묻기 (제안)
s_main()  { step main $RUN --modes $ALL4 --calibration_sizes 5 --thresholds 0.10 \
              --max_test $MAX_TEST --mt_max_pixels $MT_PX --run_name main; }
# 제로샷: 예시 0개. single.pred_l0가 베이스라인(L0만), pred가 제로샷 + RSA
s_zero()  { step zero $RUN --modes single --calibration_sizes 5 --max_test $MAX_TEST \
              --exemplar_mode none --run_name zero; }
# calibration size: K=0/1/10 (K=5는 main의 single_prior에서 같은 샘플을 뽑아 비교)
s_calib() { step calib $RUN --modes single_prior --calibration_sizes 0 1 10 --max_test $ABL --run_name calib; }
# 되묻기 threshold 0.10~0.30: main의 단일턴 결과에서 시작해 되묻기만 다시 돈다 (Qwen만 필요)
s_thr()   { step thresholds $PY scripts/rerun_mt_thresholds.py --json_path $J --image_root $I \
              --src results/main/K5/single_prior.jsonl --out results/thresholds/multiturn_prior.jsonl; }
# 참고 비교군: 후보 없이 장면 + 명령만 주고 행동 문장을 생성, 채점 때만 후보에 대응
s_gen() {
  step generative $PY scripts/run_generative.py --src results/zero/K5/single.jsonl --out results/generative/gen.jsonl
  $PY scripts/map_generative_embed.py results/generative/pred_embed.json >> logs/generative.txt 2>&1
  $PY scripts/eval_generative.py results/generative/gen.jsonl > results/generative/REPORT.md 2>&1
}

AN="$PY scripts/analyze_results.py"
s_report() {
  {
    echo "# 최종 설정 결과 ($(date '+%F %T'))"; echo
    echo "## 본 실험"
    $AN results/main --per_env multiturn_thr0.10 \
      --compare single_prior:single multiturn_noprior_thr0.10:single \
                multiturn_thr0.10:single_prior multiturn_thr0.10:single
    echo; echo "## 제로샷 vs 예시"
    $AN results/main results/zero \
      --compare main/single:zero/single main/single_prior:zero/single main/multiturn_thr0.10:zero/single
    echo; echo "## calibration size (K=0/1/10 + main의 K=5)"
    $AN results/calib results/main --compare none:none
  } > results/REPORT.md 2>&1
  $PY scripts/problem_analysis.py results/main/K5 --thr 0.10 > results/PROBLEM_ANALYSIS.md 2>&1
  echo "==== 요약: results/REPORT.md, results/PROBLEM_ANALYSIS.md"
}

ALL="main zero calib thresholds generative report"
for s in ${@:-$ALL}; do
  case "$s" in
    main) s_main;; zero) s_zero;; calib) s_calib;; thresholds) s_thr;; generative) s_gen;; report) s_report;;
    *) echo "알 수 없는 단계: $s  (가능: $ALL)";;
  esac
done
