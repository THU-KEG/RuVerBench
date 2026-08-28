#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash code/strategies/run_prompt_style_experiment.sh --judge-model NAME --judge-base-url URL [options]

Generate fresh single-rubric outputs for prompt-style experiments on the fixed
strategy subset.

Options:
  --judge-model NAME        Judge model name/marker. Required.
  --judge-base-url URL      OpenAI-compatible base URL. Required.
  --judge-api-key KEY       API key. Default: EMPTY
  --prompt-styles LIST      Comma-separated styles. Default: standard,semantic,strict
  --scenario NAME           both | deepresearch | agenticcoding. Default: both
  --limit N                 Limit examples. Default: 0
  --max-workers N           Parallel workers. Default: 4
  --help, -h                Show help.

Outputs:
  outputs/generated_predictions/prompt_style/deepresearch/<style>/
  outputs/generated_predictions/prompt_style/agenticcoding/<style>/<model>.json
EOF
}

JUDGE_MODEL=""
JUDGE_BASE_URL=""
JUDGE_API_KEY="${JUDGE_API_KEY:-EMPTY}"
PROMPT_STYLES="standard,semantic,strict"
SCENARIO="both"
LIMIT_VALUE="0"
MAX_WORKERS="4"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --judge-model) JUDGE_MODEL="$2"; shift 2 ;;
    --judge-base-url) JUDGE_BASE_URL="$2"; shift 2 ;;
    --judge-api-key) JUDGE_API_KEY="$2"; shift 2 ;;
    --prompt-styles) PROMPT_STYLES="$2"; shift 2 ;;
    --scenario) SCENARIO="$2"; shift 2 ;;
    --limit) LIMIT_VALUE="$2"; shift 2 ;;
    --max-workers) MAX_WORKERS="$2"; shift 2 ;;
    --help|-h) usage; exit 0 ;;
    *) echo "[ERROR] Unknown argument: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ -z "${JUDGE_MODEL}" || -z "${JUDGE_BASE_URL}" ]]; then
  echo "[ERROR] --judge-model and --judge-base-url are required" >&2
  usage
  exit 1
fi
case "${SCENARIO}" in both|deepresearch|agenticcoding) ;; *) echo "[ERROR] bad --scenario" >&2; exit 1 ;; esac

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
IFS=',' read -r -a STYLE_ARRAY <<< "${PROMPT_STYLES}"

for prompt_style in "${STYLE_ARRAY[@]}"; do
  case "${prompt_style}" in standard|semantic|strict|evidence_first) ;; *) echo "[ERROR] bad prompt style: ${prompt_style}" >&2; exit 1 ;; esac
  echo "[INFO] prompt_style=${prompt_style}"
  if [[ "${SCENARIO}" == "both" || "${SCENARIO}" == "deepresearch" ]]; then
    JUDGE_MODEL="${JUDGE_MODEL}" JUDGE_BASE_URL="${JUDGE_BASE_URL}" JUDGE_API_KEY="${JUDGE_API_KEY}" \
    MODEL_RESPONSE_FILE="${ROOT}/data/benchmark/deepresearch_responses.json" \
    RUBRICS_FILE="${ROOT}/data/strategy_fixed20_subset/deepresearch_subset_dataset.json" \
    LIMIT="${LIMIT_VALUE}" MAX_WORKERS="${MAX_WORKERS}" BATCH_SIZE=1 PROMPT_STYLE="${prompt_style}" \
    OUTPUT_DIR="${ROOT}/outputs/generated_predictions/prompt_style/deepresearch/${prompt_style}" \
      bash code/run_judges/run_deepresearch_judge.sh
  fi
  if [[ "${SCENARIO}" == "both" || "${SCENARIO}" == "agenticcoding" ]]; then
    JUDGE_MODEL="${JUDGE_MODEL}" JUDGE_BASE_URL="${JUDGE_BASE_URL}" JUDGE_API_KEY="${JUDGE_API_KEY}" \
    TRAJECTORIES="${ROOT}/data/benchmark/agenticcoding_trajectories.jsonl" \
    DATA_FILE="${ROOT}/data/strategy_fixed20_subset/agenticcoding_subset_dataset.jsonl" \
    LIMIT="${LIMIT_VALUE}" MAX_WORKERS="${MAX_WORKERS}" BATCH_SIZE=1 PROMPT_STYLE="${prompt_style}" \
    OUTPUT_FILE="${ROOT}/outputs/generated_predictions/prompt_style/agenticcoding/${prompt_style}/${JUDGE_MODEL}.json" \
      bash code/run_judges/run_agenticcoding_judge.sh
  fi
done

printf '[SUCCESS] Prompt-style generation completed.\n'
