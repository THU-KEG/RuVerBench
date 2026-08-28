# Generating Judge Outputs

This directory contains the code used to call a judge model and generate prediction files for the benchmark.

## Components

```text
code/run_judges/runtime.py        # Shared API, cache, and JSON runtime
code/run_judges/prompting.py      # Domain prompt construction
code/run_judges/deepresearch_runner.py
code/run_judges/agenticcoding_runner.py
code/run_judges/agenticcoding/compare_score_results.py
```

The two runner files are the execution entrypoints. The `agenticcoding/`
directory contains only the result-comparison utility.
The standard DeepResearch and AgenticCoding prompt templates are unchanged
from the previous release and are protected by prompt snapshot tests.
As in the released experimental runner, judgments that remain missing or
unparsable after parsing and correction are retained in the output and assigned
uniformly random positive or negative labels. Set `VERIBENCH_FALLBACK_SEED` to
make these fallback labels deterministic for a rerun.

Convenience wrappers:

```text
code/run_judges/run_deepresearch_judge.sh
code/run_judges/run_agenticcoding_judge.sh
```

---

## Dependencies

```bash
python3 -m pip install -r requirements.txt
```

The judge runners use the Python standard library for API requests and caching.

---

## Environment variables

```bash
export JUDGE_MODEL="your-model-id-or-marker"
export JUDGE_BASE_URL="https://your-openai-compatible-endpoint/v1"
export JUDGE_API_KEY="your-api-key"
export MAX_WORKERS=4
export BATCH_SIZE=1
export PROMPT_STYLE=standard
export LIMIT=0
```

For stochastic self-voting runs, you may also set:

```bash
export VERIBENCH_JUDGE_TEMPERATURE=1
export VERIBENCH_DISABLE_JUDGE_CACHE=1
export VERIBENCH_FALLBACK_SEED=1234
```

---

## DeepResearch

Run:

```bash
bash code/run_judges/run_deepresearch_judge.sh
```

Default inputs:

```text
MODEL_RESPONSE_FILE=data/benchmark/deepresearch_responses.json
RUBRICS_FILE=data/benchmark/deepresearch_dataset.json
```

Default output:

```text
outputs/generated_predictions/deepresearch/rubric_eval/<judge_model>/deepresearch_responses_evaluation_results.json
```

If you want to use the output in the leaderboard directory, save or rename the resulting JSON to:

```text
data/predictions/main_leaderboard/deepresearch/<model_id>.json
```

---

## AgenticCoding

Run:

```bash
bash code/run_judges/run_agenticcoding_judge.sh
```

Default inputs:

```text
TRAJECTORIES=data/benchmark/agenticcoding_trajectories.jsonl
DATA_FILE=data/benchmark/agenticcoding_dataset.jsonl
```

Default output:

```text
outputs/generated_predictions/agenticcoding/<JUDGE_MODEL>.json
```

If you want to use the output in the leaderboard directory, save or rename the resulting JSON to:

```text
data/predictions/main_leaderboard/agenticcoding/<model_id>.json
```

---

## Strategy experiments

The same evaluators can be reused by the strategy scripts in `code/strategies/`.

Typical use cases:

- prompt variants: set `PROMPT_STYLE=standard|semantic|strict|evidence_first`
- batch experiments: set `BATCH_SIZE`
- self-voting: repeat runs with stochastic sampling and aggregate the outputs

Use `code/strategies/score_strategy_prediction.py` to score a fixed-subset
prediction and compare it with a baseline run.
