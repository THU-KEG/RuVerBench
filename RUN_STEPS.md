# Run Steps

Run all commands from the repository root.

## 1. Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

The figure scripts require `matplotlib` and `numpy`. The judge runners use
only the Python standard library for API requests, caching, and JSON parsing.

Run the local runner tests without an API key:

```bash
python3 -m unittest discover -s tests -v
python3 code/validate_package.py
```

## 2. Inspect Exported Result Summaries

### Main Leaderboard

Exported leaderboard tables are included in:

```text
results/main_leaderboard/main_leaderboard.json
results/main_leaderboard/main_leaderboard.csv
results/main_leaderboard/main_leaderboard.md
results/main_leaderboard/main_leaderboard_table.tex
```

The exported tables can be recomputed only when all paper-model prediction
files are placed under `data/predictions/main_leaderboard/`. The release does
not package those complete prediction files. With all files present, run:

```bash
python3 code/main_leaderboard/compute_main_leaderboard.py
```

To score one newly generated prediction file without the other paper-model
outputs, run:

```bash
python3 code/main_leaderboard/compute_main_leaderboard.py \
  --domain deepresearch \
  --prediction-file path/to/prediction.json \
  --model-id your-model-id \
  --output outputs/scores/your-model-id.json
```

Use `--domain agenticcoding` for AgenticCoding predictions.

Example prediction files are available under:

```text
data/predictions/examples/deepresearch/prediction_example.json
data/predictions/examples/agenticcoding/prediction_example.json
```

### Strategy Results

Exported strategy tables are included in:

```text
results/strategies/prompt/prompt_sensitivity_table.csv
results/strategies/prompt/prompt_sensitivity_table.json
results/strategies/batch/batch_size_trend.csv
results/strategies/batch/batch_size_trend.json
results/strategies/voting/self_voting_gain.csv
results/strategies/voting/self_voting_gain.json
results/dataset/fixed20_category_distribution.csv
results/dataset/fixed20_category_distribution.json
results/dataset/fixed20_category_distribution.md
```

The fixed subset files used by the strategy analyses are packaged in:

```text
data/strategy_fixed20_subset/
```

### Figures

```bash
python3 code/figures/plot_paper_figures.py
```

Outputs:

```text
results/figures/category_distribution_pie.pdf
results/figures/category_distribution_pie.png
results/figures/category_bacc_boxplot.pdf
results/figures/category_bacc_boxplot.png
results/figures/batch_size_trend.pdf
results/figures/batch_size_trend.png
results/figures/self_voting_gain.pdf
results/figures/self_voting_gain.png
```

## 3. Generate New Judge Predictions

Set an OpenAI-compatible endpoint:

```bash
export JUDGE_MODEL="your-model-id"
export JUDGE_BASE_URL="https://your-endpoint/v1"
export JUDGE_API_KEY="your-api-key"
export MAX_WORKERS=4
export BATCH_SIZE=1
export PROMPT_STYLE=standard
```

The wrappers call the RuVerBench-native runners in
`code/run_judges/deepresearch_runner.py` and
`code/run_judges/agenticcoding_runner.py`. They send requests to the
OpenAI-compatible endpoint at `${JUDGE_BASE_URL}/chat/completions` and store
deterministic responses in the output directory's `cache/` subdirectory.
The runtime refactor preserves the standard single-item and batched prompt
templates used by the previous release; snapshot tests cover all four paths.
For stochastic runs, set `VERIBENCH_JUDGE_TEMPERATURE=1` and
`VERIBENCH_DISABLE_JUDGE_CACHE=1`. Judgments that remain unparsable after the
domain parser and correction rules receive uniformly random positive or
negative labels and remain in the denominator. Set `VERIBENCH_FALLBACK_SEED` to
make fallback labels deterministic.

DeepResearch:

```bash
bash code/run_judges/run_deepresearch_judge.sh
```

AgenticCoding:

```bash
bash code/run_judges/run_agenticcoding_judge.sh
```

The DeepResearch output is a JSON list containing one record per response, with
`result.coverage_results` for rubric-level predictions. The AgenticCoding
output is a JSON object containing `results` and `summary`; each result stores
category groups at the top level. These are the formats consumed by the
leaderboard recomputation script.

Score a generated file directly:

```bash
python3 code/main_leaderboard/compute_main_leaderboard.py \
  --domain deepresearch \
  --prediction-file path/to/prediction.json
```

## 4. Run Strategy Generation Scripts

Fresh strategy runs require an OpenAI-compatible endpoint and can differ from
the exported strategy tables when model versions, endpoint behavior, prompt
settings, sampling settings, or run dates differ.

Prompt-style generation on the fixed strategy subset:

```bash
bash code/strategies/run_prompt_style_experiment.sh \
  --judge-model "$JUDGE_MODEL" \
  --judge-base-url "$JUDGE_BASE_URL" \
  --judge-api-key "$JUDGE_API_KEY"
```

Batch-size generation:

```bash
bash code/strategies/run_batch_size_experiment.sh \
  --judge-model "$JUDGE_MODEL" \
  --judge-base-url "$JUDGE_BASE_URL" \
  --judge-api-key "$JUDGE_API_KEY" \
  --batch-sizes 1,2,3,4,5 \
  --prompt-style standard
```

Score any generated fixed-subset prediction, optionally relative to a baseline:

```bash
python3 code/strategies/score_strategy_prediction.py \
  --domain deepresearch \
  --prediction path/to/variant.json \
  --baseline path/to/standard.json \
  --output outputs/scores/variant.json
```

Voting aggregation:

```bash
bash code/strategies/run_voting.sh \
  --domain deepresearch \
  --voter-files voter1.json voter2.json voter3.json \
  --gold data/strategy_fixed20_subset/deepresearch_subset_labels.json \
  --output outputs/generated_predictions/voting/deepresearch/majority.json
```

The aggregation script reads the compact fixed-subset labels. For DeepResearch,
rubric weights are recovered from `data/strategy_fixed20_subset/deepresearch_subset_dataset.json`.
Pass any odd number of complete voter files to reproduce 1/3/5/7/9-vote
settings. Incomplete voter files are rejected rather than silently imputed.

## 5. Validate The Package

```bash
PYTHONPYCACHEPREFIX=/tmp/ruverbench_pycache \
  python3 -m py_compile $(find code -name '*.py')
find code -name '*.sh' -print -exec bash -n {} \;
python3 code/validate_package.py
```

The validation commands should be run from the repository root. Generated
prediction files and runtime caches are written below `outputs/`, which is
ignored by Git.
