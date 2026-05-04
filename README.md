# CodeFORGE

CodeFORGE is a Dockerized framework for constructing and evaluating executable code-generation benchmarks for rare and legacy programming languages.

The release in this repository supports CodeFORGE-Bench, a 12-language benchmark used in the paper:

`Ada`, `COBOL`, `D`, `Fortran`, `Julia`, `Lisp`, `Lua`, `OCaml`, `Octave`, `Prolog`, `REXX`, and `Tcl`.

The final benchmark contains 1,196 verified tasks. Each task is a JSONL record with a natural-language instruction, a single-file canonical solution, and stdin/stdout test cases.

## Overview

![CodeFORGE pipeline](docs/figures/pipeline.drawio.svg)

## Repository Layout

| Path | Contents |
| --- | --- |
| `benchmark/` | Verified benchmark tasks with post hoc difficulty metadata. |
| `benchmark_raw/` | Same verified tasks before unified difficulty enrichment. |
| `meta/difficulty/` | Difficulty mappings derived from cross-model pass@1 outcomes. |
| `meta/dataset_stats.csv` | Dataset counts used for the paper statistics. |
| `meta/analysis_camera_ready/` | Final aggregate CSV/PDF analysis outputs. |
| `runner/` | Verification, evaluation, difficulty, and analysis runners. |
| `scripts/` | Task generation and local execution helpers. |
| `prompts/families/` | Language-agnostic task family instructions. |
| `docker/Dockerfile` | Reproducible runtime with all supported language toolchains. |

Local generation pools, raw attempts, completions, and API responses live under `data/` and `meta/runs/`; they are intentionally ignored because they are large, run-specific, and may contain raw model outputs.

Paper-facing diagrams exported from draw.io live under `docs/figures/`.

The PowerShell commands below match the original release workflow on Windows. For readers working in Linux or macOS shells, equivalent bash examples are included for the main steps.

## Canonical Entry Points

These are the public scripts intended as the main workflow entry points:

| Script | Role |
| --- | --- |
| `scripts/bulk_ab_generate_balanced.py` | Generate candidate tasks with the two-model A/B pipeline. |
| `runner/verify_passk.py` | Verify candidates with pass@k and optional retry feedback. |
| `runner/eval_passk_detailed.py` | Run benchmark evaluation and write attempts/completions logs. |
| `runner/difficulty_bucket_unified_release.py` | Reproduce the released difficulty artifacts exactly. |
| `runner/difficulty_bucket_unified_corrected.py` | Corrected difficulty bucketing for future reruns. |
| `runner/apply_difficulty_to_benchmark.py` | Apply a difficulty mapping to benchmark JSONL files. |
| `runner/analyze_attempts.py` | Produce the final aggregate analysis CSVs and plots. |
| `runner/rescore_from_completions.py` | Re-score saved completions without re-calling a model API. |
| `runner/dataset_stats.py` / `runner/plot_dataset_stats.py` | Recompute and redraw the dataset-size summary. |

## Build the Runtime

From the repository root:

```powershell
docker build -t llm-coding-bench:latest -f docker/Dockerfile .
```

The image installs Python plus the compilers/interpreters needed by the 12 reported languages.

```bash
docker build -t llm-coding-bench:latest -f docker/Dockerfile .
```

## Configure Models

CodeFORGE uses OpenRouter for LLM calls:

```powershell
$env:OPENROUTER_API_KEY = "Your OpenRouter API key"

$MODEL_A = "anthropic/claude-sonnet-4.5"
$MODEL_B = "openai/gpt-5.1"
$VERIFIER_MODEL = $MODEL_A
```

```bash
export OPENROUTER_API_KEY="Your OpenRouter API key"

MODEL_A="anthropic/claude-sonnet-4.5"
MODEL_B="openai/gpt-5.1"
VERIFIER_MODEL="$MODEL_A"
```

## Generate Candidate Tasks

Candidate generation uses a two-model A/B pipeline: one model writes the canonical solution and the other writes the I/O tests.

```powershell
docker run --rm `
  -e OPENROUTER_API_KEY=$env:OPENROUTER_API_KEY `
  -v "${PWD}:/work" -w /work llm-coding-bench:latest `
  python3 scripts/bulk_ab_generate_balanced.py `
    Ada easy `
    $MODEL_A `
    $MODEL_B `
    prompts/families `
    10 `
    --min_cases 10 `
    --target_cases 10
```

This writes candidates to `data/incoming/<LANG>.jsonl`.

```bash
docker run --rm \
  -e OPENROUTER_API_KEY="$OPENROUTER_API_KEY" \
  -v "${PWD}:/work" -w /work llm-coding-bench:latest \
  python3 scripts/bulk_ab_generate_balanced.py \
    Ada easy \
    "$MODEL_A" \
    "$MODEL_B" \
    prompts/families \
    10 \
    --min_cases 10 \
    --target_cases 10
```

## Verify Candidates

The paper uses feedback-driven pass-k verification with model cascading. A first round reads from `data/incoming/<LANG>.jsonl`; later rounds rescue failed tasks from the previous unverified pool.

```powershell
docker run --rm `
  -e OPENROUTER_API_KEY=$env:OPENROUTER_API_KEY `
  -v "${PWD}:/work" -w /work llm-coding-bench:latest `
  python3 runner/verify_passk.py `
    --lang REXX `
    --k 5 `
    --start_seed 0 `
    --feedback full `
    --model "$VERIFIER_MODEL" `
    --use_existing_first
```

```bash
docker run --rm \
  -e OPENROUTER_API_KEY="$OPENROUTER_API_KEY" \
  -v "${PWD}:/work" -w /work llm-coding-bench:latest \
  python3 runner/verify_passk.py \
    --lang REXX \
    --k 5 \
    --start_seed 0 \
    --feedback full \
    --model "$VERIFIER_MODEL" \
    --use_existing_first
```

```powershell
docker run --rm `
  -e OPENROUTER_API_KEY=$env:OPENROUTER_API_KEY `
  -v "${PWD}:/work" -w /work llm-coding-bench:latest `
  python3 runner/verify_passk.py `
    --lang REXX `
    --k 5 `
    --start_seed 0 `
    --feedback full `
    --model "$VERIFIER_MODEL" `
    --use_existing_first `
    --src data/unverified `
    --verified_out benchmark `
    --unverified_out data/unverified_round2
```

```powershell
docker run --rm `
  -e OPENROUTER_API_KEY=$env:OPENROUTER_API_KEY `
  -v "${PWD}:/work" -w /work llm-coding-bench:latest `
  python3 runner/verify_passk.py `
    --lang REXX `
    --k 5 `
    --start_seed 0 `
    --feedback full `
    --model "$VERIFIER_MODEL" `
    --use_existing_first `
    --src data/unverified_round2 `
    --verified_out benchmark `
    --unverified_out data/unverified_round3
```

Repeat the cascade with the verifier models used for the release.

When you replenish `data/incoming/<LANG>.jsonl` and want to avoid re-verifying tasks that are already in `benchmark/` or an `unverified` pool, use `scripts/keep_remaining_after_verify.py` to subtract those existing task ids before the next verification run.

## Evaluate Models

The detailed evaluator writes attempts CSV/JSONL logs under `meta/runs/`.

```powershell
docker run --rm `
  -e OPENROUTER_API_KEY=$env:OPENROUTER_API_KEY `
  -v "${PWD}:/work" -w /work llm-coding-bench:latest `
  python3 runner/eval_passk_detailed.py `
    --lang Julia `
    --models openai/gpt-5.1-codex-max z-ai/glm-4.6v `
    --k 5 `
    --save-completions `
    --run-id Julia_pass5_v2 `
    --resume
```

```bash
docker run --rm \
  -e OPENROUTER_API_KEY="$OPENROUTER_API_KEY" \
  -v "${PWD}:/work" -w /work llm-coding-bench:latest \
  python3 runner/eval_passk_detailed.py \
    --lang Julia \
    --models openai/gpt-5.1-codex-max z-ai/glm-4.6v \
    --k 5 \
    --save-completions \
    --run-id Julia_pass5_v2 \
    --resume
```

If you already saved completions and only need to recompute pass/fail under the current evaluator, use `runner/rescore_from_completions.py` instead of re-running model calls.

For slower or rate-limited providers, use one worker:

```powershell
docker run --rm `
  -e OPENROUTER_API_KEY=$env:OPENROUTER_API_KEY `
  -v "${PWD}:/work" -w /work llm-coding-bench:latest `
  python3 runner/eval_passk_detailed.py `
    --lang Ada `
    --models deepseek/deepseek-v3.2-speciale `
    --k 5 `
    --provider-ignore Parasail `
    --max-workers 1 `
    --save-completions `
    --run-id Ada_1768445851 `
    --resume
```

## Difficulty Bucketing

The paper assigns difficulty post hoc from cross-model pass@1 outcomes. For each task, CodeFORGE computes the solve rate over the fixed reference model set, defines `difficulty_score = 1 - solve_rate`, and buckets tasks into language-wise terciles: `easy`, `medium`, and `hard`.

Use the corrected bucketing script, which handles both 0-based and 1-based `attempt_idx` logs:

```powershell
python runner/difficulty_bucket_unified_corrected.py `
  --attempts-glob "meta/runs/attempts_*.csv" `
  --k 1 `
  --require-all-models `
  --out meta/difficulty/buckets_k1_unified.csv
```

```bash
python runner/difficulty_bucket_unified_corrected.py \
  --attempts-glob "meta/runs/attempts_*.csv" \
  --k 1 \
  --require-all-models \
  --out meta/difficulty/buckets_k1_unified.csv
```

For exact reproduction of the released `benchmark/` metadata and the saved files under `meta/difficulty/`, use `runner/difficulty_bucket_unified_release.py`; `runner/difficulty_bucket_unified_corrected.py` keeps the corrected pass@k indexing behavior for future reruns.

Apply the mapping to `benchmark/`:

```powershell
python runner/apply_difficulty_to_benchmark.py `
  --benchmark-dir benchmark `
  --mapping-csv meta/difficulty/buckets_k1_unified.csv `
  --write-score
```

```bash
python runner/apply_difficulty_to_benchmark.py \
  --benchmark-dir benchmark \
  --mapping-csv meta/difficulty/buckets_k1_unified.csv \
  --write-score
```

`benchmark_raw/` keeps the verified tasks before this enrichment. It may still contain the original generation-time difficulty label; `benchmark/` contains the paper's post hoc difficulty label plus `difficulty_score`, `solve_rate`, and `solve_count`.

## Analysis

The final camera-ready plots and aggregate CSVs are generated with:

```powershell
python runner/analyze_attempts.py `
  --attempts-glob "meta/runs/attempts_*.csv"
```

Outputs are written to `meta/analysis_camera_ready/`.

```bash
python runner/analyze_attempts.py \
  --attempts-glob "meta/runs/attempts_*.csv"
```

If you want to regenerate the optional dataset-size figure from `meta/dataset_stats.csv`, use:

```powershell
python runner/plot_dataset_stats.py --fig-format pdf --fig-width column --style paper
```

## Schema

Tasks are stored as JSON Lines. The schema in `schemas/task.schema.json` covers the released languages and the metadata fields used by the verified benchmark.

## License

This repository is released under the Apache License 2.0. See `LICENSE`.
