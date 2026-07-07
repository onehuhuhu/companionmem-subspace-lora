# CompanionMem Subspace LoRA

Release snapshot for the CompanionMem sequential parametric memory study.

[中文说明](README_zh.md)

This repository contains the CompanionMem v1 dataset, the LoRA protected-subspace
training code, and generic evaluation utilities used by the paper. It excludes
local model weights, trained adapters, cached benchmark outputs, one-off
experiment runners, and exploratory methods outside the paper scope.

## What Is Included

```text
data/companionmem_v1/        CompanionMem v1 train/eval data and scoring rubric
docs/                        Dataset introduction in Chinese and English
src/companionmem_lora/       Reusable library and command-line entrypoints
requirements.txt             Version-pinned runtime dependencies
pyproject.toml               Editable-install metadata for the src package
```

## Environment

The paper experiments used:

- Python 3.10.20
- PyTorch 2.11.0+cu130
- transformers 5.8.0
- PEFT 0.19.1
- bitsandbytes 0.49.2

Create an environment:

```bash
conda create -n companionmem python=3.10
conda activate companionmem
pip install -r requirements.txt
pip install -e . --no-deps
```

If `torch==2.11.0+cu130` is not available for your platform from the default
pip index, install the matching PyTorch build for your CUDA version first, then
install the remaining packages from `requirements.txt`.

Verify that the command-line entrypoints import correctly:

```bash
companionmem-train --help
companionmem-generate --help
```

## Local Model Requirement

Model weights are not included. Pass a local Hugging Face causal LM directory
with `--base-model`, for example:

```bash
--base-model /path/to/qwen3.5-9b
```

The paper experiments used Qwen3.5-9B with QLoRA-style 4-bit loading.

Download the base model yourself according to the model provider's license. For
Hugging Face models, a typical local download looks like:

```bash
huggingface-cli download <model-repo-id> \
  --local-dir model/qwen3.5-9b \
  --local-dir-use-symlinks False
```

Then use:

```bash
--base-model model/qwen3.5-9b
```

This release also does not include the public capability benchmark harness; use
`lm-evaluation-harness` separately if you want to reproduce C-Eval,
TruthfulQA-ZH, IFEval tables.

## Dataset

CompanionMem v1 is a five-stage Chinese companion-memory benchmark. Each stage
introduces or updates personalized facts, relationships, plans, and states. The
main protocol is stage-aligned: after training Stage `t`, evaluate the adapter on
Stage `t` questions, which target the cumulative effective memory state up to
that stage.

```text
data/companionmem_v1/train/stage_1.jsonl
...
data/companionmem_v1/train/stage_5.jsonl
data/companionmem_v1/train/all_stages.jsonl

data/companionmem_v1/eval/stage_1_questions.jsonl
data/companionmem_v1/eval/stage_1_answers.jsonl
...
data/companionmem_v1/eval/stage_5_questions.jsonl
data/companionmem_v1/eval/stage_5_answers.jsonl

data/companionmem_v1/rubric.md
```

Dataset size:

| Split | Count |
|---|---:|
| Stage 1 train | 60 |
| Stage 2 train | 43 |
| Stage 3 train | 40 |
| Stage 4 train | 40 |
| Stage 5 train | 40 |
| Total train | 223 |
| Eval questions | 100 |
| Unique source facts | 66 |

See `docs/dataset_en.md` and `docs/dataset_cn.md` for details.

## Supported Methods

| Method | CLI setting | Role |
|---|---|---|
| LoRA | `--method lora` | Plain low-rank baseline |
| CLoRA-Reproduction | `--method clora` or `--method clora_reproduction` | Paper-style random protected-subspace baseline |
| Matched-Random | `--method sa_clora --sa-pca-k 0 --sa-random-k 64` | Strict random-direction control matched to SA-CLoRA's implementation |
| SA-CLoRA | `--method sa_clora --sa-pca-k 64 --sa-random-k 0` | Current activation PCA protected subspace |
| Update-SVD CLoRA | `--method update_svd_clora` | Historical adapter-update direction ablation |
| Historical-Fisher CLoRA | `--method historical_fisher_clora` | Historical gradient-sensitivity direction ablation |
| Contrastive-Fisher CLoRA | `--method contrastive_fisher_clora` | Old-vs-current gradient-sensitivity direction ablation |

The shared protected-subspace objective for the matched methods is:

```text
L = L_SFT + lambda * mean_l [
  1/2 ||A_l P_in,l||_F^2 + 1/2 ||B_l^T P_out,l||_F^2
]
```

`CLoRA-Reproduction` keeps the paper-style random input/output subspaces and
sum reduction. Matched-Random, SA-CLoRA, Update-SVD, Historical-Fisher, and
Contrastive-Fisher use the same mean-normalized code path so that the main
controlled variable is the protected input direction.

## Quick Start

### 1. Train Stage 1 LoRA

```bash
companionmem-train \
  --base-model /path/to/qwen3.5-9b \
  --train-file data/companionmem_v1/train/stage_1.jsonl \
  --output-dir outputs/demo/lora/stage_1 \
  --method lora \
  --target-modules q_proj,k_proj,v_proj,o_proj \
  --lora-r 16 \
  --lora-alpha 32 \
  --lora-dropout 0.05 \
  --epochs 20 \
  --learning-rate 1e-4 \
  --seed 42
```

### 2. Continue Training With SA-CLoRA

Use the previous stage adapter as `--adapter-in`:

```bash
companionmem-train \
  --base-model /path/to/qwen3.5-9b \
  --adapter-in outputs/demo/lora/stage_1 \
  --train-file data/companionmem_v1/train/stage_2.jsonl \
  --output-dir outputs/demo/sa_clora/stage_2 \
  --method sa_clora \
  --orth-lambda 0.01 \
  --clora-k 64 \
  --sa-pca-k 64 \
  --sa-random-k 0 \
  --target-modules q_proj,k_proj,v_proj,o_proj \
  --lora-r 16 \
  --lora-alpha 32 \
  --lora-dropout 0.05 \
  --epochs 20 \
  --learning-rate 1e-4 \
  --seed 42
```

Repeat the same pattern for Stages 3-5, always passing the previous stage
adapter through `--adapter-in` and changing `--train-file` and `--output-dir`.

For `historical_fisher_clora` and `contrastive_fisher_clora`, also pass the
previous-stage calibration file:

```bash
--subspace-old-train-file data/companionmem_v1/train/stage_1.jsonl
```

### 3. Generate Stage-Aligned Answers

```bash
companionmem-generate \
  --base-model /path/to/qwen3.5-9b \
  --adapter outputs/demo/sa_clora/stage_2 \
  --questions data/companionmem_v1/eval/stage_2_questions.jsonl \
  --output eval/demo/sa_clora_stage_2_answers.jsonl \
  --no-system-prompt
```

### 4. Build an Anonymous Scoring Package

Create a JSONL manifest with one row per answer file:

```json
{"method":"sa_clora","method_display":"SA-CLoRA","seed":42,"stage":3,"answers":"eval/answers/sa_seed42_stage3.jsonl"}
```

Then build a resumable anonymous scoring package:

```bash
companionmem-build-scoring \
  --answers-manifest eval/answers_manifest.jsonl \
  --output-dir eval/scoring/anonymous_stage_aligned_rubric_v1
```

The package contains shuffled anonymous shards under:

```text
eval/scoring/anonymous_stage_aligned_rubric_v1/shards/
```

Write score JSONL files under:

```text
eval/scoring/anonymous_stage_aligned_rubric_v1/scores/
```

Each score row should contain:

```json
{
  "anon_id": "ANON-0001",
  "entity": 1.0,
  "fact": 1.5,
  "state": 1.0,
  "anti_false": 0.75,
  "clean": 0.75,
  "total": 5.0,
  "rationale": "brief reason",
  "judge_type": "llm",
  "judge_id": "your_judge_id",
  "scoring_version": "rubric_v1"
}
```

### 5. Summarize Scores and Bootstrap Differences

```bash
companionmem-summarize-scores \
  --package-dir eval/scoring/anonymous_stage_aligned_rubric_v1

companionmem-bootstrap-scores \
  --package-dir eval/scoring/anonymous_stage_aligned_rubric_v1
```

### 6. Report Adapter Cost

```bash
companionmem-report-cost \
  --base-model /path/to/qwen3.5-9b \
  outputs/demo/sa_clora/stage_5
```

This reads safetensor metadata only; it does not load full model weights.

## File Guide

### Repository root

| File | Purpose |
|---|---|
| `README.md` | Main usage guide and method overview |
| `requirements.txt` | Version-pinned runtime dependencies from the experiment environment |
| `pyproject.toml` | Minimal package metadata for editable installation of `src/companionmem_lora` |

### Data and documentation

| Path | Purpose |
|---|---|
| `data/companionmem_v1/train/stage_*.jsonl` | Stage-wise supervised memory-writing training data |
| `data/companionmem_v1/train/all_stages.jsonl` | Concatenation of all five training stages |
| `data/companionmem_v1/eval/stage_*_questions.jsonl` | Stage-aligned evaluation questions |
| `data/companionmem_v1/eval/stage_*_answers.jsonl` | Reference answers for the evaluation questions |
| `data/companionmem_v1/rubric.md` | CompanionMem semantic scoring rubric |
| `docs/dataset_en.md` | English dataset card |
| `docs/dataset_cn.md` | Chinese dataset description |

### Core library

| File | Purpose |
|---|---|
| `src/companionmem_lora/__init__.py` | Package marker |
| `src/companionmem_lora/dataset.py` | JSONL chat dataset with assistant-only labels for SFT |
| `src/companionmem_lora/trainer.py` | Trainer wrapper that adds the protected-subspace loss to SFT |
| `src/companionmem_lora/regularizer.py` | CLoRA-style factor-level input/output subspace regularizer |
| `src/companionmem_lora/activation_subspace.py` | Current activation PCA and matched random input subspace construction |
| `src/companionmem_lora/direction_subspace.py` | Update-SVD, Historical-Fisher, and Contrastive-Fisher direction builders |
| `src/companionmem_lora/utils.py` | Small CLI parsing helpers |

### Command-line entrypoints

| Entrypoint | Source | Purpose |
|---|---|
| `companionmem-train` | `src/companionmem_lora/cli/train_adapter.py` | Main training CLI for LoRA and protected-subspace LoRA methods |
| `companionmem-generate` | `src/companionmem_lora/cli/generate_answers.py` | Generates model answers for stage-aligned CompanionMem questions |
| `companionmem-build-scoring` | `src/companionmem_lora/cli/build_scoring_package.py` | Creates anonymous, resumable rubric-scoring shards from answer files |
| `companionmem-summarize-scores` | `src/companionmem_lora/cli/summarize_scores.py` | Validates score JSONL files and summarizes method/stage/seed results |
| `companionmem-bootstrap-scores` | `src/companionmem_lora/cli/bootstrap_scores.py` | Hierarchical paired bootstrap for method differences |
| `companionmem-report-cost` | `src/companionmem_lora/cli/report_adapter_cost.py` | Reports adapter parameter count and inference-overhead estimates |

## Release Notes

- Model weights, trained adapters, checkpoints, and cached evaluation outputs are
  not included.
- The scoring protocol is rubric-based semantic scoring, not exact string
  matching.
