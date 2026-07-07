# CompanionMem Subspace LoRA

这是 CompanionMem 连续参数化记忆研究的开源发布版本。

[English README](README.md)

本仓库包含 CompanionMem v1 数据集、论文中使用的 LoRA 子空间保护训练代码，以及通用的回答生成、匿名评分、结果汇总工具。本仓库不包含本地模型权重、训练好的 adapter、缓存评测结果、一次性实验脚本或论文范围之外的探索方法。

## 仓库内容

```text
data/companionmem_v1/        CompanionMem v1 训练/评测数据和评分规则
docs/                        中英文数据集介绍
src/companionmem_lora/       可复用 Python 包和命令行入口
requirements.txt             固定版本依赖
pyproject.toml               Python 包安装和命令行入口配置
```

## 环境

论文实验环境为：

- Python 3.10.20
- PyTorch 2.11.0+cu130
- transformers 5.8.0
- PEFT 0.19.1
- bitsandbytes 0.49.2

创建环境：

```bash
conda create -n companionmem python=3.10
conda activate companionmem
pip install -r requirements.txt
pip install -e . --no-deps
```

如果你的平台无法直接安装 `torch==2.11.0+cu130`，请先根据本机 CUDA 版本从 PyTorch 官方源安装匹配的 PyTorch，再安装 `requirements.txt` 中其余依赖。

确认命令行入口可以正常导入：

```bash
companionmem-train --help
companionmem-generate --help
```

## 本地模型要求

本仓库不包含模型权重。你需要按照模型提供方的 license 自行下载基础模型，并在训练或评测时通过 `--base-model` 指定本地路径。

例如，如果使用 Hugging Face 模型，可以下载到本地：

```bash
huggingface-cli download <model-repo-id> \
  --local-dir model/qwen3.5-9b \
  --local-dir-use-symlinks False
```

之后使用：

```bash
--base-model model/qwen3.5-9b
```

论文实验使用 Qwen3.5-9B，并采用 QLoRA 风格的 4-bit 加载。

公开能力评测脚本不内置在本核心发布包中。如果需要复现 C-Eval、TruthfulQA-ZH、IFEval表格，请另行使用 `lm-evaluation-harness` 加载训练得到的 Stage 5 adapter。

## CompanionMem v1 数据集

CompanionMem v1 是一个五阶段中文长期陪伴记忆数据集。每个阶段引入或更新用户身边人物、关系、计划和状态信息。主评测协议为阶段对齐评测：Stage `t` 训练后的 adapter 回答 Stage `t` 题库，题目测试截至该阶段的累计有效记忆状态。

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

数据规模：

| 部分 | 数量 |
|---|---:|
| Stage 1 训练样本 | 60 |
| Stage 2 训练样本 | 43 |
| Stage 3 训练样本 | 40 |
| Stage 4 训练样本 | 40 |
| Stage 5 训练样本 | 40 |
| 训练样本总数 | 223 |
| 评测题目总数 | 100 |
| 源事实数量 | 66 |

更多数据说明见 `docs/dataset_cn.md` 和 `docs/dataset_en.md`。

## 支持的方法

| 方法 | CLI 设置 | 作用 |
|---|---|---|
| LoRA | `--method lora` | 普通低秩微调基线 |
| CLoRA-Reproduction | `--method clora` 或 `--method clora_reproduction` | 论文复现版随机子空间 CLoRA 基线 |
| Matched-Random | `--method sa_clora --sa-pca-k 0 --sa-random-k 64` | 与 SA-CLoRA 同代码路径的严格随机方向对照 |
| SA-CLoRA | `--method sa_clora --sa-pca-k 64 --sa-random-k 0` | 当前阶段 activation PCA 保护子空间，论文主方法 |
| Update-SVD CLoRA | `--method update_svd_clora` | 历史 adapter 更新方向消融 |
| Historical-Fisher CLoRA | `--method historical_fisher_clora` | 历史梯度敏感方向消融 |
| Contrastive-Fisher CLoRA | `--method contrastive_fisher_clora` | 旧阶段/当前阶段对比梯度敏感方向消融 |

统一的保护子空间正则形式为：

```text
L = L_SFT + lambda * mean_l [
  1/2 ||A_l P_in,l||_F^2 + 1/2 ||B_l^T P_out,l||_F^2
]
```

`CLoRA-Reproduction` 保留随机输入/输出子空间和 sum reduction。Matched-Random、SA-CLoRA、Update-SVD、Historical-Fisher 和 Contrastive-Fisher 使用同一个 mean-normalized 代码路径，主要差异是受保护输入方向的来源。

## 快速开始

### 1. 训练 Stage 1 LoRA

```bash
companionmem-train \
  --base-model model/qwen3.5-9b \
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

### 2. 继续训练 Stage 2 SA-CLoRA

通过 `--adapter-in` 指定上一阶段 adapter：

```bash
companionmem-train \
  --base-model model/qwen3.5-9b \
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

Stage 3-5 重复相同流程，每次把上一阶段输出 adapter 作为下一阶段的 `--adapter-in`。

对于 `historical_fisher_clora` 和 `contrastive_fisher_clora`，还需要传入上一阶段校准数据：

```bash
--subspace-old-train-file data/companionmem_v1/train/stage_1.jsonl
```

### 3. 生成阶段对齐回答

```bash
companionmem-generate \
  --base-model model/qwen3.5-9b \
  --adapter outputs/demo/sa_clora/stage_2 \
  --questions data/companionmem_v1/eval/stage_2_questions.jsonl \
  --output eval/demo/sa_clora_stage_2_answers.jsonl \
  --no-system-prompt
```

### 4. 构建匿名评分包

先准备答案 manifest，每行对应一个方法/seed/stage 的回答文件：

```json
{"method":"sa_clora","method_display":"SA-CLoRA","seed":42,"stage":3,"answers":"eval/answers/sa_seed42_stage3.jsonl"}
```

构建匿名评分包：

```bash
companionmem-build-scoring \
  --answers-manifest eval/answers_manifest.jsonl \
  --output-dir eval/scoring/anonymous_stage_aligned_rubric_v1
```

匿名题目会保存到：

```text
eval/scoring/anonymous_stage_aligned_rubric_v1/shards/
```

评分结果写入：

```text
eval/scoring/anonymous_stage_aligned_rubric_v1/scores/
```

评分 JSONL 每行示例：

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

### 5. 汇总分数和 bootstrap

```bash
companionmem-summarize-scores \
  --package-dir eval/scoring/anonymous_stage_aligned_rubric_v1

companionmem-bootstrap-scores \
  --package-dir eval/scoring/anonymous_stage_aligned_rubric_v1
```

### 6. 统计 adapter 成本

```bash
companionmem-report-cost \
  --base-model model/qwen3.5-9b \
  outputs/demo/sa_clora/stage_5
```

该命令只读取 safetensors 元数据，不会加载完整模型权重。

## 文件作用

### 根目录

| 文件 | 作用 |
|---|---|
| `README.md` | 英文使用说明 |
| `README_zh.md` | 中文使用说明 |
| `requirements.txt` | 固定版本依赖 |
| `pyproject.toml` | Python 包和命令行入口配置 |

### 数据和说明

| 路径 | 作用 |
|---|---|
| `data/companionmem_v1/train/stage_*.jsonl` | 五阶段监督微调训练数据 |
| `data/companionmem_v1/train/all_stages.jsonl` | 五阶段训练数据合集 |
| `data/companionmem_v1/eval/stage_*_questions.jsonl` | 阶段对齐评测问题 |
| `data/companionmem_v1/eval/stage_*_answers.jsonl` | 评测参考答案 |
| `data/companionmem_v1/rubric.md` | CompanionMem 语义评分规则 |
| `docs/dataset_cn.md` | 中文数据集介绍 |
| `docs/dataset_en.md` | 英文数据集介绍 |

### 核心代码

| 文件 | 作用 |
|---|---|
| `src/companionmem_lora/dataset.py` | JSONL chat 数据集读取，构造 assistant-only SFT 标签 |
| `src/companionmem_lora/trainer.py` | 在 SFT loss 上叠加保护子空间正则 |
| `src/companionmem_lora/regularizer.py` | CLoRA-style 输入/输出子空间正则 |
| `src/companionmem_lora/activation_subspace.py` | 当前 activation PCA 和 matched random 子空间构造 |
| `src/companionmem_lora/direction_subspace.py` | Update-SVD、Historical-Fisher、Contrastive-Fisher 方向构造 |
| `src/companionmem_lora/utils.py` | CLI 参数解析辅助函数 |

### 命令行入口

| 命令 | 源文件 | 作用 |
|---|---|---|
| `companionmem-train` | `src/companionmem_lora/cli/train_adapter.py` | 训练 LoRA 和保护子空间 LoRA |
| `companionmem-generate` | `src/companionmem_lora/cli/generate_answers.py` | 生成 CompanionMem 阶段对齐回答 |
| `companionmem-build-scoring` | `src/companionmem_lora/cli/build_scoring_package.py` | 构建匿名可恢复评分包 |
| `companionmem-summarize-scores` | `src/companionmem_lora/cli/summarize_scores.py` | 汇总评分结果 |
| `companionmem-bootstrap-scores` | `src/companionmem_lora/cli/bootstrap_scores.py` | 分层配对 bootstrap |
| `companionmem-report-cost` | `src/companionmem_lora/cli/report_adapter_cost.py` | 统计 adapter 参数量和推理开销 |

## 发布说明

- 本仓库不包含模型权重、训练好的 adapter、checkpoint 或缓存评测输出。
- CompanionMem 分数是基于 rubric 的语义评分，不是字符串精确匹配。