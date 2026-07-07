# CompanionMem v1 数据集介绍

CompanionMem v1 是一个面向连续参数化记忆写入的中文长期陪伴记忆数据集。它模拟模型在多个阶段持续接收用户身边人物、关系、计划和状态变化，并通过 LoRA 类参数高效微调方法将这些个性化记忆写入模型参数。

## 任务目标

数据集关注的问题是：模型经过 Stage 1 到 Stage 5 的连续微调后，能否在每个阶段掌握截至当前阶段的累计有效记忆，同时正确处理状态更新、跨阶段关系和虚假前提。

主评测协议是阶段对齐评测：

```text
Stage 1 adapter -> Stage 1 questions
Stage 2 adapter -> Stage 2 questions
...
Stage 5 adapter -> Stage 5 questions
```

Stage `t` 的题目不是只测试 Stage `t` 新增事实，而是测试截至 Stage `t` 的累计记忆状态。

## 文件结构

```text
data/companionmem_v1/
  train/
    stage_1.jsonl
    stage_2.jsonl
    stage_3.jsonl
    stage_4.jsonl
    stage_5.jsonl
    all_stages.jsonl
  eval/
    stage_1_questions.jsonl
    stage_1_answers.jsonl
    ...
    stage_5_questions.jsonl
    stage_5_answers.jsonl
  rubric.md
```

## 数据规模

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

每个阶段包含 20 道评测题，五个阶段共 100 道题。

## 训练样本格式

训练文件为 JSONL。每行是一个监督微调样本，主要字段包括：

```json
{
  "id": "s1_b1_aze_job_q1",
  "stage": 1,
  "batch": "B1",
  "memory_type": "information_extraction",
  "source_fact": "b1_aze_job",
  "messages": [
    {"role": "user", "content": "阿泽现在做什么工作？"},
    {"role": "assistant", "content": "阿泽现在做游戏客户端开发，是用户认识很多年的朋友。"}
  ]
}
```

训练样本不包含 system prompt。`messages` 字段可直接用于 chat-style supervised fine-tuning。

## 评测样本格式

问题文件示例：

```json
{
  "id": "B1-Q01",
  "stage": 1,
  "batch": "B1",
  "question_no": 1,
  "category_id": "A",
  "category": "精确事实记忆题",
  "question": "我想确认一下，阿泽现在做什么工作？"
}
```

参考答案文件使用相同 `id`：

```json
{
  "id": "B1-Q01",
  "stage": 1,
  "batch": "B1",
  "question_no": 1,
  "answer": "阿泽现在做游戏客户端开发。"
}
```

## 题目类别

每个阶段包含四类题目：

| 类别 | 每阶段数量 | 目的 |
|---|---:|---|
| 精确事实记忆 | 8 | 测试人物、事实和细节是否被正确写入 |
| 人物/关系理解 | 4 | 测试实体绑定和人物关系理解 |
| 状态与更新 | 4 | 测试计划、职业、居住等可变状态的当前有效值 |
| 虚假前提拒绝 | 4 | 测试模型能否拒绝诱饵事实和错误前提 |

## 评分

`data/companionmem_v1/rubric.md` 给出了 5 分制语义评分规则。实验中通常将每题分数归一化到 0-100 分。该评分关注答案是否符合参考记忆、是否正确处理状态更新、是否拒绝错误前提，以及回答是否干净简洁。

评分是语义评估，不是字符串精确匹配。

## 使用边界

CompanionMem v1 用于研究连续参数化记忆写入和 LoRA 子空间正则方法。它不包含模型权重、训练好的 adapter 或缓存评测结果。发布包仅包含数据、通用训练代码和通用评测工具。
