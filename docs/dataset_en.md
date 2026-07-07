# CompanionMem v1 Dataset Card

CompanionMem v1 is a Chinese long-term companion-memory dataset for studying
sequential parametric memory writing. It simulates a model that receives
personalized information about people, relationships, plans, and evolving states
over multiple stages, then writes those memories into model parameters through
LoRA-style fine-tuning.

## Task

The benchmark asks whether a model adapted from Stage 1 to Stage 5 can answer
questions about the cumulative effective memory state at each stage, including
state updates, cross-stage relations, and false-premise rejection.

The main evaluation protocol is stage-aligned:

```text
Stage 1 adapter -> Stage 1 questions
Stage 2 adapter -> Stage 2 questions
...
Stage 5 adapter -> Stage 5 questions
```

Stage `t` questions are not limited to newly introduced Stage `t` facts. They
evaluate the cumulative memory state that is valid up to Stage `t`.

## Files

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

## Size

| Split | Count |
|---|---:|
| Stage 1 training examples | 60 |
| Stage 2 training examples | 43 |
| Stage 3 training examples | 40 |
| Stage 4 training examples | 40 |
| Stage 5 training examples | 40 |
| Total training examples | 223 |
| Evaluation questions | 100 |
| Unique source facts | 66 |

Each stage has 20 evaluation questions, for 100 questions in total.

## Training Format

Training files are JSONL. Each row is a supervised fine-tuning example:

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

The training data does not include system prompts. The `messages` field can be
used directly for chat-style supervised fine-tuning.

## Evaluation Format

Question row example:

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

Reference answer row with the same `id`:

```json
{
  "id": "B1-Q01",
  "stage": 1,
  "batch": "B1",
  "question_no": 1,
  "answer": "阿泽现在做游戏客户端开发。"
}
```

## Question Categories

Each stage contains four question categories:

| Category | Questions per stage | Purpose |
|---|---:|---|
| Exact fact memory | 8 | Tests whether entity facts and details were written correctly |
| Persona/relationship understanding | 4 | Tests entity binding and relationship understanding |
| State and update | 4 | Tests the current valid value of mutable states such as plans, work, and location |
| False-premise rejection | 4 | Tests whether the model rejects decoy facts and incorrect premises |

## Scoring

`data/companionmem_v1/rubric.md` defines a 5-point semantic scoring rubric.
Experiments usually normalize per-question scores to a 0-100 scale. The rubric
checks memory correctness, state consistency, false-premise handling, and clean
answer style.

The score is semantic and rubric-based; it is not exact string matching.

## Scope

CompanionMem v1 is intended for research on sequential parametric memory
writing and LoRA protected-subspace regularization. The release does not include
model weights, trained adapters, or cached evaluation outputs.
