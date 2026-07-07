#!/usr/bin/env python3
"""Build a resumable anonymous CompanionMem scoring package.

The script is intentionally generic: pass an answer manifest JSONL with one row
per method/seed/stage answer file.

Required manifest fields:
  method, method_display, seed, stage, answers

Example row:
  {"method":"sa_clora","method_display":"SA-CLoRA","seed":42,
   "stage":3,"answers":"eval/answers/sa_seed42_stage3.jsonl"}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path
from typing import Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--answers-manifest",
        required=True,
        help="JSONL manifest with method/method_display/seed/stage/answers fields.",
    )
    parser.add_argument(
        "--eval-dir",
        default="data/companionmem_v1/eval",
        help="Directory containing stage_*_questions.jsonl and stage_*_answers.jsonl.",
    )
    parser.add_argument(
        "--rubric",
        default="data/companionmem_v1/rubric.md",
        help="Rubric markdown file copied into the package for scoring reference.",
    )
    parser.add_argument(
        "--output-dir",
        default="eval/scoring/anonymous_stage_aligned_rubric_v1",
    )
    parser.add_argument("--shuffle-seed", type=int, default=20260630)
    parser.add_argument("--shard-size", type=int, default=25)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def stable_source_id(method: str, seed: int, stage: int, qid: str) -> str:
    raw = f"{method}|{seed}|{stage}|{qid}"
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
    return f"SRC-{digest}"


def load_references(eval_dir: Path) -> dict[int, dict[str, dict]]:
    refs: dict[int, dict[str, dict]] = {}
    for q_path in sorted(eval_dir.glob("stage_*_questions.jsonl")):
        stage = int(q_path.stem.split("_")[1])
        a_path = eval_dir / f"stage_{stage}_answers.jsonl"
        questions = {row["id"]: row for row in load_jsonl(q_path)}
        answers = {row["id"]: row for row in load_jsonl(a_path)}
        if set(questions) != set(answers):
            raise ValueError(f"stage {stage}: question/reference ids do not match")
        refs[stage] = {
            qid: {
                **question,
                "reference_answer": answers[qid]["answer"],
            }
            for qid, question in questions.items()
        }
    if not refs:
        raise ValueError(f"no stage question files found under {eval_dir}")
    return refs


def build_records(eval_dir: Path, manifest_path: Path) -> tuple[list[dict], list[dict], list[dict]]:
    refs = load_references(eval_dir)
    manifest_rows = load_jsonl(manifest_path)
    if not manifest_rows:
        raise ValueError(f"empty answers manifest: {manifest_path}")

    public_items: list[dict] = []
    private_map: list[dict] = []
    methods_seen: dict[str, str] = {}

    for item in manifest_rows:
        for field in ("method", "method_display", "seed", "stage", "answers"):
            if field not in item:
                raise ValueError(f"{manifest_path}: missing field {field} in {item}")
        method = str(item["method"])
        method_display = str(item["method_display"])
        seed = int(item["seed"])
        stage = int(item["stage"])
        answer_path = Path(item["answers"])
        if stage not in refs:
            raise ValueError(f"stage {stage} not found in eval references")
        if not answer_path.exists():
            raise FileNotFoundError(answer_path)
        methods_seen.setdefault(method, method_display)

        rows = load_jsonl(answer_path)
        seen: set[str] = set()
        for row in rows:
            qid = row["id"]
            seen.add(qid)
            if qid not in refs[stage]:
                raise ValueError(f"{answer_path}: unexpected question id {qid}")
            ref = refs[stage][qid]
            source_id = stable_source_id(method, seed, stage, qid)
            public_items.append(
                {
                    "source_id": source_id,
                    "stage": stage,
                    "question_id": qid,
                    "category_id": ref.get("category_id"),
                    "category": ref.get("category"),
                    "question": ref["question"],
                    "reference_answer": ref["reference_answer"],
                    "model_answer": row["answer"],
                }
            )
            private_map.append(
                {
                    "source_id": source_id,
                    "method": method,
                    "method_display": method_display,
                    "seed": seed,
                    "stage": stage,
                    "question_id": qid,
                    "category_id": ref.get("category_id"),
                    "answer_path": str(answer_path),
                }
            )
        expected_ids = set(refs[stage])
        if seen != expected_ids:
            raise ValueError(
                f"{answer_path}: answer ids do not match stage {stage}; "
                f"missing={sorted(expected_ids - seen)} extra={sorted(seen - expected_ids)}"
            )

    methods = [{"key": key, "display": display} for key, display in methods_seen.items()]
    return public_items, private_map, methods


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    if out.exists():
        if not args.force:
            raise FileExistsError(f"{out} already exists; use --force to overwrite")
        shutil.rmtree(out)

    out.mkdir(parents=True)
    shards_dir = out / "shards"
    scores_dir = out / "scores"
    shards_dir.mkdir()
    scores_dir.mkdir()

    public_items, private_map, methods = build_records(
        Path(args.eval_dir),
        Path(args.answers_manifest),
    )
    rng = random.Random(args.shuffle_seed)
    paired = list(zip(public_items, private_map))
    rng.shuffle(paired)

    shuffled_items: list[dict] = []
    shuffled_map: list[dict] = []
    for index, (item, mapped) in enumerate(paired, 1):
        shard_index = (index - 1) // args.shard_size + 1
        anon_id = f"ANON-{index:04d}"
        public_row = {
            "anon_id": anon_id,
            **{k: v for k, v in item.items() if k != "source_id"},
        }
        private_row = {
            "anon_id": anon_id,
            "shard": f"shard_{shard_index:03d}",
            **mapped,
        }
        shuffled_items.append(public_row)
        shuffled_map.append(private_row)

    write_jsonl(out / "items.jsonl", shuffled_items)
    write_jsonl(out / "mapping_private.jsonl", shuffled_map)

    shard_count = 0
    for offset in range(0, len(shuffled_items), args.shard_size):
        shard_count += 1
        write_jsonl(
            shards_dir / f"shard_{shard_count:03d}.jsonl",
            shuffled_items[offset : offset + args.shard_size],
        )

    rubric_path = Path(args.rubric)
    if rubric_path.exists():
        shutil.copy2(rubric_path, out / "rubric_snapshot.md")

    manifest = {
        "package": out.name,
        "record_count": len(shuffled_items),
        "method_count": len(methods),
        "methods": methods,
        "shuffle_seed": args.shuffle_seed,
        "shard_size": args.shard_size,
        "shard_count": shard_count,
        "score_schema": {
            "required": [
                "anon_id",
                "entity",
                "fact",
                "state",
                "anti_false",
                "clean",
                "total",
                "rationale",
                "judge_type",
                "judge_id",
                "scoring_version",
            ],
            "ranges": {
                "entity": [0, 1.0],
                "fact": [0, 1.5],
                "state": [0, 1.0],
                "anti_false": [0, 0.75],
                "clean": [0, 0.75],
                "total": [0, 5.0],
            },
        },
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    readme = f"""# Anonymous CompanionMem Scoring Package

This package contains {len(shuffled_items)} anonymized stage-aligned answers.

## Files

- `shards/shard_*.jsonl`: public scoring inputs.
- `mapping_private.jsonl`: private de-anonymization map.
- `scores/`: write score files here, one JSONL per shard.

## Resume Protocol

Score shard by shard. For `shards/shard_001.jsonl`, write:

`scores/shard_001_scores.jsonl`

If scoring stops halfway, keep the partially written score file. The summarizer joins by `anon_id`, skips already scored ids, and reports missing ids.

## Score Line Schema

```json
{{"anon_id":"ANON-0001","entity":1.0,"fact":1.5,"state":1.0,"anti_false":0.75,"clean":0.75,"total":5.0,"rationale":"...","judge_type":"llm","judge_id":"judge-name","scoring_version":"rubric_v1"}}
```
"""
    (out / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
