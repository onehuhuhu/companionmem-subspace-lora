#!/usr/bin/env python3
"""Summarize a resumable anonymous CompanionMem scoring package."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


DIMENSIONS = ("entity", "fact", "state", "anti_false", "clean")
MAXIMA = {"entity": 1.0, "fact": 1.5, "state": 1.0, "anti_false": 0.75, "clean": 0.75}
METHOD_ORDER = (
    "lora",
    "clora_reproduction",
    "matched_random",
    "sa_clora",
    "update_svd_clora",
    "historical_fisher_clora",
    "contrastive_fisher_clora",
)
DISPLAY = {
    "lora": "LoRA",
    "clora_reproduction": "CLoRA-Reproduction",
    "matched_random": "Matched-Random",
    "sa_clora": "SA-CLoRA",
    "update_svd_clora": "Update-SVD CLoRA",
    "historical_fisher_clora": "Historical-Fisher CLoRA",
    "contrastive_fisher_clora": "Contrastive-Fisher CLoRA",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--package-dir",
        default="eval/scoring/anonymous_stage_aligned_rubric_v1",
    )
    parser.add_argument(
        "--scores-glob",
        default="scores/*.jsonl",
        help="Glob under package-dir for score JSONL files.",
    )
    parser.add_argument(
        "--duplicate-policy",
        choices=("last", "error"),
        default="last",
        help="How to handle duplicate anon_id score lines.",
    )
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def mean_std(values: list[float]) -> dict:
    return {
        "mean": statistics.mean(values) if values else None,
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def validate_score(path: Path, line_no: int, row: dict) -> dict:
    if "anon_id" not in row:
        raise ValueError(f"{path}:{line_no}: missing anon_id")
    for dim in DIMENSIONS:
        if dim not in row:
            raise ValueError(f"{path}:{line_no}: missing {dim}")
        value = float(row[dim])
        lo, hi = 0.0, MAXIMA[dim]
        if not lo <= value <= hi:
            raise ValueError(f"{path}:{line_no}: {dim}={value} outside [{lo}, {hi}]")
        row[dim] = value
    computed_total = sum(float(row[dim]) for dim in DIMENSIONS)
    if "total" not in row or row["total"] is None:
        row["total"] = computed_total
    row["total"] = float(row["total"])
    if abs(row["total"] - computed_total) > 1e-6:
        raise ValueError(
            f"{path}:{line_no}: total={row['total']} but dimensions sum to {computed_total}"
        )
    if not str(row.get("rationale", "")).strip():
        raise ValueError(f"{path}:{line_no}: empty rationale")
    row.setdefault("judge_type", "llm")
    row.setdefault("judge_id", "unknown")
    row.setdefault("scoring_version", "rubric_v1")
    if row["scoring_version"] != "rubric_v1":
        raise ValueError(f"{path}:{line_no}: unexpected scoring_version={row['scoring_version']}")
    return row


def load_scores(package_dir: Path, scores_glob: str, duplicate_policy: str) -> tuple[dict, int]:
    scores: dict[str, dict] = {}
    duplicate_count = 0
    for path in sorted(package_dir.glob(scores_glob)):
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = validate_score(path, line_no, json.loads(line))
            anon_id = row["anon_id"]
            if anon_id in scores:
                duplicate_count += 1
                if duplicate_policy == "error":
                    raise ValueError(f"duplicate score for {anon_id}: {path}:{line_no}")
            row["_score_file"] = str(path)
            scores[anon_id] = row
    return scores, duplicate_count


def stage_total(rows: list[dict]) -> float:
    if len(rows) != 20:
        raise ValueError(f"expected 20 rows in stage cell, found {len(rows)}")
    return sum(float(row["total"]) for row in rows)


def dimension_rates(rows: list[dict]) -> dict[str, float]:
    if not rows:
        return {dim: 0.0 for dim in DIMENSIONS}
    return {
        dim: 100.0 * sum(float(row[dim]) for row in rows) / (len(rows) * MAXIMA[dim])
        for dim in DIMENSIONS
    }


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    package_dir = Path(args.package_dir)
    mapping_rows = load_jsonl(package_dir / "mapping_private.jsonl")
    mapping = {row["anon_id"]: row for row in mapping_rows}
    if len(mapping) != len(mapping_rows):
        raise ValueError("mapping_private.jsonl contains duplicate anon_id values")

    scores, duplicate_count = load_scores(package_dir, args.scores_glob, args.duplicate_policy)
    unknown = sorted(set(scores) - set(mapping))
    if unknown:
        raise ValueError(f"score files contain unknown anon_id values: {unknown[:20]}")

    missing = sorted(set(mapping) - set(scores))
    joined: list[dict] = []
    for anon_id, score in scores.items():
        mapped = mapping[anon_id]
        joined.append(
            {
                **mapped,
                **{dim: score[dim] for dim in DIMENSIONS},
                "total": score["total"],
                "rationale": score.get("rationale"),
                "judge_type": score.get("judge_type"),
                "judge_id": score.get("judge_id"),
                "scoring_version": score.get("scoring_version"),
                "score_file": score.get("_score_file"),
            }
        )
    joined.sort(key=lambda r: (r["method"], int(r["seed"]), int(r["stage"]), r["question_id"]))
    write_jsonl(package_dir / "joined_scores_private.jsonl", joined)

    missing_by_shard: dict[str, list[str]] = defaultdict(list)
    for anon_id in missing:
        missing_by_shard[mapping[anon_id]["shard"]].append(anon_id)

    coverage_rows = []
    for shard in sorted({row["shard"] for row in mapping_rows}):
        shard_ids = [row["anon_id"] for row in mapping_rows if row["shard"] == shard]
        scored = sum(1 for anon_id in shard_ids if anon_id in scores)
        coverage_rows.append(
            {
                "shard": shard,
                "expected": len(shard_ids),
                "scored": scored,
                "missing": len(shard_ids) - scored,
            }
        )
    write_csv(
        package_dir / "coverage_by_shard.csv",
        coverage_rows,
        ["shard", "expected", "scored", "missing"],
    )
    (package_dir / "missing_ids.txt").write_text("\n".join(missing) + ("\n" if missing else ""), encoding="utf-8")

    summary = {
        "package": package_dir.name,
        "expected_records": len(mapping),
        "scored_records": len(scores),
        "missing_records": len(missing),
        "duplicate_scores_seen": duplicate_count,
        "complete": not missing,
        "judge_ids": sorted({str(row.get("judge_id")) for row in scores.values()}),
        "methods": {},
    }

    stage_rows = []
    if not missing:
        rows_by_cell: dict[tuple[str, int, int], list[dict]] = defaultdict(list)
        for row in joined:
            rows_by_cell[(row["method"], int(row["seed"]), int(row["stage"]))].append(row)

        for method in METHOD_ORDER:
            method_summary = {"seeds": {}, "summary": {}}
            seed_avgs = []
            seed_s2s5 = []
            for seed in (42, 43, 44):
                stage_scores = {}
                for stage in range(1, 6):
                    cell = rows_by_cell[(method, seed, stage)]
                    value = stage_total(cell)
                    stage_scores[str(stage)] = value
                    stage_rows.append(
                        {
                            "method": method,
                            "method_display": DISPLAY[method],
                            "seed": seed,
                            "stage": stage,
                            "score": f"{value:.6f}",
                        }
                    )
                avg = statistics.mean(stage_scores[str(stage)] for stage in range(1, 6))
                avg_s2s5 = statistics.mean(stage_scores[str(stage)] for stage in range(2, 6))
                seed_avgs.append(avg)
                seed_s2s5.append(avg_s2s5)
                seed_rows = [
                    row
                    for row in joined
                    if row["method"] == method and int(row["seed"]) == seed
                ]
                method_summary["seeds"][str(seed)] = {
                    "stages": stage_scores,
                    "companionmem": avg,
                    "companionmem_s2_s5": avg_s2s5,
                    "dimension_rates": dimension_rates(seed_rows),
                }
            method_rows = [row for row in joined if row["method"] == method]
            method_summary["summary"] = {
                "companionmem": mean_std(seed_avgs),
                "companionmem_s2_s5": mean_std(seed_s2s5),
                "dimension_rates": dimension_rates(method_rows),
            }
            summary["methods"][method] = method_summary

        write_csv(
            package_dir / "stage_scores.csv",
            stage_rows,
            ["method", "method_display", "seed", "stage", "score"],
        )

    (package_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Anonymous CompanionMem Scoring Summary",
        "",
        f"- Expected records: {summary['expected_records']}",
        f"- Scored records: {summary['scored_records']}",
        f"- Missing records: {summary['missing_records']}",
        f"- Complete: {summary['complete']}",
        f"- Duplicate score lines seen: {duplicate_count}",
        "",
    ]
    if missing:
        lines.extend(
            [
                "## Next Shards",
                "",
                "| Shard | Missing |",
                "|---|---:|",
            ]
        )
        for row in coverage_rows:
            if row["missing"]:
                lines.append(f"| {row['shard']} | {row['missing']} |")
        lines.append("")
    else:
        lines.extend(
            [
                "## Main Results",
                "",
                "| Method | CompanionMem mean | std | S2-S5 mean | S2-S5 std |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for method in METHOD_ORDER:
            stats = summary["methods"][method]["summary"]
            cm = stats["companionmem"]
            s2s5 = stats["companionmem_s2_s5"]
            lines.append(
                f"| {DISPLAY[method]} | {cm['mean']:.2f} | {cm['std']:.2f} | "
                f"{s2s5['mean']:.2f} | {s2s5['std']:.2f} |"
            )
        lines.append("")
    (package_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps({
        "expected": summary["expected_records"],
        "scored": summary["scored_records"],
        "missing": summary["missing_records"],
        "complete": summary["complete"],
        "summary_path": str(package_dir / "summary.md"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
