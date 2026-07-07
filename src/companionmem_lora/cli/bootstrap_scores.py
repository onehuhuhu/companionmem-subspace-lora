#!/usr/bin/env python3
"""Hierarchical paired bootstrap for anonymous CompanionMem rescoring results."""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path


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
SEEDS = (42, 43, 44)
STAGES = (1, 2, 3, 4, 5)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--package-dir",
        default="eval/scoring/anonymous_stage_aligned_rubric_v1",
    )
    parser.add_argument("--target-method", default="sa_clora")
    parser.add_argument("--replicates", type=int, default=20000)
    parser.add_argument("--random-seed", type=int, default=20260630)
    return parser.parse_args()


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def fmt(value: float) -> str:
    return f"{value:.2f}"


def load_joined_scores(package_dir: Path) -> tuple[dict, dict[int, list[str]]]:
    joined_path = package_dir / "joined_scores_private.jsonl"
    if not joined_path.exists():
        raise FileNotFoundError(
            f"{joined_path} not found. Run summarize_anonymous_companionmem_scores.py first."
        )

    scores: dict[tuple[str, int, int, str], float] = {}
    question_ids: dict[int, list[str]] = defaultdict(list)
    for line in joined_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        method = row["method"]
        seed = int(row["seed"])
        stage = int(row["stage"])
        question_id = row["question_id"]
        key = (method, seed, stage, question_id)
        if key in scores:
            raise ValueError(f"duplicate score key: {key}")
        # Convert per-question 0-5 rubric score to 0-100 scale before averaging.
        scores[key] = float(row["total"]) * 20.0
        if question_id not in question_ids[stage]:
            question_ids[stage].append(question_id)

    for stage in STAGES:
        ids = question_ids[stage]
        if len(ids) != 20:
            raise ValueError(f"stage {stage}: expected 20 question ids, found {len(ids)}")

    for method in METHOD_ORDER:
        for seed in SEEDS:
            for stage in STAGES:
                for question_id in question_ids[stage]:
                    key = (method, seed, stage, question_id)
                    if key not in scores:
                        raise ValueError(f"missing score key: {key}")

    return scores, dict(question_ids)


def mean_for_questions(
    scores: dict[tuple[str, int, int, str], float],
    method: str,
    seed: int,
    stage: int,
    question_ids: list[str],
) -> float:
    return statistics.mean(scores[(method, seed, stage, question_id)] for question_id in question_ids)


def actual_metric(
    scores: dict[tuple[str, int, int, str], float],
    question_ids: dict[int, list[str]],
    method: str,
    stages: tuple[int, ...],
) -> float:
    seed_values = []
    for seed in SEEDS:
        stage_values = [
            mean_for_questions(scores, method, seed, stage, question_ids[stage])
            for stage in stages
        ]
        seed_values.append(statistics.mean(stage_values))
    return statistics.mean(seed_values)


def actual_stage_deltas(
    scores: dict[tuple[str, int, int, str], float],
    question_ids: dict[int, list[str]],
    target: str,
    comparator: str,
) -> dict[str, float]:
    result = {}
    for stage in STAGES:
        deltas = []
        for seed in SEEDS:
            target_value = mean_for_questions(scores, target, seed, stage, question_ids[stage])
            comparator_value = mean_for_questions(scores, comparator, seed, stage, question_ids[stage])
            deltas.append(target_value - comparator_value)
        result[str(stage)] = statistics.mean(deltas)
    return result


def paired_question_win_rate(
    scores: dict[tuple[str, int, int, str], float],
    question_ids: dict[int, list[str]],
    target: str,
    comparator: str,
    stages: tuple[int, ...],
) -> dict[str, float]:
    wins = ties = losses = total = 0
    for seed in SEEDS:
        for stage in stages:
            for question_id in question_ids[stage]:
                diff = scores[(target, seed, stage, question_id)] - scores[(comparator, seed, stage, question_id)]
                total += 1
                if diff > 1e-9:
                    wins += 1
                elif diff < -1e-9:
                    losses += 1
                else:
                    ties += 1
    return {
        "win_rate": wins / total,
        "tie_rate": ties / total,
        "loss_rate": losses / total,
        "n": total,
    }


def bootstrap_metric_delta(
    scores: dict[tuple[str, int, int, str], float],
    question_ids: dict[int, list[str]],
    target: str,
    comparator: str,
    stages: tuple[int, ...],
    replicates: int,
    rng: random.Random,
) -> list[float]:
    samples = []
    for _ in range(replicates):
        deltas = []
        sampled_seeds = rng.choices(SEEDS, k=len(SEEDS))
        sampled_stages = rng.choices(stages, k=len(stages))
        for seed in sampled_seeds:
            for stage in sampled_stages:
                sampled_questions = rng.choices(question_ids[stage], k=20)
                target_value = mean_for_questions(scores, target, seed, stage, sampled_questions)
                comparator_value = mean_for_questions(scores, comparator, seed, stage, sampled_questions)
                deltas.append(target_value - comparator_value)
        samples.append(statistics.mean(deltas))
    return samples


def summarize_samples(samples: list[float]) -> dict:
    return {
        "bootstrap_mean": statistics.mean(samples),
        "ci_95": [percentile(samples, 0.025), percentile(samples, 0.975)],
        "probability_positive": sum(value > 0 for value in samples) / len(samples),
    }


def main() -> None:
    args = parse_args()
    package_dir = Path(args.package_dir)
    target = args.target_method
    if target not in METHOD_ORDER:
        raise ValueError(f"unknown target method: {target}")

    scores, question_ids = load_joined_scores(package_dir)
    rng = random.Random(args.random_seed)

    result = {
        "method": "hierarchical paired bootstrap",
        "package_dir": str(package_dir),
        "target_method": target,
        "target_display": DISPLAY[target],
        "levels": ["seed", "stage", "question"],
        "replicates": args.replicates,
        "random_seed": args.random_seed,
        "comparisons": {},
    }

    for comparator in METHOD_ORDER:
        if comparator == target:
            continue
        companion_samples = bootstrap_metric_delta(
            scores, question_ids, target, comparator, STAGES, args.replicates, rng
        )
        s2s5_samples = bootstrap_metric_delta(
            scores, question_ids, target, comparator, (2, 3, 4, 5), args.replicates, rng
        )
        result["comparisons"][comparator] = {
            "display": DISPLAY[comparator],
            "companionmem_delta": {
                **summarize_samples(companion_samples),
                "actual_delta": actual_metric(scores, question_ids, target, STAGES)
                - actual_metric(scores, question_ids, comparator, STAGES),
            },
            "s2_s5_delta": {
                **summarize_samples(s2s5_samples),
                "actual_delta": actual_metric(scores, question_ids, target, (2, 3, 4, 5))
                - actual_metric(scores, question_ids, comparator, (2, 3, 4, 5)),
            },
            "stage_deltas": actual_stage_deltas(scores, question_ids, target, comparator),
            "paired_question_win_rate_all_stages": paired_question_win_rate(
                scores, question_ids, target, comparator, STAGES
            ),
            "paired_question_win_rate_s2_s5": paired_question_win_rate(
                scores, question_ids, target, comparator, (2, 3, 4, 5)
            ),
        }

    output_json = package_dir / "paired_bootstrap_private.json"
    output_md = package_dir / "paired_bootstrap_private.md"
    output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Anonymous CompanionMem Paired Bootstrap",
        "",
        f"Target method: {DISPLAY[target]}",
        f"Replicates: {args.replicates}",
        "Resampling levels: seed -> stage -> question.",
        "Delta is target minus comparator on the 0-100 CompanionMem scale.",
        "",
        "## CompanionMem",
        "",
        "| Comparator | Actual delta | Bootstrap mean | 95% CI | P(delta > 0) | Win/Tie/Loss |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for comparator in METHOD_ORDER:
        if comparator == target:
            continue
        item = result["comparisons"][comparator]["companionmem_delta"]
        win = result["comparisons"][comparator]["paired_question_win_rate_all_stages"]
        lines.append(
            f"| {DISPLAY[comparator]} | {fmt(item['actual_delta'])} | {fmt(item['bootstrap_mean'])} | "
            f"[{fmt(item['ci_95'][0])}, {fmt(item['ci_95'][1])}] | "
            f"{item['probability_positive']:.3f} | "
            f"{win['win_rate']:.3f}/{win['tie_rate']:.3f}/{win['loss_rate']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## S2-S5",
            "",
            "| Comparator | Actual delta | Bootstrap mean | 95% CI | P(delta > 0) | Win/Tie/Loss |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for comparator in METHOD_ORDER:
        if comparator == target:
            continue
        item = result["comparisons"][comparator]["s2_s5_delta"]
        win = result["comparisons"][comparator]["paired_question_win_rate_s2_s5"]
        lines.append(
            f"| {DISPLAY[comparator]} | {fmt(item['actual_delta'])} | {fmt(item['bootstrap_mean'])} | "
            f"[{fmt(item['ci_95'][0])}, {fmt(item['ci_95'][1])}] | "
            f"{item['probability_positive']:.3f} | "
            f"{win['win_rate']:.3f}/{win['tie_rate']:.3f}/{win['loss_rate']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Stage Deltas",
            "",
            "| Comparator | S1 | S2 | S3 | S4 | S5 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for comparator in METHOD_ORDER:
        if comparator == target:
            continue
        stage_deltas = result["comparisons"][comparator]["stage_deltas"]
        lines.append(
            f"| {DISPLAY[comparator]} | "
            f"{fmt(stage_deltas['1'])} | {fmt(stage_deltas['2'])} | {fmt(stage_deltas['3'])} | "
            f"{fmt(stage_deltas['4'])} | {fmt(stage_deltas['5'])} |"
        )

    lines.extend(
        [
            "",
            "Interpretation note: only three training seeds are available. A CI crossing 0 means the result should be described as a trend or higher mean, not as a statistically stable advantage.",
            "",
        ]
    )
    output_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {output_json}")
    print(f"Wrote {output_md}")


if __name__ == "__main__":
    main()
