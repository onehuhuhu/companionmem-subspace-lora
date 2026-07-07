#!/usr/bin/env python3
"""Report LoRA adapter parameter and inference-overhead estimates.

Run in the memlora environment because safetensors is installed there:

  companionmem-report-cost \
    --base-model model/qwen3.5-9b \
    outputs/demo/sa_clora/stage_5

The script reads safetensors metadata only; it does not load full weights.
"""

import argparse
import json
from pathlib import Path

try:
    from safetensors import safe_open
except Exception as exc:  # pragma: no cover
    raise SystemExit(
        "safetensors is required. Run with: "
        "companionmem-report-cost ..."
    ) from exc


def product(shape):
    out = 1
    for dim in shape:
        out *= int(dim)
    return out


def safetensor_shapes(path):
    shapes = {}
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            shapes[key] = tuple(handle.get_slice(key).get_shape())
    return shapes


def sum_safetensors_params(paths):
    total = 0
    for path in paths:
        for shape in safetensor_shapes(path).values():
            total += product(shape)
    return total


def find_base_weight_files(base_model):
    model_index = base_model / "model.safetensors.index.json"
    if model_index.exists():
        data = json.loads(model_index.read_text(encoding="utf-8"))
        files = sorted(set(data.get("weight_map", {}).values()))
        return [base_model / file for file in files]
    return sorted(base_model.glob("*.safetensors"))


def adapter_stats(adapter_dir):
    adapter_file = adapter_dir / "adapter_model.safetensors"
    if not adapter_file.exists():
        raise FileNotFoundError(f"missing adapter_model.safetensors: {adapter_file}")
    config_file = adapter_dir / "adapter_config.json"
    config = json.loads(config_file.read_text(encoding="utf-8")) if config_file.exists() else {}
    train_cfg_file = adapter_dir / "training_config.json"
    train_cfg = (
        json.loads(train_cfg_file.read_text(encoding="utf-8"))
        if train_cfg_file.exists()
        else {}
    )

    shapes = safetensor_shapes(adapter_file)
    adapter_params = sum(product(shape) for shape in shapes.values())
    lora_macs_per_token = 0
    lora_a_params = 0
    lora_b_params = 0
    dora_params = 0

    for key, shape in shapes.items():
        params = product(shape)
        if ".lora_A." in key:
            lora_a_params += params
            lora_macs_per_token += params
        elif ".lora_B." in key:
            lora_b_params += params
            lora_macs_per_token += params
        elif "lora_magnitude_vector" in key:
            dora_params += params

    return {
        "adapter_dir": str(adapter_dir),
        "method": train_cfg.get("method", config.get("peft_type", "")),
        "method_effective": train_cfg.get("method_effective", ""),
        "target_modules": ",".join(config.get("target_modules", [])),
        "r": config.get("r", ""),
        "alpha": config.get("lora_alpha", ""),
        "use_dora": config.get("use_dora", False),
        "adapter_params": adapter_params,
        "lora_a_params": lora_a_params,
        "lora_b_params": lora_b_params,
        "dora_params": dora_params,
        "unmerged_lora_macs_per_token": lora_macs_per_token,
        "merged_extra_macs_per_token": 0,
        "sa_probe_tokens": train_cfg.get("sa_probe_tokens_effective", 0),
        "sa_pca_k": train_cfg.get("sa_pca_k_effective", 0),
        "sa_random_k": train_cfg.get("sa_random_k_effective", 0),
    }


def fmt_int(value):
    return f"{int(value):,}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("adapter_dirs", nargs="+", type=Path)
    parser.add_argument("--base-model", type=Path, default=Path("model/qwen3.5-9b"))
    args = parser.parse_args()

    base_files = find_base_weight_files(args.base_model)
    base_params = sum_safetensors_params(base_files) if base_files else 0

    rows = []
    for adapter_dir in args.adapter_dirs:
        stats = adapter_stats(adapter_dir)
        stats["base_params"] = base_params
        stats["adapter_pct_of_base"] = (
            100.0 * stats["adapter_params"] / base_params if base_params else 0.0
        )
        rows.append(stats)

    print(f"Base model: {args.base_model}")
    print(f"Base params: {fmt_int(base_params)}")
    print()
    print(
        "| Adapter | Method | Effective | r | Targets | Adapter params | % of base | "
        "Unmerged MACs/token | Merged extra MACs/token | SA probe |"
    )
    print("|---|---|---|---:|---|---:|---:|---:|---:|---|")
    for row in rows:
        sa_probe = "-"
        if row["sa_probe_tokens"] or row["sa_pca_k"] or row["sa_random_k"]:
            sa_probe = (
                f"tokens={row['sa_probe_tokens']}, "
                f"pca_k={row['sa_pca_k']}, random_k={row['sa_random_k']}"
            )
        print(
            "| {adapter_dir} | {method} | {method_effective} | {r} | {targets} | "
            "{adapter_params} | {pct:.4f}% | {macs} | {merged} | {sa_probe} |".format(
                adapter_dir=row["adapter_dir"],
                method=row["method"],
                method_effective=row["method_effective"],
                r=row["r"],
                targets=row["target_modules"],
                adapter_params=fmt_int(row["adapter_params"]),
                pct=row["adapter_pct_of_base"],
                macs=fmt_int(row["unmerged_lora_macs_per_token"]),
                merged=fmt_int(row["merged_extra_macs_per_token"]),
                sa_probe=sa_probe,
            )
        )


if __name__ == "__main__":
    main()
