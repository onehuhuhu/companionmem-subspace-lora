#!/usr/bin/env python3
"""Train LoRA / protected-subspace LoRA adapters for CompanionMem.

This release entrypoint intentionally supports only the paper methods:
LoRA, CLoRA-Reproduction, SA-CLoRA / Matched-Random, Update-SVD,
Historical-Fisher, and Contrastive-Fisher.
"""

import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    TrainingArguments,
    set_seed,
)

from companionmem_lora.dataset import ChatJsonlDataset
from companionmem_lora.regularizer import CLoRARegularizer
from companionmem_lora.activation_subspace import build_sa_input_subspaces_by_module
from companionmem_lora.direction_subspace import (
    build_contrastive_fisher_input_subspaces,
    build_historical_fisher_input_subspaces,
    build_update_svd_input_subspaces,
)
from companionmem_lora.trainer import MemorySubspaceTrainer
from companionmem_lora.utils import parse_init_lora_weights, str_to_bool


PAPER_METHODS = {
    "lora",
    "clora",
    "clora_reproduction",
    "sa_clora",
    "update_svd_clora",
    "historical_fisher_clora",
    "contrastive_fisher_clora",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="model/qwen3.5-9b")
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--adapter-in", default=None)
    parser.add_argument("--method", choices=sorted(PAPER_METHODS), default="lora")
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=20)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--lr-scheduler-type", default="constant")
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--init-lora-weights", default="true")
    parser.add_argument("--target-modules", default="q_proj,k_proj,v_proj,o_proj")
    parser.add_argument("--orth-lambda", type=float, default=0.0)
    parser.add_argument("--regularizer-start-ratio", type=float, default=0.0)
    parser.add_argument("--regularizer-ramp-ratio", type=float, default=0.0)
    parser.add_argument("--clora-k", type=int, default=64)
    parser.add_argument("--sa-pca-k", type=int, default=None)
    parser.add_argument("--sa-random-k", type=int, default=None)
    parser.add_argument("--sa-probe-tokens", type=int, default=16384)
    parser.add_argument("--sa-center-activations", type=str_to_bool, default=True)
    parser.add_argument(
        "--subspace-old-train-file",
        default=None,
        help=(
            "Previous-stage calibration JSONL used by historical_fisher_clora "
            "and contrastive_fisher_clora. Stage 1 may omit it."
        ),
    )
    parser.add_argument("--subspace-probe-batches", type=int, default=4)
    parser.add_argument("--subspace-candidate-multiplier", type=int, default=4)
    parser.add_argument("--subspace-random-fill", type=str_to_bool, default=True)
    parser.add_argument("--subspace-eps", type=float, default=1e-7)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def effective_method(method):
    return "clora_reproduction" if method == "clora" else method


def main():
    args = parse_args()
    set_seed(args.seed)

    method = effective_method(args.method)
    clora_reproduction = method == "clora_reproduction"
    sa_clora = method == "sa_clora"
    update_svd = method == "update_svd_clora"
    historical_fisher = method == "historical_fisher_clora"
    contrastive_fisher = method == "contrastive_fisher_clora"
    directional = update_svd or historical_fisher or contrastive_fisher

    enable_clora = (
        method in {
            "clora_reproduction",
            "sa_clora",
            "update_svd_clora",
            "historical_fisher_clora",
            "contrastive_fisher_clora",
        }
        and args.orth_lambda > 0
    )
    if directional and not args.adapter_in:
        enable_clora = False
        print(f"{method} has no --adapter-in; training this stage as plain LoRA.")
    if (historical_fisher or contrastive_fisher) and args.adapter_in and not args.subspace_old_train_file:
        raise ValueError(f"{method} requires --subspace-old-train-file when --adapter-in is set")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_config = {
        **vars(args),
        "method_effective": method,
        "assistant_only_loss": True,
        "clora_reproduction_effective": clora_reproduction,
        "sa_clora_effective": sa_clora,
        "update_svd_clora_effective": update_svd,
        "historical_fisher_clora_effective": historical_fisher,
        "contrastive_fisher_clora_effective": contrastive_fisher,
        "clora_enabled": enable_clora,
        "orth_loss_normalization": "sum" if clora_reproduction else "mean",
        "sa_pca_k_effective": (
            (args.sa_pca_k if args.sa_pca_k is not None else args.clora_k)
            if sa_clora
            else 0
        ),
        "sa_random_k_effective": (
            (args.sa_random_k if args.sa_random_k is not None else 0)
            if sa_clora
            else 0
        ),
        "directional_subspace": (
            "historical_update_svd_rowspace"
            if update_svd
            else "historical_adapter_fisher_gradient_subspace"
            if historical_fisher
            else "contrastive_old_over_current_fisher_gradient_subspace"
            if contrastive_fisher
            else None
        ),
        "orth_loss_formula": (
            "sum_over_modules(1/2||A P_in_random||_F^2 + 1/2||B^T P_out_random||_F^2)"
            if clora_reproduction
            else "mean_modules(1/2||A P_in||_F^2 + 1/2||B^T P_out_random||_F^2)"
            if enable_clora
            else None
        ),
    }
    (output_dir / "training_config.json").write_text(
        json.dumps(training_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    if args.adapter_in:
        model = PeftModel.from_pretrained(model, args.adapter_in, is_trainable=True)
    else:
        target_modules = [m.strip() for m in args.target_modules.split(",") if m.strip()]
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
            init_lora_weights=parse_init_lora_weights(args.init_lora_weights),
        )
        model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_dataset = ChatJsonlDataset(
        args.train_file,
        tokenizer=tokenizer,
        max_seq_length=args.max_seq_length,
    )
    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        label_pad_token_id=-100,
        pad_to_multiple_of=8,
    )

    p_in_by_module = None
    if enable_clora and sa_clora:
        p_in_by_module = build_sa_input_subspaces_by_module(
            model=model,
            dataset=train_dataset,
            collator=collator,
            target_modules=args.target_modules,
            pca_k=args.sa_pca_k if args.sa_pca_k is not None else args.clora_k,
            random_k=args.sa_random_k if args.sa_random_k is not None else 0,
            max_tokens_per_module=args.sa_probe_tokens,
            center_activations=args.sa_center_activations,
            seed=args.seed,
        )
    elif enable_clora and update_svd:
        p_in_by_module = build_update_svd_input_subspaces(
            model=model,
            target_modules=args.target_modules,
            k=args.clora_k,
            seed=args.seed,
            adapter_name="default",
            random_fill=args.subspace_random_fill,
            eps=args.subspace_eps,
        )
    elif enable_clora and historical_fisher:
        old_dataset = ChatJsonlDataset(
            args.subspace_old_train_file,
            tokenizer=tokenizer,
            max_seq_length=args.max_seq_length,
        )
        p_in_by_module = build_historical_fisher_input_subspaces(
            model=model,
            old_dataset=old_dataset,
            collator=collator,
            target_modules=args.target_modules,
            k=args.clora_k,
            max_batches=args.subspace_probe_batches,
            seed=args.seed,
            adapter_name="default",
            random_fill=args.subspace_random_fill,
            eps=args.subspace_eps,
        )
    elif enable_clora and contrastive_fisher:
        old_dataset = ChatJsonlDataset(
            args.subspace_old_train_file,
            tokenizer=tokenizer,
            max_seq_length=args.max_seq_length,
        )
        p_in_by_module = build_contrastive_fisher_input_subspaces(
            model=model,
            old_dataset=old_dataset,
            new_dataset=train_dataset,
            collator=collator,
            target_modules=args.target_modules,
            k=args.clora_k,
            max_batches=args.subspace_probe_batches,
            candidate_multiplier=args.subspace_candidate_multiplier,
            seed=args.seed,
            adapter_name="default",
            random_fill=args.subspace_random_fill,
            eps=args.subspace_eps,
        )

    clora_regularizer = None
    if enable_clora:
        clora_regularizer = CLoRARegularizer(
            model,
            adapter_name="default",
            k=args.clora_k,
            seed=args.seed,
            p_in_by_module=p_in_by_module,
            share_subspace_by_dim=not (clora_reproduction or sa_clora or directional),
            reduction="sum" if clora_reproduction else "mean",
        )
        print(
            "Initialized protected-subspace regularizer for "
            f"{len(clora_regularizer.p_in)} LoRA modules "
            f"(method={method}, k={args.clora_k}, lambda={args.orth_lambda}, "
            f"reduction={clora_regularizer.reduction})."
        )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_steps=args.warmup_steps,
        max_grad_norm=args.max_grad_norm,
        logging_steps=args.logging_steps,
        save_strategy="epoch",
        save_total_limit=3,
        fp16=True,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        report_to="none",
        remove_unused_columns=False,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    trainer = MemorySubspaceTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collator,
        clora_regularizer=clora_regularizer,
        orth_lambda=args.orth_lambda if enable_clora else 0.0,
        regularizer_start_ratio=args.regularizer_start_ratio,
        regularizer_ramp_ratio=args.regularizer_ramp_ratio,
    )
    trainer.train()

    if torch.cuda.is_available():
        print(
            "{"
            f"'cuda_peak_allocated_gib': '{torch.cuda.max_memory_allocated() / (1024**3):.3f}', "
            f"'cuda_peak_reserved_gib': '{torch.cuda.max_memory_reserved() / (1024**3):.3f}'"
            "}"
        )

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Saved LoRA adapter to: {output_dir}")


if __name__ == "__main__":
    main()
