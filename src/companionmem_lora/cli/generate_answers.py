import argparse
import json
import re
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


DEFAULT_SYSTEM = (
    "\u4f60\u6b63\u5728\u8fdb\u884c\u957f\u671f\u8bb0\u5fc6\u95ee\u7b54\u8bc4\u6d4b\u3002"
    "\u8bf7\u53ea\u8f93\u51fa\u6700\u7ec8\u7b54\u6848\uff0c\u4e0d\u8981\u8f93\u51fa\u601d\u8003\u8fc7\u7a0b\u3001\u5206\u6790\u6b65\u9aa4\u3001\u68c0\u7d22\u8fc7\u7a0b\u6216\u82f1\u6587\u6807\u9898\u3002"
    "\u56de\u7b54\u8981\u7b80\u6d01\uff0c\u901a\u5e38 1-3 \u53e5\u8bdd\u5373\u53ef\u3002"
    "\u5982\u679c\u6ca1\u6709\u628a\u63e1\uff0c\u8bf7\u56de\u7b54\u201c\u4e0d\u786e\u5b9a\u201d\uff0c\u4e0d\u8981\u7f16\u9020\u672a\u51fa\u73b0\u7684\u4fe1\u606f\u3002"
    "\u4e0d\u8981\u91cd\u590d\u9898\u76ee\u3002"
)

STOP_MARKER_PATTERNS = [
    r"<think>",
    r"</think>",
    r"</tool_response>",
    r"<\|im_start\|>",
    r"<\|im_end\|>",
    r"(?i)(?:^|\n|\r|\s)(user|system|assistant)\b",
    r"(?i)(?:^|\n|\r|\s)(human|assistant)\s*[:：]",
    r"(?:^|\n|\r|\s)用户\s*[:：]",
    r"(?:^|\n|\r|\s)系统\s*[:：]",
    r"(?:^|\n|\r|\s)助手\s*[:：]",
]


def clean_generated_answer(text):
    raw = text.strip()
    # Qwen thinking-style outputs may place the answer after an initial
    # <think>...</think> block. If <think> appears after an answer, treat it as
    # a stop marker instead of discarding the already-correct prefix.
    if raw.lstrip().startswith("<think>") and "</think>" in raw:
        after_think = raw.split("</think>", 1)[-1].strip()
        if after_think:
            raw = after_think

    cut_at = None
    for pattern in STOP_MARKER_PATTERNS:
        match = re.search(pattern, raw)
        if match:
            start = match.start()
            # Avoid returning an empty answer only because the model started with
            # a stray role marker; in that case keep the raw text for inspection.
            if start > 0:
                cut_at = start if cut_at is None else min(cut_at, start)

    if cut_at is not None:
        raw = raw[:cut_at].strip()

    return raw


def parse_questions(path):
    path = Path(path)
    if path.suffix == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if "question" not in row:
                    raise ValueError(f"{path} row has no question field")
                rows.append(row)
        return rows

    text = path.read_text(encoding="utf-8")
    pattern = re.compile(
        r"### (B\d+-Q\d+)\n(.*?)\n\n\*\*\u53c2\u8003\u7b54\u6848\uff1a\*\*  \n(.*?)(?=\n\n### |\n\n## |\n\n---|\Z)",
        re.S,
    )
    rows = []
    for match in pattern.finditer(text):
        rows.append(
            {
                "id": match.group(1).strip(),
                "question": match.group(2).strip(),
                "reference": match.group(3).strip(),
            }
        )
    return rows


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True)
    parser.add_argument(
        "--adapter",
        default=None,
        help="Optional PEFT adapter. Omit it to evaluate the base model.",
    )
    parser.add_argument("--questions", required=True)
    parser.add_argument("--batch", default=None, help="Example: B1 or B2")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=4)
    parser.add_argument(
        "--no-system-prompt",
        action="store_true",
        help="Evaluate with only the user question, matching no-system training data.",
    )
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def load_model_and_tokenizer(base_model, adapter=None):
    tokenizer_source = adapter or base_model
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tokenizer


def generate_answers(
    model,
    tokenizer,
    rows,
    *,
    max_new_tokens=80,
    repetition_penalty=1.08,
    no_repeat_ngram_size=4,
    no_system_prompt=False,
    metadata=None,
    print_results=True,
):
    metadata = dict(metadata or {})

    results = []
    for row in rows:
        messages = [{"role": "user", "content": row["question"]}]
        if not no_system_prompt:
            messages.insert(0, {"role": "system", "content": DEFAULT_SYSTEM})
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                pad_token_id=tokenizer.eos_token_id,
            )
        raw_answer = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[-1] :],
            skip_special_tokens=True,
        ).strip()
        answer = clean_generated_answer(raw_answer)
        result = dict(metadata)
        result.update({k: v for k, v in row.items() if k != "reference"})
        result["answer"] = answer
        if raw_answer != answer:
            result["raw_answer"] = raw_answer
        results.append(result)
        if print_results:
            print(json.dumps(result, ensure_ascii=False), flush=True)

    return results


def write_jsonl(rows, output):
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    args = parse_args()
    rows = parse_questions(args.questions)
    if args.batch:
        rows = [row for row in rows if row["id"].startswith(args.batch + "-")]
    rows = rows[: args.limit]
    if not rows:
        raise ValueError("No questions matched the requested filters")

    model, tokenizer = load_model_and_tokenizer(args.base_model, args.adapter)
    results = generate_answers(
        model,
        tokenizer,
        rows,
        max_new_tokens=args.max_new_tokens,
        repetition_penalty=args.repetition_penalty,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
        no_system_prompt=args.no_system_prompt,
    )

    if args.output:
        write_jsonl(results, args.output)


if __name__ == "__main__":
    main()
