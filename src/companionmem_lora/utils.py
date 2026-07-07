import argparse


def str_to_bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got {value!r}")


def parse_init_lora_weights(value):
    value = str(value).strip()
    lowered = value.lower()
    if lowered in {"1", "true", "yes", "y", "on"}:
        return True
    if lowered in {"0", "false", "no", "n", "off"}:
        return False
    return value


def build_forbidden_token_ids(tokenizer, forbidden_token_strings):
    token_ids = set()
    strings = [s.strip() for s in forbidden_token_strings.split(",") if s.strip()]
    for text in strings:
        ids = tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
        )["input_ids"]
        token_ids.update(int(token_id) for token_id in ids)
    for token in ["bos_token_id", "eos_token_id", "pad_token_id"]:
        token_id = getattr(tokenizer, token, None)
        if token_id is not None:
            token_ids.discard(int(token_id))
    return sorted(token_ids)

