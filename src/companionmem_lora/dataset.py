import json

from torch.utils.data import Dataset


class ChatJsonlDataset(Dataset):
    def __init__(self, path, tokenizer, max_seq_length):
        self.rows = []
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

        with open(path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if "messages" not in row:
                    raise ValueError(f"{path}:{line_no} has no messages field")
                self.rows.append(row["messages"])

        if not self.rows:
            raise ValueError(f"No training rows found in {path}")

    def __len__(self):
        return len(self.rows)

    def _encode_text(self, text):
        return self.tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
        )["input_ids"]

    def __getitem__(self, idx):
        messages = self.rows[idx]
        full_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        input_ids = self._encode_text(full_text)
        labels = [-100] * len(input_ids)

        for msg_idx, msg in enumerate(messages):
            if msg.get("role") != "assistant":
                continue

            prefix_text = self.tokenizer.apply_chat_template(
                messages[:msg_idx],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            answer_text = self.tokenizer.apply_chat_template(
                messages[: msg_idx + 1],
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            start = len(self._encode_text(prefix_text))
            end = len(self._encode_text(answer_text))
            end = min(end, len(input_ids))
            if start < end:
                labels[start:end] = input_ids[start:end]

        input_ids = input_ids[: self.max_seq_length]
        labels = labels[: self.max_seq_length]
        attention_mask = [1] * len(input_ids)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

