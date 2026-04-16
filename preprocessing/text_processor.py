"""
Text preprocessing for toxic chat detection.
Handles tokenization, cleaning, and encoding for local client data.
"""

import re
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

MAX_LEN = 128
PRETRAINED_MODEL = "distilbert-base-uncased"


class ToxicChatDataset(Dataset):
    """PyTorch Dataset for toxic chat samples."""

    def __init__(self, texts: list[str], labels: list[int], tokenizer):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


class TextProcessor:
    """Cleans and tokenizes raw chat messages."""

    def __init__(self, model_name: str = PRETRAINED_MODEL):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

    def clean(self, text: str) -> str:
        text = text.lower().strip()
        text = re.sub(r"http\S+|www\S+", "[URL]", text)
        text = re.sub(r"@\w+", "[USER]", text)
        text = re.sub(r"\s+", " ", text)
        return text

    def prepare_dataset(
        self, texts: list[str], labels: list[int]
    ) -> ToxicChatDataset:
        cleaned = [self.clean(t) for t in texts]
        return ToxicChatDataset(cleaned, labels, self.tokenizer)
