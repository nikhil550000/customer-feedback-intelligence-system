"""Offline sentiment backends. Keep the lightweight install independent of Torch."""

import json
from functools import lru_cache
from importlib.util import find_spec
from threading import Lock

from feedback.sentiment import LABELS, ROOT, Sentiment, model_text

NAMES = {
    "distilroberta": "DistilRoBERTa",
    "deberta": "DeBERTa-v3-small",
    "svm": "Multi-sector SVM",
}
CHECKPOINTS = {
    "distilroberta": ROOT / "runs/retail/checkpoint",
    "deberta": ROOT / "runs/deberta-retail/checkpoint",
}
TOKENIZERS = {"distilroberta": "tokenizer.json", "deberta": "spm.model"}
COMMON = ("config.json", "model.safetensors", "decision.json", "tokenizer_config.json")


def available_models():
    available = []
    for key, folder in CHECKPOINTS.items():
        if not all((folder / item).is_file() for item in (*COMMON, TOKENIZERS[key])):
            continue
        modules = ["transformers", "torch", "safetensors"]
        if key == "deberta":
            modules.append("sentencepiece")
        if all(find_spec(name) for name in modules):
            available.append(key)
    return [*available, "svm"]


class RetailEncoder:
    def __init__(self, key):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        folder = CHECKPOINTS[key]
        settings = json.loads((folder / "decision.json").read_text())
        self.length = settings["max_length"]
        self.offset = settings["neutral_offset"]
        self.temperature = settings["temperature"]
        if not 0 < self.length <= 512 or not self.temperature > 0:
            raise ValueError("Invalid checkpoint settings")
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        self.tokenizer = AutoTokenizer.from_pretrained(
            folder, local_files_only=True, use_fast=key != "deberta"
        )
        self.model, info = AutoModelForSequenceClassification.from_pretrained(
            folder,
            local_files_only=True,
            use_safetensors=True,
            output_loading_info=True,
        )
        if any(info.values()) or self.model.config.id2label != dict(enumerate(LABELS)):
            raise ValueError("Incompatible classifier or label order")
        self.model.eval()

    def predict(self, texts):
        import torch

        # Group similar lengths to keep padding small, then restore the CSV order.
        clean = [model_text(text) for text in texts]
        indices = [i for i, text in enumerate(clean) if any(c.isalpha() for c in text)]
        indices.sort(key=lambda i: len(clean[i]))
        results = [("Unscored", None)] * len(texts)
        with torch.inference_mode():
            for start in range(0, len(indices), 16):
                batch = indices[start : start + 16]
                tokens = self.tokenizer(
                    [clean[i] for i in batch],
                    truncation=True,
                    max_length=self.length,
                    padding=True,
                    return_tensors="pt",
                )
                logits = self.model(
                    input_ids=tokens.input_ids,
                    attention_mask=tokens.attention_mask.bool(),
                ).logits
                logits[:, 1] += self.offset
                probs = (logits / self.temperature).softmax(dim=1)
                scores, labels = probs.max(dim=1)
                for i, score, label in zip(
                    batch, scores.tolist(), labels.tolist(), strict=True
                ):
                    results[i] = LABELS[label], round(score, 4)
        return results


@lru_cache(maxsize=3)
def load_model(key):
    return Sentiment() if key == "svm" else RetailEncoder(key)


# Serialize cold starts and CPU batches across simultaneous local requests.
_inference_lock = Lock()


def predict(key, texts):
    with _inference_lock:
        return list(load_model(key).predict(texts))
