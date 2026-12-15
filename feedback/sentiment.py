"""Shared features and portable, pickle-free inference."""

import re
import unicodedata
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "model" / "sentiment.npz"
LABELS = ["Negative", "Neutral", "Positive"]


def clean(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return re.sub(r"\s+", " ", text).strip()


MASK = re.compile(
    r"https?://\S+|www\.\S+|\S+@\S+|"
    r"\b(?:zero|one|two|three|four|five|\d+)(?:\s*[-/]?\s*stars?\b|\s*(?:out of|/)\s*(?:five|5)\b)|"
    r"\b\d[\w-]*\b|[★☆⭐]+"
)


def mask(text):
    """Drop obvious contact strings, numeric identifiers and explicit ratings."""
    return " ".join(MASK.sub(" ", text).split())


def model_text(text):
    return mask(clean(text))


def features(**kwargs):
    return TfidfVectorizer(
        preprocessor=model_text,
        token_pattern=r"(?u)\b[a-z]+(?:'[a-z]+)?\b",
        ngram_range=(1, 2),
        sublinear_tf=True,
        **kwargs,
    )


class Sentiment:
    def __init__(self, path=MODEL):
        with np.load(path, allow_pickle=False) as data:
            vocab = data["terms"].tolist()
            self.counts = features(vocabulary=vocab, use_idf=False, norm=None)
            # Initialize the fixed vocabulary; no statistics are learned here.
            if path.name == "apparel-baseline.npz":
                self.counts.set_params(preprocessor=clean)
            self.counts.fit([""])
            self.idf = data["idf"]
            self.weights = data["weights"]
            self.bias = data["bias"]
            self.labels = data["labels"].tolist()
            self.name = str(data["name"])

    def predict(self, texts):
        x = normalize(self.counts.transform(texts).multiply(self.idf))
        scores = x @ self.weights.T + self.bias
        probabilities = np.exp(scores - scores.max(axis=1, keepdims=True))
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        for row, known in zip(probabilities, x.getnnz(axis=1)):
            if not known:
                yield "Unscored", None
            else:
                yield self.labels[row.argmax()], round(float(row.max()), 4)
