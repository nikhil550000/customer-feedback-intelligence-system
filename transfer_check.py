"""Frozen-model comparison on a second Trustpilot collection about Amazon."""

import hashlib
import io
import json
from urllib.request import urlretrieve
from zipfile import ZipFile

import pandas as pd

from feedback.dataset import prepare, source
from feedback.sentiment import MODEL, ROOT, Sentiment
from train import evaluate

URL = "https://www.kaggle.com/api/v1/datasets/download/nguyentuongquang/review-and-rating-for-amazon"
SHA256 = "a42340eba708a0946d4750c19e1122c5914980c7393ede86c12c9ca9cf4dd8de"


def run():
    path = ROOT / "data" / "shop.zip"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        urlretrieve(URL, path)
    with ZipFile(path) as archive:
        data = archive.read("review_for_amazon.csv")
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected Amazon review file version.")
    frame = pd.read_csv(
        io.BytesIO(data),
        usecols=["comment", "rating", "country"],
        encoding="cp1252",
        encoding_errors="replace",
    )
    # Geography limits language variation but cannot guarantee English.
    frame = frame.rename(columns={"comment": "review", "rating": "stars"})
    frame["company"] = "amazon.com"
    frame["category"] = frame.country
    sample, audit = prepare(frame, ["US", "GB"])
    primary = source()
    uk, _ = prepare(primary, primary.category.unique())
    external = sample[~sample.key.isin(uk.key)]
    report = {
        "audit": audit,
        "overlap_removed": len(sample) - len(external),
        "counts": external.label.value_counts().to_dict(),
        "test": {},
    }
    for path in [MODEL.with_name("apparel-baseline.npz"), MODEL]:
        classifier = Sentiment(path)
        pred = [label for label, _ in classifier.predict(external.text)]
        values = evaluate(external.label, pred)
        report["test"][path.stem] = values
        print(
            path.stem,
            len(external),
            values["accuracy"],
            values["macro avg"]["f1-score"],
            flush=True,
        )
    (ROOT / "results/transfer.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    run()
