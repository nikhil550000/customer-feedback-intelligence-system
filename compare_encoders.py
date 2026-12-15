"""Replay both saved retail checkpoints on the same rows and compare paired errors."""

import argparse
import json
from pathlib import Path

import numpy as np

from feedback.dataset import prepare, source, split
from feedback.sentiment import LABELS, ROOT


def compare(truth, first, second, company, repeats=5000):
    """Resample whole companies so multiple reviews of a retailer stay together."""
    truth, first, second = map(np.asarray, (truth, first, second))
    groups, ids = np.unique(company, return_inverse=True)
    counts = np.zeros((len(groups), 2, 3, 3), dtype=np.int64)
    for j, labels in enumerate((first, second)):
        np.add.at(counts[:, j], (ids, truth, labels), 1)

    def scores(m):
        diag = np.diagonal(m, axis1=-2, axis2=-1)
        acc = diag.sum(-1) / m.sum(axis=(-1, -2))
        f1 = (2 * diag / np.maximum(1, m.sum(-1) + m.sum(-2))).mean(-1)
        return np.stack((acc, f1), axis=-1)

    rng = np.random.default_rng(42)
    weights = rng.multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), size=repeats
    )
    resampled = scores((weights @ counts.reshape(len(groups), -1)).reshape(-1, 2, 3, 3))
    limits = np.quantile(resampled[:, 1] - resampled[:, 0], [0.025, 0.975], axis=0)
    one = truth == first
    two = truth == second
    return {
        "rows": len(truth),
        "companies": len(groups),
        "both_correct": int((one & two).sum()),
        "distilroberta_only_correct": int((one & ~two).sum()),
        "deberta_only_correct": int((two & ~one).sum()),
        "both_wrong": int((~one & ~two).sum()),
        "different_predictions": int((first != second).sum()),
        "matrices": counts.sum(0).tolist(),
        "bootstrap": {
            "seed": 42,
            "resamples": repeats,
            "unit": "company",
            "deberta_minus_distilroberta_accuracy_95": limits[:, 0].tolist(),
            "deberta_minus_distilroberta_macro_f1_95": limits[:, 1].tolist(),
        },
    }


def replay(folder, test, expected_name):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from finetune import MODELS, Examples, fingerprint, predict

    report = json.loads((folder / "comparison.json").read_text())
    checkpoint = folder / "checkpoint"
    settings = json.loads((checkpoint / "decision.json").read_text())
    if (
        report["fingerprint"] != fingerprint(test)
        or report["selected"] != settings
        or report["labels"] != LABELS
        or report["base"] != MODELS[expected_name][0]
    ):
        raise ValueError("Mismatched checkpoint or split")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True, use_fast=expected_name != "deberta"
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True
    ).to(device)
    samples = Examples(test, tokenizer, settings["max_length"])
    logits = predict(model, samples, 2 * report["batch_size"], device)
    predictions = (logits + [0, settings["neutral_offset"], 0]).argmax(axis=1)
    return predictions, report["transformer"]["matrix"]


def run(distilroberta, deberta):
    _, _, test = split(prepare(source())[0])
    first, m1 = replay(distilroberta, test, "distilroberta")
    second, m2 = replay(deberta, test, "deberta")
    result = compare([LABELS.index(v) for v in test.label], first, second, test.company)
    if result["matrices"] != [m1, m2]:
        raise ValueError(
            "Replay differs from training evaluation. Use the original GPU and precision."
        )
    print("PAIRED_RESULT", json.dumps(result))
    (deberta / "paired.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--distilroberta", type=Path, default=ROOT / "runs/retail")
    p.add_argument("--deberta", type=Path, default=ROOT / "runs/deberta-retail")
    args = p.parse_args()
    run(args.distilroberta, args.deberta)
