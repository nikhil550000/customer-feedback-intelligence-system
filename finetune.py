"""Fine-tune a retail sentiment model and compare with the frozen SVM."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.special import softmax
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
    set_seed,
)

from feedback.dataset import prepare, source, split, training_pool
from feedback.sentiment import LABELS, ROOT, Sentiment, model_text
from train import evaluate

MODELS = {
    "distilroberta": (
        "distilbert/distilroberta-base",
        "fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b",
    ),
    "deberta": (
        "microsoft/deberta-v3-small",
        "a36c739020e01763fe789b4b85e2df55d6180012",
    ),
}
PARTITIONS = {
    "train": "9ac657814b47c79518e554f1dacf3c377b85db0883e6c0d39bab1b9f19116f90",
    "validation": "31a251ba08417d33d6054435ec4e9f865dea680e0f70a9765aae584b606d7cce",
    "test": "26f6d179f9845558886b0524e471a9ee0995b2475cb0773011dfc53bab166962",
}


def fingerprint(frame):
    return hashlib.sha256(
        "\n".join(f"{i}:{x}" for i, x in frame.label.items()).encode()
    ).hexdigest()


def load_data(mode):
    frame = source()
    retail, _ = prepare(frame)
    train, val, test = split(retail)
    for name, d in zip(PARTITIONS, (train, val, test)):
        if fingerprint(d) != PARTITIONS[name]:
            raise ValueError(
                f"{name} differs from the original split. Check the dataset and dependencies."
            )
    if mode == "expanded":
        train = training_pool(frame, retail, train)
    if mode == "smoke":
        # Use training and validation rows only. No access to the official test labels for scoring.
        train = train.sample(16, random_state=42)
        val = val.sample(12, random_state=42)
        test = None
    if mode == "pilot":
        train, _ = train_test_split(
            train, train_size=1536, stratify=train.label, random_state=42
        )
        val, test = train_test_split(
            val, train_size=512, test_size=768, stratify=val.label, random_state=42
        )
    return train, val, test


class Examples:
    def __init__(self, frame, tokenizer, length):
        self.labels = np.array([LABELS.index(x) for x in frame.label])
        self.ids = tokenizer(
            frame.text.map(model_text).tolist(),
            max_length=length,
            truncation=True,
            return_attention_mask=False,
        )["input_ids"]
        self.pad = tokenizer.pad_token_id
        self.order = np.argsort([len(row) for row in self.ids], kind="stable")

    def batches(self, size, device, epoch=None):
        # Local length buckets reduce padding. Shuffle both buckets and nearby examples.
        order = self.order.copy()
        rng = np.random.default_rng(epoch)
        if epoch is not None:
            for i in range(0, len(order), size * 16):
                rng.shuffle(order[i : i + size * 16])
        chunks = [order[i : i + size] for i in range(0, len(order), size)]
        if epoch is not None:
            rng.shuffle(chunks)
        for idx in chunks:
            width = ((max(len(self.ids[i]) for i in idx) + 7) // 8) * 8
            inputs = np.full((len(idx), width), self.pad, dtype=np.int64)
            for j, i in enumerate(idx):
                inputs[j, : len(self.ids[i])] = self.ids[i]
            ids = torch.as_tensor(inputs, device=device)
            yield (
                idx,
                {"input_ids": ids, "attention_mask": ids.ne(self.pad)},
                torch.as_tensor(self.labels[idx], device=device, dtype=torch.long),
            )


@torch.inference_mode()
def predict(model, data, size, device):
    model.eval()
    out = np.empty((len(data.ids), 3))
    for indices, x, _ in data.batches(size, device):
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            out[indices] = model(**x).logits.float().cpu().numpy()
    return out


def choose_margin(y, logits):
    # The SVM was also tuned for macro F1 on the validation partition.
    options = []
    for offset in (0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.05):
        pred = (logits + [0, offset, 0]).argmax(axis=1)
        options.append(
            (
                float(
                    f1_score(
                        y, pred, average="macro", labels=[0, 1, 2], zero_division=0
                    )
                ),
                float(np.mean(y == pred)),
                offset,
            )
        )
    return max(options, key=lambda values: values[:2])


def run(args):
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    small = args.mode in ("smoke", "pilot")
    epochs = args.epochs or (1 if args.mode == "smoke" else 2 if small else 3)
    size = args.batch_size or (16 if device.type == "cuda" else 4)
    length = 64 if small else 192
    base, commit = MODELS[args.model]
    is_deberta = args.model == "deberta"
    run_dir = f"deberta-{args.mode}" if is_deberta else args.mode
    path = ROOT / "runs" / run_dir
    path.mkdir(parents=True, exist_ok=True)
    print(
        "Device", device, "mode", args.mode, "batch", size, "epochs", epochs, flush=True
    )
    train, val, test = load_data(args.mode)
    print("Training", len(train), "validation", len(val), flush=True)
    src = args.local_model or base
    revision = {} if args.local_model else {"revision": commit}
    tokenizer = AutoTokenizer.from_pretrained(src, use_fast=not is_deberta, **revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        src,
        num_labels=3,
        id2label=dict(enumerate(LABELS)),
        label2id={k: i for i, k in enumerate(LABELS)},
        # Microsoft's pinned base is a PyTorch state dict. Save trained weights as safetensors.
        use_safetensors=None if is_deberta else True,
        weights_only=True,
        **revision,
    ).to(device)
    training = Examples(train, tokenizer, length)
    validation = Examples(val, tokenizer, length)
    if args.mode == "smoke":
        # Small CPU memory footprint. Exercise a real encoder block and the classifier.
        for p in model.base_model.parameters():
            p.requires_grad_(False)
        for p in model.base_model.encoder.layer[-1].parameters():
            p.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=2e-5,
        weight_decay=0.01,
        foreach=False,
    )
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    steps = (len(train) + size - 1) // size
    schedule = get_linear_schedule_with_warmup(
        optimizer, max(1, int(0.06 * epochs * steps)), epochs * steps
    )
    best = (-1.0, -1.0)
    history = []
    start = perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for step, (_, x, y) in enumerate(training.batches(size, device, 42 + epoch), 1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                loss = model(**x, labels=y).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale:
                schedule.step()
            total += float(loss.detach()) * len(y)
            if step % 100 == 0 or step == steps:
                print(
                    f"Epoch {epoch} step {step}/{steps} loss {total / min(step * size, len(train)):.4f} elapsed {perf_counter() - start:.1f}s",
                    flush=True,
                )
        logits = predict(model, validation, 2 * size, device)
        macro, acc, offset = choose_margin(validation.labels, logits)
        history.append(
            {
                "epoch": epoch,
                "macro_f1": macro,
                "accuracy": acc,
                "neutral_offset": offset,
            }
        )
        print("Validation", history[-1], flush=True)
        if (macro, acc) > best:
            best = (macro, acc)
            calibrated = logits + [0, offset, 0]
            temp = min(
                [0.65, 0.8, 1.0, 1.2, 1.5, 2.0],
                key=lambda t: log_loss(
                    validation.labels, softmax(calibrated / t, axis=1), labels=[0, 1, 2]
                ),
            )
            choice = {
                "epoch": epoch,
                "neutral_offset": offset,
                "temperature": temp,
                "max_length": length,
            }
            model.save_pretrained(path / "checkpoint", safe_serialization=True)
            tokenizer.save_pretrained(path / "checkpoint")
            (path / "checkpoint" / "decision.json").write_text(
                json.dumps(choice, indent=2)
            )
        (path / "history.json").write_text(json.dumps(history, indent=2))
    del optimizer, schedule, model
    model = AutoModelForSequenceClassification.from_pretrained(
        path / "checkpoint", local_files_only=True
    ).to(device)
    report = {
        "mode": args.mode,
        "base": base,
        "revision": commit,
        "seed": 42,
        "device": str(device),
        "train_rows": len(train),
        "validation_rows": len(val),
        "history": history,
        "selected": choice,
        "labels": LABELS,
        "batch_size": size,
        "elapsed_training_seconds": round(perf_counter() - start, 2),
    }
    if test is not None:
        evaluation = Examples(test, tokenizer, length)
        raw = predict(model, evaluation, 2 * size, device)
        values = raw + [0, choice["neutral_offset"], 0]
        transformer = np.array(LABELS)[values.argmax(axis=1)]
        svm = np.array([s for s, _ in Sentiment().predict(test.text)])
        report.update(
            rows=len(test),
            evaluation_partition="validation subset" if small else "retail test",
            fingerprint=fingerprint(test),
            svm=evaluate(test.label, svm),
            transformer=evaluate(test.label, transformer),
        )
        if not small:
            frozen = json.loads((ROOT / "results/evaluation.json").read_text())
            if report["svm"]["matrix"] != frozen["test"][frozen["selected"]]["matrix"]:
                raise ValueError("Frozen SVM predictions changed")
        report["paired"] = {
            "transformer_only_correct": int(
                ((transformer == test.label) & (svm != test.label)).sum()
            ),
            "svm_only_correct": int(
                ((transformer != test.label) & (svm == test.label)).sum()
            ),
        }
        for name in ("svm", "transformer"):
            r = report[name]
            print(
                name,
                "accuracy",
                r["accuracy"],
                "macro F1",
                r["macro avg"]["f1-score"],
                flush=True,
            )
    else:
        assert np.isfinite(predict(model, validation, size, device)).all()
    (path / "comparison.json").write_text(json.dumps(report, indent=2))
    print("Saved", path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODELS), default="distilroberta")
    parser.add_argument(
        "--mode", choices=["retail", "expanded", "smoke", "pilot"], default="retail"
    )
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--local-model", type=Path)
    run(parser.parse_args())
