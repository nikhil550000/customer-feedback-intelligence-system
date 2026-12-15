"""Rebuild the analysis, compare models and package the selected estimator."""

import hashlib
import json
from collections import Counter
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from threadpoolctl import threadpool_limits

from feedback.sentiment import LABELS, MODEL, ROOT, Sentiment, clean, features

URL = "https://www.kaggle.com/api/v1/datasets/download/nicapotato/womens-ecommerce-clothing-reviews"
SHA256 = "bd93cc515747ad1f87b8bc863c9e40da758509e6db6506a96d06976e61e36ee0"
OUT = ROOT / "results"
SEED = 42


def source():
    archive = ROOT / "data" / "reviews.zip"
    archive.parent.mkdir(exist_ok=True)
    if not archive.exists():
        urlretrieve(URL, archive)
    with ZipFile(archive) as z:
        raw = z.read("Womens Clothing E-Commerce Reviews.csv")
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError(
            "Unexpected dataset version. Check the CSV hash in the README."
        )
    return pd.read_csv(archive)


def prepare(frame):
    text = frame["Review Text"].fillna("").map(clean)
    key = text.str.replace(r"[\W_]+", " ", regex=True).str.strip()
    rating = pd.to_numeric(frame["Rating"], errors="coerce")
    valid = rating.isin([1, 2, 3, 4, 5])
    df = pd.DataFrame({"text": text, "key": key, "rating": rating})
    df = df[valid & text.str.contains("[a-z]")].copy()
    conflicts = df.groupby("key").rating.transform("nunique") > 1
    kept = df[~conflicts].drop_duplicates("key").copy()
    kept["label"] = kept.rating.map(
        dict(enumerate(["Negative", "Negative", "Neutral", "Positive", "Positive"], 1))
    )
    audit = {
        "raw": len(frame),
        "missing": frame.isna().sum().to_dict(),
        "blank": int(text.eq("").sum()),
        "invalid_rating": int((~valid).sum()),
        "no_english_letters_nonblank": int(
            (text.ne("") & ~text.str.contains("[a-z]")).sum()
        ),
        "exact_full_rows": int(frame.duplicated().sum()),
        "repeated_normalized_keys": int(df.key.duplicated().sum()),
        "conflicting_rows_removed": int(conflicts.sum()),
        "same_rating_copies_removed": len(df) - int(conflicts.sum()) - len(kept),
        "retained": len(kept),
        "ratings": kept.rating.value_counts().to_dict(),
    }
    return kept, audit


def split(df):
    dev, test = train_test_split(
        df, test_size=0.2, stratify=df.label, random_state=SEED
    )
    train, val = train_test_split(
        dev, test_size=0.2, stratify=dev.label, random_state=SEED
    )
    assert train.key.is_unique and pd.concat([train, val, test]).key.is_unique
    return train, val, test


def explore(df):
    words = df.text.str.findall(r"\b[a-z]+(?:'[a-z]+)?\b")
    lengths = words.str.len()

    def common(rows):
        counts = Counter(
            w
            for tokens in rows
            for w in tokens
            if len(w) > 2 and w not in ENGLISH_STOP_WORDS
        )
        return dict(counts.most_common(15))

    return {
        "word_counts": lengths.describe(percentiles=[0.25, 0.5, 0.75, 0.95]).to_dict(),
        "mean_words_by_label": lengths.groupby(df.label).mean().to_dict(),
        "length_bins": pd.cut(
            lengths,
            [-1, 10, 25, 50, 75, 100, np.inf],
            labels=["0–10", "11–25", "26–50", "51–75", "76–100", "101+"],
        )
        .value_counts(sort=False)
        .to_dict(),
        "frequent": common(words),
        "negative": common(words[df.label == "Negative"]),
    }


def evaluate(y, pred):
    report = classification_report(
        y, pred, labels=LABELS, output_dict=True, zero_division=0
    )
    report["matrix"] = confusion_matrix(y, pred, labels=LABELS).tolist()
    return report


def export(vec, clf, name, test, predictions):
    if isinstance(clf, ComplementNB):
        weights, bias = clf.feature_log_prob_, np.zeros(len(clf.classes_))
    else:
        weights, bias = clf.coef_, clf.intercept_
    MODEL.parent.mkdir(exist_ok=True)
    np.savez_compressed(
        MODEL,
        terms=vec.get_feature_names_out().astype(str),
        idf=vec.idf_,
        weights=weights,
        bias=bias,
        labels=clf.classes_.astype(str),
        name=name,
    )
    served = list(Sentiment().predict(test.text))
    assert all(s == p or s == "Unscored" for (s, _), p in zip(served, predictions))
    return sum(s == "Unscored" for s, _ in served)


def run():
    OUT.mkdir(exist_ok=True)
    df, audit = prepare(source())
    train, val, test = split(df)
    result = {
        "audit": audit,
        "eda_train": explore(train),
        "labels": LABELS,
        "counts": {
            name: part.label.value_counts().to_dict()
            for name, part in zip(
                ["all", "train", "validation", "test"], [df, train, val, test]
            )
        },
    }
    vec = features(min_df=5, max_df=0.98)
    x = vec.fit_transform(train.text)
    xv = vec.transform(val.text)
    result["features"] = x.shape[1]
    candidates = {
        "Complement NB": ComplementNB(alpha=0.3),
        "Logistic regression": LogisticRegression(C=5, max_iter=500),
        "Balanced logistic regression": LogisticRegression(
            C=5, class_weight="balanced", max_iter=500
        ),
    }
    validation = {}
    for name, clf in candidates.items():
        clf.fit(x, train.label)
        validation[name] = f1_score(val.label, clf.predict(xv), average="macro")
        print(name, validation[name], flush=True)
    winner = max(validation, key=validation.get)
    result.update(validation_macro_f1=validation, selected=winner)
    xt = vec.transform(test.text)
    results = {"Majority": evaluate(test.label, [train.label.mode()[0]] * len(test))}
    for name, clf in candidates.items():
        pred = clf.predict(xt)
        results[name] = evaluate(test.label, pred)
        if name == winner:
            result["unscored_test"] = export(vec, clf, name, test, pred)
            # Keep source rows local. Publish only paraphrased error analyses.
            errors = test.assign(
                predicted=pred, score=clf.predict_proba(xt).max(axis=1)
            )
            errors[errors.label != pred].to_csv(
                ROOT / "data" / "errors.csv", index_label="row"
            )
    result["test"] = results
    (OUT / "evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Selected", winner, "test macro F1", results[winner]["macro avg"]["f1-score"])
    from feedback.plots import plot

    plot(result, OUT)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
