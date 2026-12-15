"""Rebuild the analysis, compare models and package the selected estimator."""

import json
from collections import Counter

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score, log_loss
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from feedback.categories import review_reason
from feedback.dataset import prepare, source, split, training_pool
from feedback.sentiment import LABELS, MODEL, ROOT, Sentiment, features, mask

OUT = ROOT / "results"


def explore(df):
    words = df.text.map(mask).str.findall(r"\b[a-z]+(?:'[a-z]+)?\b")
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
    report["accuracy"] = float(np.mean(np.asarray(y) == np.asarray(pred)))
    report["abstentions_by_class"] = [
        int(((np.asarray(pred) == "Unscored") & (np.asarray(y) == label)).sum())
        for label in LABELS
    ]
    return report


def export(vec, clf, name, test, predictions, temp):
    if isinstance(clf, ComplementNB):
        weights, bias = clf.feature_log_prob_, np.zeros(len(clf.classes_))
    else:
        weights, bias = clf.coef_, clf.intercept_
    MODEL.parent.mkdir(exist_ok=True)
    np.savez_compressed(
        MODEL,
        terms=vec.get_feature_names_out().astype(str),
        idf=vec.idf_,
        weights=weights / temp,
        bias=bias / temp,
        labels=clf.classes_.astype(str),
        name=name,
    )
    served = list(Sentiment().predict(test.text))
    assert all(s == p or s == "Unscored" for (s, _), p in zip(served, predictions))
    return sum(s == "Unscored" for s, _ in served)


def scores_for(model, x):
    if isinstance(model, ComplementNB):
        return model.predict_log_proba(x)
    return model.decision_function(x)


def fit_candidates(train, pool, val):
    candidates = {}
    for data, algorithms in [
        (
            train,
            {
                "Complement NB": ComplementNB(alpha=0.3),
                "Logistic regression": LogisticRegression(C=5, max_iter=400),
                "Retail SVM": LinearSVC(
                    C=0.5, class_weight="balanced", dual=True, random_state=42
                ),
            },
        ),
        (
            pool,
            {
                "Multi-sector SVM": LinearSVC(
                    C=0.5, class_weight="balanced", dual=True, random_state=42
                )
            },
        ),
    ]:
        vec = features(min_df=5, max_df=0.98)
        x = vec.fit_transform(data.text)
        xv = vec.transform(val.text)
        for name, model in algorithms.items():
            model.fit(x, data.label)
            scores = scores_for(model, xv)
            assert list(model.classes_) == LABELS
            # Baselines retain native decisions. Tune only the SVM middle-class margin.
            grid = [0, 0.1, 0.2, 0.3, 0.4] if isinstance(model, LinearSVC) else [0]
            metrics = {}
            for offset in grid:
                pred = model.classes_[(scores + [0, offset, 0]).argmax(axis=1)]
                metrics[offset] = f1_score(val.label, pred, average="macro")
            best = max(metrics, key=metrics.get)
            if best:
                model.intercept_[1] += best
            print(name, metrics, flush=True)
            candidates[name] = (vec, model, metrics, best)
    return candidates


def run():
    OUT.mkdir(exist_ok=True)
    frame = source()
    df, audit = prepare(frame)
    train, val, test = split(df)
    pool = training_pool(frame, df, train)
    parts = {
        "retail": df,
        "train": train,
        "validation": val,
        "test": test,
        "augmented_train": pool,
    }
    result = {
        "audit": audit,
        "eda_train": explore(train),
        "labels": LABELS,
        "counts": {k: p.label.value_counts().to_dict() for k, p in parts.items()},
        "companies": {k: int(p.company.nunique()) for k, p in parts.items()},
    }
    print(result["counts"], result["companies"], flush=True)
    candidates = fit_candidates(train, pool, val)
    valid = {k: max(grid.values()) for k, (_, _, grid, _) in candidates.items()}
    winner = max(valid, key=valid.get)
    vec, model, _, _ = candidates[winner]
    # A global temperature affects the score but never changes class ordering.
    margins = scores_for(model, vec.transform(val.text))
    temperatures = [0.25, 0.35, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
    temp = min(
        temperatures,
        key=lambda t: log_loss(val.label, softmax(margins / t, axis=1), labels=LABELS),
    )
    result.update(
        selected=winner,
        validation_macro_f1=valid,
        temperature=temp,
        validation_grid={k: v[2] for k, v in candidates.items()},
        features={k: len(v[0].vocabulary_) for k, v in candidates.items()},
    )
    print("Selected", winner, temp, flush=True)
    results = {"Majority": evaluate(test.label, [train.label.mode()[0]] * len(test))}
    original = Sentiment(MODEL.with_name("apparel-baseline.npz"))
    old = [y for y, _ in original.predict(test.text)]
    # Abstentions count as mistakes. Keep them visible in the denominators.
    results["Apparel v1"] = evaluate(test.label, old)
    for name, (vec, model, _, _) in candidates.items():
        pred = model.predict(vec.transform(test.text))
        results[name] = evaluate(test.label, pred)
        if name == winner:
            result["unscored_test"] = export(vec, model, name, test, pred, temp)
            served = list(Sentiment().predict(test.text))
            predictions = np.array([label for label, _ in served])
            trusted = np.array(
                [
                    not review_reason(text, label, score)
                    for text, (label, score) in zip(test.text, served)
                ]
            )
            result["review_queue"] = {
                "flagged": int((~trusted).sum()),
                "kept": int(trusted.sum()),
                "correct_kept": int((trusted & (predictions == test.label)).sum()),
            }
            result["by_sector"] = {
                k: {"n": len(d), "accuracy": float((d.predicted == d.label).mean())}
                for k, d in test.assign(predicted=predictions).groupby("sector")
            }
            errors = test.assign(predicted=predictions, score=[s for _, s in served])
            errors[errors.label != predictions].to_csv(
                ROOT / "data" / "errors.csv", index_label="row"
            )
    result["test"] = results
    (OUT / "evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Test macro F1", results[winner]["macro avg"]["f1-score"], flush=True)
    from feedback.plots import plot

    plot(result, OUT)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
