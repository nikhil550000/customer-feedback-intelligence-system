"""Check a fixed sample of short reviews. This is an illustrative audit."""

import pandas as pd

from feedback.categories import topics
from feedback.dataset import source
from feedback.sentiment import ROOT

if __name__ == "__main__":
    labels = pd.read_csv(ROOT / "tests" / "category_labels.csv", index_col="row")
    decisions = source().loc[labels.index, "review"].map(topics)
    labels["predicted"] = decisions.map(lambda matches: next(iter(matches)))
    labels["match"] = labels.expected == labels.predicted
    labels["topic_covered"] = [
        expected in matches for expected, matches in zip(labels.expected, decisions)
    ]
    labels.to_csv(ROOT / "results" / "categories.csv")
    print(labels[["match", "topic_covered"]].sum(), "out of", len(labels))
