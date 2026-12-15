"""Compare routing decisions to a small, deliberately mixed-topic audit set."""

import pandas as pd

from feedback.categories import categorize
from feedback.sentiment import ROOT
from train import source

if __name__ == "__main__":
    labels = pd.read_csv(ROOT / "tests" / "category_labels.csv", index_col="row")
    reviews = source().loc[labels.index, "Review Text"]
    labels["predicted"] = reviews.map(lambda text: categorize(text)[0])
    labels["match"] = labels.expected == labels.predicted
    labels.to_csv(ROOT / "results" / "categories.csv")
    print(f"{labels.match.sum()} of {len(labels)} category checks matched.")
    print(labels.loc[~labels.match, ["expected", "predicted"]])
