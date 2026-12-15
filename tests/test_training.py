import json
import unittest

import pandas as pd

from feedback.sentiment import ROOT, Sentiment, features
from train import prepare, split


class TrainingTests(unittest.TestCase):
    def test_cleaning_labels_and_conflicts(self):
        frame = pd.DataFrame(
            {
                "Review Text": [
                    " Love! ",
                    "love",
                    None,
                    "",
                    "!!!",
                    "fine",
                    "Fine?",
                    "Okay",
                    "poor",
                    "broken",
                    "Great",
                    "Bad data",
                ],
                "Rating": [5, 5, 2, 1, 5, 3, 2, 3, 2, 1, 4, 9],
            }
        )
        df, audit = prepare(frame)
        self.assertEqual(audit["invalid_rating"], 1)
        self.assertEqual(audit["conflicting_rows_removed"], 2)
        self.assertEqual(audit["same_rating_copies_removed"], 1)
        self.assertEqual(
            df.label.tolist(),
            ["Positive", "Neutral", "Negative", "Negative", "Positive"],
        )

    def test_stratified_split(self):
        frame = pd.DataFrame({"key": range(300), "label": ["A", "B", "C"] * 100})
        parts = split(frame)
        self.assertEqual([len(x) for x in parts], [192, 48, 60])
        self.assertEqual(pd.concat(parts).key.nunique(), 300)
        self.assertTrue(all(x.label.nunique() == 3 for x in parts))

    def test_feature_pipeline(self):
        vec = features().fit(["Not good", "Wasn’t awful"])
        before = dict(vec.vocabulary_)
        vec.transform(["unseen token"])
        self.assertEqual(before, vec.vocabulary_)
        self.assertIn("not good", before)
        self.assertIn("wasn't", before)

    def test_report_matches_bundle(self):
        report = json.loads((ROOT / "results/evaluation.json").read_text())
        scores = report["validation_macro_f1"]
        self.assertEqual(report["selected"], max(scores, key=scores.get))
        self.assertEqual(Sentiment().name, report["selected"])
        self.assertEqual(report["unscored_test"], 0)
        for model in report["test"].values():
            self.assertEqual(
                [sum(row) for row in model["matrix"]],
                [report["counts"]["test"][label] for label in report["labels"]],
            )
