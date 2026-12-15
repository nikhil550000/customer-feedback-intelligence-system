import json
import unittest

import pandas as pd

from feedback.dataset import prepare, split, training_pool
from feedback.sentiment import ROOT, Sentiment, features


class TrainingTests(unittest.TestCase):
    def test_cleaning_labels_and_conflicts(self):
        frame = pd.DataFrame(
            {
                "review": [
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
                "stars": [5, 5, 2, 1, 5, 3, 2, 3, 2, 1, 4, 9],
                "company": "example.org",
                "category": "Home & Garden",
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

    def test_company_split(self):
        frame = pd.DataFrame(
            {
                "key": range(300),
                "label": ["A", "B", "C"] * 100,
                "company": [i // 3 for i in range(300)],
            }
        )
        parts = split(frame)
        self.assertEqual([len(x) for x in parts], [192, 48, 60])
        self.assertEqual(pd.concat(parts).key.nunique(), 300)
        self.assertTrue(all(x.label.nunique() == 3 for x in parts))
        self.assertEqual(sum(part.company.nunique() for part in parts), 100)

    def test_no_held_out_company_or_text_in_expansion(self):
        raw = pd.DataFrame(
            {
                "review": ["Hello", "Hello!", "Bad", "Unique"],
                "stars": [5, 5, 1, 4],
                "company": ["example.com", "other", "www.example.com", "another"],
                "category": ["Home & Garden", "Utilities", "Utilities", "Utilities"],
            }
        )
        retail, _ = prepare(raw)
        pool = training_pool(raw, retail, retail.iloc[:0])
        self.assertEqual(pool.text.tolist(), ["unique"])

    def test_remove_obvious_rating_and_contact_shortcuts(self):
        analyze = features().build_analyzer()
        self.assertEqual(
            analyze("Nice! Five stars 5/5 1-star a@b.org https://example.com"), ["nice"]
        )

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
                [
                    sum(row) + n
                    for row, n in zip(model["matrix"], model["abstentions_by_class"])
                ],
                [report["counts"]["test"][label] for label in report["labels"]],
            )
