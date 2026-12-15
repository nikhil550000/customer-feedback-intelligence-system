"""Verify the reported GPU comparison without requiring a GPU or model weights."""

import json
import unittest
from statistics import mean

from feedback.sentiment import LABELS, ROOT


class ComparisonTests(unittest.TestCase):
    model = "distilroberta"

    @classmethod
    def setUpClass(cls):
        results = ROOT / "results"
        cls.run_report = json.loads((results / f"{cls.model}.json").read_text())
        cls.original = json.loads((results / "evaluation.json").read_text())

    def test_same_baseline_and_class_counts(self):
        report = self.run_report
        self.assertEqual(report["labels"], LABELS)
        self.assertEqual(report["evaluation_partition"], "retail test")
        self.assertEqual(report["rows"], sum(self.original["counts"]["test"].values()))
        self.assertEqual(
            report["svm"]["matrix"],
            self.original["test"][self.original["selected"]]["matrix"],
        )
        for name in ("svm", "transformer"):
            scores = report[name]
            matrix = scores["matrix"]
            self.assertEqual(
                [sum(row) for row in matrix],
                [self.original["counts"]["test"][label] for label in LABELS],
            )
            f1s = []
            for i, label in enumerate(LABELS):
                tp = matrix[i][i]
                actual = sum(matrix[i])
                predicted = sum(row[i] for row in matrix)
                f1s.append(2 * tp / (actual + predicted))
                self.assertAlmostEqual(scores[label]["precision"], tp / predicted)
                self.assertAlmostEqual(scores[label]["recall"], tp / actual)
                self.assertAlmostEqual(scores[label]["f1-score"], f1s[-1])
            self.assertAlmostEqual(scores["macro avg"]["f1-score"], mean(f1s))

    def test_paired_counts_match_accuracy(self):
        report = self.run_report
        paired = report["paired"]
        correct = {}
        for name in ("transformer", "svm"):
            scores = report[name]
            correct[name] = sum(row[i] for i, row in enumerate(scores["matrix"]))
            self.assertAlmostEqual(scores["accuracy"], correct[name] / report["rows"])
        self.assertEqual(
            correct["transformer"] - correct["svm"],
            paired["transformer_only_correct"] - paired["svm_only_correct"],
        )

    def test_best_epoch_selected_on_validation(self):
        best = max(
            self.run_report["history"], key=lambda r: (r["macro_f1"], r["accuracy"])
        )
        for key in ("epoch", "neutral_offset"):
            self.assertEqual(self.run_report["selected"][key], best[key])


class DebertaTests(ComparisonTests):
    model = "deberta"

    def test_paired_replay_matches_both_runs(self):
        results = ROOT / "results"
        paired = json.loads((results / "paired.json").read_text())
        first = json.loads((results / "distilroberta.json").read_text())
        second = self.run_report
        for key in (
            "seed",
            "train_rows",
            "validation_rows",
            "batch_size",
            "fingerprint",
        ):
            self.assertEqual(first[key], second[key])
        self.assertEqual(
            first["selected"]["max_length"], second["selected"]["max_length"]
        )
        self.assertEqual(paired["rows"], first["rows"])
        self.assertEqual(paired["companies"], 127)
        only = 0
        for matrix, report, name in zip(
            paired["matrices"],
            (first, second),
            ("distilroberta", "deberta"),
            strict=True,
        ):
            self.assertEqual(matrix, report["transformer"]["matrix"])
            correct = sum(row[i] for i, row in enumerate(matrix))
            wins = paired[f"{name}_only_correct"]
            self.assertEqual(correct, paired["both_correct"] + wins)
            only += wins
        self.assertEqual(
            only + paired["both_correct"] + paired["both_wrong"], paired["rows"]
        )
        self.assertLessEqual(only, paired["different_predictions"])
        self.assertLessEqual(
            paired["different_predictions"], only + paired["both_wrong"]
        )
