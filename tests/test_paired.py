import unittest

from compare_encoders import compare


class PairedTests(unittest.TestCase):
    def test_same_predictions_have_no_difference(self):
        result = compare([0, 1, 2, 2], [0, 1, 2, 0], [0, 1, 2, 0], ["a", "a", "b", "c"])
        self.assertEqual(result["different_predictions"], 0)
        self.assertEqual(result["both_correct"], 3)
        self.assertEqual(result["both_wrong"], 1)
        for name, interval in result["bootstrap"].items():
            if name.endswith("_95"):
                self.assertEqual(interval, [0, 0])

    def test_resampling_groups_whole_companies(self):
        # Each company contributes one win to each model. The difference is
        # always zero when entire companies are resampled together.
        r = compare([0, 1, 0, 1], [0, 2, 2, 1], [2, 1, 0, 2], ["a", "a", "b", "b"])
        self.assertEqual(r["companies"], 2)
        self.assertEqual(r["deberta_only_correct"], 2)
        self.assertEqual(r["distilroberta_only_correct"], 2)
        self.assertEqual(
            r["bootstrap"]["deberta_minus_distilroberta_accuracy_95"], [0, 0]
        )

    def test_win_counts_and_interval_direction(self):
        r = compare([0, 1, 2, 0], [1, 0, 2, 2], [0, 1, 2, 0], ["a", "a", "a", "a"])
        self.assertEqual(r["deberta_only_correct"], 3)
        self.assertEqual(r["distilroberta_only_correct"], 0)
        self.assertEqual(r["matrices"][1], [[2, 0, 0], [0, 1, 0], [0, 0, 1]])
        self.assertEqual(
            r["bootstrap"]["deberta_minus_distilroberta_accuracy_95"], [0.75, 0.75]
        )
