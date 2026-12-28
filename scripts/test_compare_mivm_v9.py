"""Checks for the Group 3 paired study, without TensorFlow or PBM solves."""
import unittest

import pandas as pd

from compare_mivm_v9 import SEEDS, mean_metrics, summarize_cases


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        # Opposite residuals cancel in the mean diameter but not in MAPE.
        self.data = pd.DataFrame([
            dict(case="P004", sets=4000, seed=seed, candidate="mean",
                 d43_exp_um=10, d43_um=10 + i, span_exp=1, span_para_2022=1.2,
                 d43_error_pct=10*i, span_error_pct=20)
            for i, seed in zip((-1, 0, 1), SEEDS)
        ])
        self.ex = {"P004": [None] * 8 + [0.01]}

    def test_errors_are_averaged_after_taking_absolute_values(self):
        table = summarize_cases(self.data, self.ex)
        row = table.loc[("P004", 4000, "mean")]
        self.assertEqual(row.d43_um, 10)
        self.assertAlmostEqual(row.diam_ape_pct, 20/3)
        self.assertAlmostEqual(row.joint_ape_pct, (20/3 + 20) / 2)
        self.assertAlmostEqual(row.joint_ape_pct, mean_metrics(self.data)["joint_mape_pct"])

    def test_reject_duplicate_and_unpaired_predictions(self):
        for frame in (self.data.iloc[:2], self.data.iloc[[0, 0, 1]]):
            with self.assertRaises(ValueError):
                summarize_cases(frame, self.ex)


if __name__ == "__main__":
    unittest.main()
