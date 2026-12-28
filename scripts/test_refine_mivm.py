"""Regression tests for the Group 3 refinement. No training or C++ compiler required."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import refine_mivm as r


class RefinementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.bounds = r.load_inputs()
        cls.archive = r.read_csv(r.ARCHIVE)

    def test_group_and_replicates(self):
        x = self.data
        self.assertEqual(list(x), list(r.SERIES))
        np.testing.assert_allclose([v[0] for v in x.values()], [.01, .02, .1, .2, 1, 2])
        np.testing.assert_allclose(x["P018"][1], [33.985, 1.4185])
        _, starts = r.fold_data(x, "all")
        np.testing.assert_allclose(starts["mean"], [25.48331801, 7.42000707, 13.50661993,
                                   2.91938138, -5.49601515, -.17432313, 3.30765736], atol=1e-8)

    def test_omitted_case_cannot_change_seeds_or_targets(self):
        originals = list(r.jobs(self.data, self.bounds, None))
        for c in r.SERIES:
            changed = dict(self.data)
            changed[c] = (99., np.zeros(2), np.full(7, 1000.))
            before = [j for j in originals if j[0] == c]
            after = [j for j in r.jobs(changed, self.bounds, None) if j[0] == c]
            self.assertEqual(len(before), 12)
            for a, b in zip(before, after, strict=True):
                self.assertEqual(a[:3], b[:3])
                self.assertNotEqual(a[0], a[2])
                for i in [3, 4, 5]:
                    np.testing.assert_array_equal(a[i], b[i])
                self.assertEqual(len(a[4]), 5)

    def test_wrong_measurements_and_duplicate_cases(self):
        for update in ({"case": "P007"}, {"d43_um": 1.}, {"span": .2}, {"k1": np.nan}):
            rows = r.read_csv(r.PREDICTIONS)
            rows[0].update(update)
            with TemporaryDirectory() as tmp:
                file = Path(tmp)/"bad.csv"
                r.write_csv(file, rows)
                with self.assertRaises(ValueError):
                    r.load_inputs(file)

    def test_archived_candidates_and_input_hashes(self):
        for p, digest in [(r.ARCHIVE, r.FROZEN_ENDPOINTS), (r.BOUNDS, r.FROZEN_BOUNDS),
                          (r.PREDICTIONS, r.FROZEN_PREDICTIONS)]:
            self.assertEqual(sha256(p.read_bytes()).hexdigest(), digest)
        table = r.checked_table(self.archive, self.data, self.bounds)
        self.assertEqual(len(table), 86)
        for items in (self.archive[:-1], self.archive + self.archive[:1],
                      [dict(self.archive[0], B2=5.1)] + self.archive[1:]):
            with self.assertRaises(ValueError):
                r.checked_table(items, self.data, self.bounds)

    @staticmethod
    def row(case):
        return dict(case=case, failure="", d43_um=10., d43_exp_um=20.,
                    span_para_2022=1.5, span_exp=1., metal_balance_relative_error="2e-15")

    def test_equal_weight_on_all_observations(self):
        a, b = self.row("P004"), self.row("P007")
        b.update(d43_um=20., span_para_2022=1.)
        s = r.metrics([a, b], ["P004", "P007"])
        for k in ("d43_mape_pct", "span_mape_pct", "joint_mape_pct"):
            self.assertAlmostEqual(s[k], 25.)
        self.assertAlmostEqual(s["log_rmse"], np.sqrt((np.log(.5)**2+np.log(1.5)**2)/4))

    def test_missing_failed_nonfinite_or_unbalanced(self):
        a, b = self.row("P004"), self.row("P007")
        for rows in ([a], [a, a], [a, dict(b, failure="timeout")], [a, dict(b, span_exp=np.nan)],
                     [a, dict(b, d43_um=0.)], [a, dict(b, metal_balance_relative_error="0.1")]):
            with self.assertRaises(ValueError):
                r.metrics(rows, ["P004", "P007"])

    def test_separate_ranking_and_mean_fallback(self):
        def row(method, ape, log, valid=True):
            return dict(start="sample", objective=method, joint_mape_pct=ape, log_rmse=log, valid=valid)
        base = row("mean", 20., .3)
        bad = row("relative", .1, .1, False)
        rel = row("relative", 17., .33)
        log = row("log", 21., .25)
        self.assertIs(r.select([base, rel, log, bad], "relative"), rel)
        self.assertIs(r.select([base, rel, log, bad], "log"), log)
        self.assertIs(r.select([base, bad], "relative"), base)
        with self.assertRaises(ValueError):
            r.select([bad], "relative")

    def test_preserve_old_results(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out/"original").write_text("unchanged")
            with self.assertRaises(ValueError):
                r.run(SimpleNamespace(predictions=r.PREDICTIONS, output=out, refit=False))
            self.assertEqual((out/"original").read_text(), "unchanged")

    def test_python_pbm_reference_case(self):
        table = r.checked_table(self.archive, self.data, self.bounds)
        x = table["all", "relative", "P004"]
        row = r.run_case(("check", r.coefficients(x), r.get_experiments()["P004"], r.TOL))
        self.assertFalse(row["failure"], row["failure"])
        np.testing.assert_allclose([row["d43_um"], row["span_para_2022"]], [17.2263, 1.1254],
                                   rtol=2e-4)
        self.assertLess(float(row["metal_balance_relative_error"]), 1.e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
