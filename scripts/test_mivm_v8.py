"""Group 3 validation checks. No compiler, new training or GPU required."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from check_mivm_span_v8 import volume_quantiles
import mivm_mixing as m
import validate_mivm_v8 as v
from run_mivm_pilot import outlet_metrics, span_para_from_moments


class MixingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.bounds = v.load_inputs()
        cls.rows = v.read_csv(v.ENDPOINTS)
        cls.best = v.selected(cls.rows, cls.data, cls.bounds)

    def test_exact_frozen_inputs(self):
        for path, digest in [(v.ENDPOINTS, v.FROZEN), (v.ARCHIVE, v.FROZEN_ENDPOINTS),
                             (v.BOUNDS, v.FROZEN_BOUNDS), (v.PREDICTIONS, v.FROZEN_PREDICTIONS)]:
            v.check_source(path, digest)
        self.assertEqual(v.model_fingerprint(), v.V6_MODEL)
        self.assertEqual(len(self.rows), 410)
        self.assertEqual(len(self.best), 146)
        self.assertEqual(len(v.PAIRS), 15)

    def test_excluded_cases_never_reach_prior_seed_or_targets(self):
        for omit in (*v.SERIES, *v.PAIRS):
            subset = {c: self.data[c] for c in v.SERIES if c not in m.omitted_cases(omit)}
            for start in ("mean", "low", "high"):
                got = m.training_inputs(subset, omit, start)
                expected = m.training_inputs(self.data, omit, start)
                for a, b in zip(got, expected, strict=True):
                    np.testing.assert_array_equal(a, b)
                self.assertEqual(len(got[2]), len(subset))
        for bad in ("P004+P004", "P007+P004", "foo", "all+P004", "P004+P007+P011"):
            with self.assertRaises(ValueError):
                m.omitted_cases(bad)

    def test_penalty_uses_normalized_distance(self):
        y = np.array([[10., 2.], [8., 1.]])
        x = self.bounds[:, 0]
        widths = np.ptp(self.bounds, axis=1)
        r = m.objective(y*2, y, x + .25*widths, x, widths, "log", 4)
        np.testing.assert_allclose(r, [np.log(2)]*4 + [.5]*7)
        with self.assertRaises(ValueError):
            m.objective(y*0, y, x, x, widths, "log", 1)

    def test_rate_factors_and_unmixed_phase(self):
        for spread in (0., .5, .6):
            self.assertAlmostEqual(np.mean(m.factors(spread)), 1.)
        self.assertLess(m.unmixed_fraction(.4), 1e-3)
        self.assertGreater(m.unmixed_fraction(.2), .03)
        for bad in (1., -.01, np.nan):
            with self.assertRaises(ValueError):
                m.factors(bad)

    def test_moments_are_pooled_before_ratios(self):
        # Same particle number but different solid volumes.
        a = 1e12*(1.e-6)**np.arange(6)
        b = 1e12*(2.e-6)**np.arange(6)
        pooled = (a+b)/2
        d, s = m.pooled_metrics([a, b])
        self.assertAlmostEqual(d, 17/9)
        self.assertAlmostEqual(s, span_para_from_moments(pooled))
        self.assertGreater(s, 0)
        np.testing.assert_allclose(m.pooled_metrics([pooled, pooled]),
                                   [outlet_metrics(pooled)[0], s])
        with self.assertRaises(ValueError):
            m.pooled_metrics([a, b*np.nan])

    def test_mixture_has_same_span_for_identical_trajectories(self):
        order = np.arange(6)
        moments = 1e11 * (3e-6)**order * np.exp(.5*(.4*order)**2)
        b = dict(volume_share=.5, **{f"m{j}": v for j, v in enumerate(moments)})
        lo, med, hi = volume_quantiles([b, b])
        self.assertAlmostEqual((hi-lo)/med, span_para_from_moments(moments))
        self.assertAlmostEqual(med, 3*np.exp(3*.4**2))
        with self.assertRaises(ValueError):
            volume_quantiles([b])

    def test_malformed_incomplete_duplicate_or_unconverged_fit(self):
        for rows in (self.rows[:-1], self.rows + self.rows[:1],
                     [dict(self.rows[0], k2=99), *self.rows[1:]],
                     [dict(self.rows[0], penalty=42), *self.rows[1:]],
                     [dict(r, stop_code=0) for r in self.rows]):
            with self.assertRaises(ValueError):
                v.selected(rows, self.data, self.bounds)

    def test_nested_choice_sees_only_pairs_without_the_outer_case(self):
        for outer in v.SERIES:
            index = {}
            for i, method in enumerate(v.GRID):
                for case in v.SERIES:
                    if case == outer:
                        continue
                    key = method, v.pair_id(case, outer), case
                    index[key] = dict(case=case, failure="", d43_um=10.+i, d43_exp_um=10.,
                                      span_para_2022=1., span_exp=1., metal_balance_relative_error=0.)
            winner, ranking = v.pick(index, outer)
            self.assertEqual(winner, next(iter(v.GRID)))
            self.assertEqual(sum(r["selected"] for r in ranking), 1)
            self.assertEqual({r["n"] for r in ranking}, {5})
            with self.assertRaises(KeyError):
                v.pick({}, outer)

    def test_inner_failure_excludes_recipe_instead_of_dropping_a_case(self):
        outer = "P018"
        index = {}
        for i, method in enumerate(v.GRID):
            for c in v.SERIES:
                if c != outer:
                    index[method, v.pair_id(outer, c), c] = dict(
                        case=c, failure="limit" if i == 0 and c == "P021" else "",
                        d43_um=10.+i, d43_exp_um=10., span_para_2022=1., span_exp=1.,
                        metal_balance_relative_error=0.)
        winner, ranking = v.pick(index, outer)
        self.assertEqual(winner, list(v.GRID)[1])
        self.assertEqual(ranking[0]["failed_cases"], "P021")
        self.assertEqual(ranking[0]["joint_mape_pct"], "")
        self.assertEqual(ranking[0]["n"], 4)

    def test_inner_retry_keeps_track_of_both_failed_attempts(self):
        x = self.data["P004"][2]
        task = ("s00_r1", "P018+P021", 0., x, v.get_experiments()["P021"], v.TOL)
        with patch.object(v, "python_case", side_effect=RuntimeError("P021 exceeded 12000 PBM evaluations")) as fn:
            failed, branches = v.inner_case(task)
            self.assertEqual([a.args[0][-1] for a in fn.call_args_list], [v.TOL, v.STRICT])
        self.assertEqual(branches, [])
        self.assertEqual(failed["attempts"], 2)
        self.assertTrue(failed["failure"])
        with patch.object(v, "python_case", side_effect=RuntimeError("unexpected error")):
            with self.assertRaises(RuntimeError):
                v.inner_case(task)

    def test_coverage_and_no_dropped_errors(self):
        vectors = v.all_vectors(self.data, self.bounds, self.best)
        outer = list(v.requests(vectors, (*v.REFERENCES, *v.MODELS), v.FOLDS, v.TOL))
        inner = list(v.requests(vectors, v.GRID, v.PAIRS, v.TOL))
        self.assertEqual(len(outer), 144)
        self.assertEqual(len(inner), 180)
        for _, omit, _, _, row, _ in inner:
            self.assertIn(row[1], m.omitted_cases(omit))
        r = dict(method="s60_r4", omitted="all", case="P021", d43_um=100., span_para_2022=2.)
        for bad in ([dict(r, d43_um=102.)], [dict(r, span_para_2022=np.nan)], []):
            with self.assertRaises(ValueError):
                v.numerical_check([r], bad)

    def test_high_feed_replay_and_mass_balance(self):
        x = v.vector(self.best["s60_r4", "all"], self.bounds)
        out, parts = m.python_case(("s60_r4", "all", .6, x, v.get_experiments()["P021"], v.TOL))
        self.assertEqual(len(parts), 2)
        self.assertLess(out["metal_balance_relative_error"], 1e-5)
        self.assertAlmostEqual(out["d43_um"], 100.0957, delta=.06)
        self.assertAlmostEqual(out["span_para_2022"], 2.33393, delta=.002)
        self.assertGreater(out["span_para_2022"], max(b["span_para_2022"] for b in parts))

    def test_output_is_protected(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out/"example.txt").write_text("unchanged")
            with self.assertRaises(ValueError):
                v.run(SimpleNamespace(output=out, workers=1))
            self.assertEqual((out/"example.txt").read_text(), "unchanged")


if __name__ == "__main__":
    unittest.main(verbosity=2)
