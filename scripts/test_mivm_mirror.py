"""Small checks for the group split, transformations and saved Keras model."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import train_mivm_mirror as m


class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bounds = m.read_bounds(m.BOUNDS)
        cls.df, cls.x, cls.y = m.read_data(m.PILOT, cls.bounds)

    def test_features_and_targets(self):
        n = len(self.df)
        self.assertEqual(self.x.shape, (n, 3))
        self.assertEqual(self.y.shape, (n, 7))
        self.assertEqual(n, 6*self.df.set_id.nunique())
        np.testing.assert_allclose(10**self.x[:, 0], self.df.d43_um)
        np.testing.assert_allclose(self.x[:, 1], self.df.span)
        np.testing.assert_allclose(self.x[:, 2], self.df.metal_feed_mol_L)
        np.testing.assert_allclose(self.y, self.df[m.PARAMS])
        self.assertEqual(m.PARAMS, ["k1", "B1", "k2", "B2", "kg", "CT", "Ap"])

    def test_splits(self):
        groups = self.df.set_id.values
        seen = np.zeros(len(groups))
        for tr, val, test in m.partitions(groups, 2026):
            self.assertEqual(tr.sum()+val.sum()+test.sum(), len(groups))
            for group in np.unique(groups):
                self.assertEqual(sum(mask[groups == group].all() for mask in (tr, val, test)), 1)
            seen += test
        np.testing.assert_array_equal(seen, np.ones_like(seen))

    def test_bad_rows(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)/"bad.csv"
            df = pd.read_csv(m.PILOT)
            for column, value in [("d43_um", 0), ("span_para_2022", -1),
                                  ("kg", -5.8), ("metal_feed_mol_L", .2),
                                  ("metal_balance_relative_error", .1)]:
                bad = df.copy()
                bad.loc[0, column] = value
                bad.to_csv(path, index=False)
                with self.assertRaises(ValueError):
                    m.read_data(path, self.bounds)
            df.iloc[:-1].to_csv(path, index=False)
            with self.assertRaises(ValueError):
                m.read_data(path, self.bounds)

    def test_group3_measurements(self):
        ex = m.experimental_rows()
        self.assertEqual(tuple(ex.case), m.SERIES)
        p018 = ex.set_index("case").loc["P018"]
        self.assertAlmostEqual(p018.d43_um, 33.985)
        self.assertAlmostEqual(p018.span, 1.4185)
        # Experimental coverage is a diagnostic, not an invariant of the code.
        self.assertEqual(len(ex), 6)

    def test_legacy_rejected(self):
        with self.assertRaisesRegex(ValueError, "legacy"):
            m.read_data(m.ROOT/"data/mivm_group3_pilot_v3.csv", self.bounds)

    def test_export_and_scaling(self):
        import keras
        tr, val, test = next(m.partitions(self.df.set_id.values, 2026))
        net, _ = m.train(self.x, self.y, tr, val, 2026, 2, 1)
        core = net.get_layer("inverse_map")
        self.assertEqual([layer.units for layer in core.layers], [*m.HIDDEN, 7])
        lo, width = m.scaling(self.x[tr])
        base, dy = m.scaling(self.y[tr])
        expected = core((self.x[test]-lo)/width, training=False).numpy()*dy+base
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)/"test.keras"
            net.save(path)
            restored = keras.models.load_model(path, compile=False)
            actual = restored(self.x[test], training=False).numpy()
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
