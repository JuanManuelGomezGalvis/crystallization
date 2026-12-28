"""Tests for grouped Hyperband workflow, leakage safeguards and model export."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from tune_mivm_mirror import (
    BASELINE, BOUNDS, PILOT, PARAMS, error_metrics, fit_candidate,
    group_split, init_output, read_bounds, read_data, save_verified,
    scaled_data, setup_scales, top_candidates,
)


class TunerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bounds = read_bounds(BOUNDS)
        cls.frame, cls.x, cls.y = read_data(PILOT, cls.bounds)
        cls.ids = cls.frame.set_id.to_numpy()
        cls.masks = group_split(cls.ids, 2026)

    def test_split_is_grouped_and_repeatable(self):
        tr, val, test = self.masks
        self.assertEqual(int(tr.sum()+val.sum()+test.sum()), len(self.ids))
        np.testing.assert_array_equal(tr.astype(int)+val+test, np.ones(len(self.ids)))
        for group in np.unique(self.ids):
            self.assertEqual(sum(m[self.ids == group].all() for m in self.masks), 1)
        for a,b in zip(self.masks, group_split(self.ids, 2026)):
            np.testing.assert_array_equal(a,b)
        masks = group_split(np.repeat(np.arange(2000),6), 2026)
        self.assertEqual([int(m.sum()/6) for m in masks], [1400,300,300])
        with self.assertRaises(ValueError):
            group_split(np.arange(11),2026)

    def test_scaling_ignores_validation_and_test(self):
        tr, val, test = self.masks
        x,y = self.x.copy(),self.y.copy()
        scales = setup_scales(x,y,tr)
        x[~tr] += 1000
        y[~tr] -= 2000
        for a,b in zip(scales, setup_scales(x,y,tr)):
            np.testing.assert_array_equal(a,b)
        xx,yy = scaled_data(self.x,self.y,scales)
        np.testing.assert_allclose(xx[tr].min(0),0,atol=1e-6)
        np.testing.assert_allclose(yy[tr].max(0),1,atol=1e-6)

    def test_error_metric_in_coordinate_ranges(self):
        actual = np.zeros((2,len(PARAMS)))
        widths = np.ptp(self.bounds, axis=1)
        mae, percent = error_metrics(actual, actual+.2*widths, self.bounds)
        np.testing.assert_allclose(percent,20.)
        np.testing.assert_allclose(mae,.2*widths)

    def test_resume_rejects_mismatched_hash(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)/"run"
            cfg = {"dataset_sha256":"a"}
            args = SimpleNamespace(output=out,resume=False)
            init_output(args,cfg)
            with self.assertRaises(ValueError):
                init_output(args,cfg)
            args.resume=True
            init_output(args,cfg)
            with self.assertRaises(ValueError):
                init_output(args,{"dataset_sha256":"b"})
            (out/"summary.json").write_text("{}")
            with self.assertRaises(ValueError):
                init_output(args,cfg)

    def test_only_unique_finite_completed_trials(self):
        def trial(tid, score, status, units):
            values=dict(BASELINE,units_1=units)
            return SimpleNamespace(trial_id=tid,score=score,status=status,
                                   hyperparameters=SimpleNamespace(values=values))
        trials=[trial("a",.1,"COMPLETED",32), trial("b",.2,"COMPLETED",32),
                trial("c",.3,"FAILED",16), trial("d",.4,"COMPLETED",64)]
        oracle=SimpleNamespace(trials=trials,get_best_trials=lambda n:trials)
        picked=top_candidates(SimpleNamespace(oracle=oracle),2)
        self.assertEqual([t[1] for t in picked],["a","d"])

    def test_portable_export_and_shapes(self):
        tr,val,test = self.masks
        hp = {**BASELINE, **{f"units_{i}":16 for i in range(1,7)}}
        model,hist = fit_candidate(hp,self.x,self.y,tr,val,2026,2,1)
        self.assertIn("val_loss",hist)
        pred = model(self.x[test],training=False).numpy()
        self.assertEqual(pred.shape, (test.sum(),len(PARAMS)))
        self.assertTrue(np.isfinite(pred).all())
        with TemporaryDirectory() as tmp:
            restored=save_verified(model,Path(tmp)/"test.keras",self.x[test])
            np.testing.assert_allclose(restored(self.x[test],training=False),pred,rtol=1e-5,atol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
