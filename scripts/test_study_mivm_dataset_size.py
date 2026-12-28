import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from study_mivm_dataset_size import REFERENCE, SPLITS, digest, read_splits, stage_masks, test_kinetics_digest
from train_mivm_mirror import SERIES, BOUNDS, read_bounds
from generate_mivm_dataset import sample


class DatasetSizeTests(unittest.TestCase):
    def setUp(self):
        self.ids = np.repeat(np.arange(1, 21), len(SERIES))
        self.split = pd.Series(["train"]*8+["validation"]*2+["test"]*2,
                               index=np.arange(1,13), name="role")

    def test_fixed_held_out_and_nested_train(self):
        a,b = list(stage_masks(self.ids, self.split, [12,20]))
        _,_,tr1,v1,t1 = a
        _,inc2,tr2,v2,t2 = b
        self.assertTrue(np.all(v1==v2) and np.all(t1==t2))
        self.assertTrue(np.all(tr2[tr1]))
        self.assertFalse(np.any(tr2 & (v2|t2)))
        self.assertTrue(np.all(inc2))
        self.assertEqual(list(map(lambda x: x.sum()//len(SERIES), [tr1,tr2,v2,t2])),
                         [8,16,2,2])

    def test_bad_sizes_and_bad_ids(self):
        for sizes in ([11,20], [12,21], [12,12], [20,12]):
            with self.assertRaises(ValueError):
                list(stage_masks(self.ids, self.split, sizes))
        with self.assertRaises(ValueError):
            list(stage_masks(self.ids+1, self.split, [12,20]))

    def test_incomplete_group(self):
        with self.assertRaises(ValueError):
            list(stage_masks(self.ids[:-1], self.split, [12,20]))

    def test_archived_split(self):
        ref = json.loads(REFERENCE.read_text())
        self.assertEqual(digest(SPLITS), ref["splits_sha256"])
        actual = read_splits(SPLITS)
        self.assertEqual({r:int(actual.eq(r).sum()) for r in ("train","validation","test")},
                         ref["split"])

    def test_archived_test_vectors_from_original_seed(self):
        ref = json.loads(REFERENCE.read_text())
        split = read_splits(SPLITS)
        rows = [dict(set_id=i, **sample(418, int(i), read_bounds(BOUNDS)))
                for i in split.index[split.eq("test")]]
        self.assertEqual(test_kinetics_digest(pd.DataFrame(rows), split),
                         ref["test_kinetics_sha256"])
        bad = pd.DataFrame(rows)
        bad.loc[0,"k1"] += .001
        self.assertNotEqual(test_kinetics_digest(bad, split), ref["test_kinetics_sha256"])

    def test_split_rejects_duplicate(self):
        with tempfile.TemporaryDirectory() as work:
            p = Path(work)/"bad.csv"
            p.write_text("set_id,role\n1,train\n1,test\n2,validation\n")
            with self.assertRaises(ValueError):
                read_splits(p)


if __name__ == "__main__":
    unittest.main()
