"""Reload all V9 neural networks and verify their saved predictions."""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

PARAMS = ["k1", "B1", "k2", "B2", "kg", "CT", "Ap"]


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def difference(model, frame, prefix=""):
    inputs = np.column_stack([np.log10(frame.d43_um), frame["span"], frame.metal_feed_mol_L])
    output = np.asarray(model(inputs, training=False), dtype=np.float64)
    expected = frame[[prefix + p for p in PARAMS]].to_numpy()
    np.testing.assert_allclose(output, expected, rtol=0, atol=5e-5, equal_nan=False)
    return float(abs(output - expected).max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()
    import keras

    source = read(args.dataset).rename(columns={"span_para_2022": "span"})
    fields = ["set_id", "case", "d43_um", "span", "metal_feed_mol_L"]
    for seed in (2027, 2028, 2029):
        parent = args.runs / f"seed_{seed}"
        if not parent.is_dir():
            parent = args.runs
        for size in (2000, 4000):
            for stage in ("holdout", "refit"):
                folder = parent / f"sets_{size}_seed_{seed}" / stage
                model = keras.models.load_model(folder / "model.keras", compile=False)
                if model.input_shape[-1] != 3 or model.output_shape[-1] != 7:
                    raise ValueError("Unexpected model dimensions")
                ex = read(folder / "experimental_predictions.csv")
                if len(ex) != 6 or not ex.case.is_unique:
                    raise ValueError("Incomplete experimental series")
                delta = difference(model, ex)
                print(folder.relative_to(args.runs), "max_abs_delta_experiment", delta, end=" ")
                if stage == "holdout":
                    test = read(folder / "test_predictions.csv")
                    f = test.merge(source[fields], on=["set_id", "case"], validate="one_to_one")
                    if len(test) != 1800 or len(f) != 1800:
                        raise ValueError("Incomplete test set")
                    print("max_abs_delta_test", difference(model, f, "pred_"), end="")
                print(" OK")


if __name__ == "__main__":
    main()
