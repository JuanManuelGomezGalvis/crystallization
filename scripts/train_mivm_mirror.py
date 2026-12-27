"""Group 3 NMC811 inverse model. Run from the repository root with Python."""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import numpy as np
import pandas as pd

from generate_mivm_dataset import PARAMETERS, read_bounds
from run_mivm_pilot import ROOT, SERIES, get_experiments
from validate_mivm_search import observed, run_case

PILOT = ROOT / "data/mivm_group3_pilot_v5.csv"
BOUNDS = Path(__file__).with_name("mivm_focused_bounds.yml")
FEATURES = ["log10_d43_um", "span", "metal_feed_mol_L"]
HIDDEN = (176, 240, 64, 64, 64, 64)
PARAMS = list(PARAMETERS)
BATCH_SIZE = 60
N_FOLDS = 6


def experimental_rows():
    raw = get_experiments()
    rows = []
    for case in SERIES:
        row = raw[case]
        if float(row[5]) != 70 or float(row[7]) != 121 or row[12] != "1:0.5":
            raise ValueError(f"{case} is outside the Group 3 series")
        rows.append((case, float(row[8]), observed(row[13]), observed(row[14])))
    return pd.DataFrame(rows, columns=["case", "metal_feed_mol_L", "d43_um", "span"])


def features(frame):
    values = frame[["d43_um", "span", "metal_feed_mol_L"]].to_numpy(dtype=float, copy=True)
    if not np.all(np.isfinite(values)) or (values[:, [0, 2]] <= 0).any() or (values[:, 1] < 0).any():
        raise ValueError("Invalid diameter, span or metal feed")
    values[:, 0] = np.log10(values[:, 0])
    return values


def read_data(path, bounds):
    frame = pd.read_csv(path, float_precision="round_trip")
    if "span_para_2022" not in frame or "span" in frame:
        raise ValueError("Use a regenerated dataset with span_para_2022; legacy spans are incompatible")
    frame = frame.rename(columns={"span_para_2022": "span"})
    moment_cols = [f"m{i}" for i in range(6)]
    if not set(moment_cols) <= set(frame):
        raise ValueError("Dataset must retain the six outlet moments")
    moments = frame[moment_cols].to_numpy(dtype=float)
    if not np.isfinite(moments).all() or (moments <= 0).any():
        raise ValueError("Invalid outlet moments")
    lm = np.log(moments)
    variance = .5*(lm[:, 4]-lm[:, 3]-(lm[:, 3]-lm[:, 0])/3)
    if (variance < -1e-10).any():
        raise ValueError("Negative Para lognormal variance")
    from statistics import NormalDist
    expected_span = 2*np.sinh(NormalDist().inv_cdf(.9)*np.sqrt(np.maximum(0., variance)))
    expected_d = moments[:, 4]/moments[:, 3]*1e6
    if not np.allclose(expected_span, frame.span, rtol=1e-10, atol=5.1e-8) or not np.allclose(expected_d, frame.d43_um, rtol=1e-10, atol=5.1e-8):
        raise ValueError("Diameter/span does not match stored moments")
    if frame[["set_id", "case"]].isna().any().any() or frame.duplicated(["set_id", "case"]).any():
        raise ValueError("Missing or repeated set/case identifier")
    if set(frame.case) != set(SERIES) or not frame.groupby("set_id").size().eq(len(SERIES)).all():
        raise ValueError("Each kinetic set must contain all six Group 3 conditions")
    target = experimental_rows().set_index("case")
    if not np.allclose(frame.metal_feed_mol_L, frame.case.map(target.metal_feed_mol_L),
                       rtol=0, atol=1e-10) or not np.allclose(frame.t_out_s, .121, rtol=0, atol=1e-10):
        raise ValueError("Wrong concentration or residence time")
    balance = frame.metal_balance_relative_error.to_numpy()
    if not (np.isfinite(balance) & (balance >= 0) & (balance <= 1e-5)).all():
        raise ValueError("Failed metal balance")
    if frame.groupby("set_id")[PARAMS].nunique().ne(1).any().any():
        raise ValueError("Inconsistent kinetic parameters within a set")
    if frame.drop_duplicates("set_id").duplicated(PARAMS).any():
        raise ValueError("A kinetic vector is repeated under different set IDs")
    frame = frame.sort_values(["set_id", "metal_feed_mol_L"]).reset_index(drop=True)
    y = frame[PARAMS].to_numpy(dtype=float)
    if not np.isfinite(y).all() or (y < bounds[:, 0]).any() or (y > bounds[:, 1]).any():
        raise ValueError("Invalid parameters or incompatible --bounds")
    if not ((frame.k1 > frame.k2) & (frame.B1 > frame.B2)).all():
        raise ValueError("Invalid nucleation ordering")
    return frame, features(frame), y


def partitions(ids, seed):
    """Test every kinetic set once. Rotate a separate validation block for early stopping."""
    groups = np.unique(ids)
    if len(groups) < N_FOLDS:
        raise ValueError("At least six independent kinetic sets are required")
    blocks = np.array_split(np.random.default_rng(seed).permutation(groups), N_FOLDS)
    for i, block in enumerate(blocks):
        test = np.isin(ids, block)
        val = np.isin(ids, blocks[(i+1) % N_FOLDS])
        yield ~(test | val), val, test


def scaling(a):
    span = np.ptp(a, axis=0)
    if (span <= 0).any():
        raise ValueError("A training feature or target is constant")
    return a.min(axis=0), span


def train(x, y, train_mask, val_mask, seed, epochs, patience):
    import keras
    import tensorflow as tf

    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    lo, dx = scaling(x[train_mask])
    base, dy = scaling(y[train_mask])
    xx, yy = ((x-lo)/dx).astype("float32"), ((y-base)/dy).astype("float32")

    def batch(mask, shuffle):
        ds = tf.data.Dataset.from_tensor_slices((xx[mask], yy[mask]))
        if shuffle:
            ds = ds.shuffle(int(mask.sum()), seed=seed, reshuffle_each_iteration=True)
        options = tf.data.Options()
        options.threading.private_threadpool_size = 1
        return ds.batch(BATCH_SIZE).with_options(options)

    # Same six hidden layers, initializer, optimizer and MAE as the course example.
    net = keras.Sequential(name="inverse_map")
    net.add(keras.Input(shape=(3,)))
    for width in HIDDEN:
        net.add(keras.layers.Dense(width, activation="relu", kernel_initializer="normal"))
    net.add(keras.layers.Dense(len(PARAMS), activation="linear", kernel_initializer="normal"))
    net.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mae")
    callbacks = [keras.callbacks.TerminateOnNaN()]
    if val_mask is not None:
        callbacks.append(keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True))
    history = net.fit(batch(train_mask, True), epochs=epochs, callbacks=callbacks, verbose=0, shuffle=False,
                      validation_data=None if val_mask is None else batch(val_mask, False)).history
    if not all(np.isfinite(v).all() for v in history.values()):
        raise RuntimeError("Nonfinite training loss")
    # Include both affine transformations in the portable inference model.
    raw = keras.Input(shape=(3,), name="features")
    scaled = keras.layers.Normalization(mean=lo.tolist(), variance=(dx**2).tolist(),
                                        name="input_minmax")(raw)
    output = keras.layers.Normalization(mean=base.tolist(), variance=(dy**2).tolist(),
                                        invert=True, name="pbm_coordinates")(net(scaled))
    return keras.Model(raw, output, name="mivm_group3"), history


def assess(frame, x, y, bounds, args):
    out = args.output
    results = frame[["set_id", "case"] + PARAMS].copy()
    preds, baseline = np.empty_like(y), np.empty_like(y)
    chosen, histories, split = [], [], []
    for fold, (tr, val, test) in enumerate(partitions(frame.set_id.values, args.seed), 1):
        for role, mask in [("train", tr), ("validation", val), ("test", test)]:
            split.extend((fold, group, role) for group in frame.set_id[mask].unique())
        model, h = train(x, y, tr, val, args.seed+fold, args.epochs, args.patience)
        best = int(np.argmin(h["val_loss"])) + 1
        chosen.append(best)
        histories.append(pd.DataFrame(h).assign(fold=fold, epoch=np.arange(1, len(h["loss"])+1)))
        preds[test] = model(x[test], training=False).numpy()
        baseline[test] = np.median(y[tr], axis=0)
        results.loc[test, "fold"] = fold
        print(f"Fold {fold} / {N_FOLDS}   best epoch {best}   validation MAE {min(h['val_loss']):.5f}",
              flush=True)
    if not np.isfinite(preds).all():
        raise RuntimeError("Nonfinite validation predictions")
    pd.DataFrame(split, columns=["fold", "set_id", "role"]).to_csv(out/"splits.csv", index=False)
    pd.concat(histories).to_csv(out/"history.csv", index=False)
    results["fold"] = results.fold.astype(int)
    for j, p in enumerate(PARAMS):
        results["pred_"+p], results["median_"+p] = preds[:, j], baseline[:, j]
    results.to_csv(out/"held_out_predictions.csv", index=False)
    width = np.ptp(bounds, axis=1)
    mae = np.mean(abs(y-preds), axis=0)
    naive = np.mean(abs(y-baseline), axis=0)
    # All six rows for a given theta are adjacent and were predicted by the same model.
    avg_mae = np.mean(abs((preds-y).reshape(-1, len(SERIES), len(PARAMS)).mean(axis=1)), axis=0)
    metrics = pd.DataFrame(dict(parameter=PARAMS, mae=mae, median_baseline_mae=naive,
                                mean_set_mae=avg_mae, range_mae_pct=100*mae/width,
                                median_range_mae_pct=100*naive/width,
                                mean_set_range_mae_pct=100*avg_mae/width))
    metrics.to_csv(out/"metrics.csv", index=False)
    return chosen, {c: float(metrics[c].mean()) for c in
                    ["range_mae_pct", "median_range_mae_pct", "mean_set_range_mae_pct"]}


def identify(model, frame, bounds, out):
    ex = experimental_rows()
    theta = model(features(ex), training=False).numpy().astype(float)
    if not np.isfinite(theta).all():
        raise RuntimeError("Nonfinite experimental predictions")
    for col in ("d43_um", "span"):
        ranges = frame.groupby("case")[col].agg(["min", "max"])
        for edge in ("min", "max"):
            ex[col+"_"+edge] = ex.case.map(ranges[edge])
        ex[col+"_outside"] = ~ex[col].between(ex[col+"_min"], ex[col+"_max"])
    ex[PARAMS] = theta
    ex["theta_outside"] = ((theta < bounds[:, 0]) | (theta > bounds[:, 1])).any(axis=1)
    ex.to_csv(out/"experimental_predictions.csv", index=False)
    avg = theta.mean(axis=0)
    pd.DataFrame(dict(parameter=PARAMS, mean=avg, sample_std=theta.std(axis=0, ddof=1),
                      low=bounds[:, 0], high=bounds[:, 1])).to_csv(out/"statistics.csv", index=False)
    candidate = dict(zip(PARAMS, avg))
    pd.DataFrame([dict(candidate="mirror_mean", **candidate)]).to_csv(out/"mean_set.csv", index=False)
    return candidate, dict(span_outside=int(ex.span_outside.sum()),
                           d43_outside=int(ex.d43_um_outside.sum()),
                           theta_outside=int(ex.theta_outside.sum()),
                           mean_outside=bool(((avg < bounds[:, 0]) | (avg > bounds[:, 1])).any()))


def check_pbm(candidate, out):
    if candidate["k1"] <= candidate["k2"] or candidate["B1"] <= candidate["B2"]:
        raise ValueError("Mean parameters violate the nucleation ordering")
    raw = get_experiments()
    rows = [run_case(("mirror_mean", candidate, raw[c], 1e-8)) for c in SERIES]
    df = pd.DataFrame(rows)
    df.to_csv(out/"pbm_validation.csv", index=False)
    if df.failure.ne("").any():
        raise RuntimeError("An outlet solve failed. See pbm_validation.csv")
    return dict(d43_mape_pct=float(df.d43_error_pct.abs().mean()),
                span_mape_pct=float(df.span_error_pct.abs().mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PILOT)
    parser.add_argument("--bounds", type=Path, default=BOUNDS)
    parser.add_argument("--output", type=Path, default=ROOT/"results/mirror_group3_v5")
    parser.add_argument("--epochs", type=int, default=400, help="Maximum epochs per fold")
    parser.add_argument("--patience", type=int, default=45)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--skip-pbm", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.patience) < 1 or args.seed < 0:
        parser.error("Use positive epochs and patience, and a nonnegative seed")
    bounds = read_bounds(args.bounds)
    frame, x, y = read_data(args.dataset, bounds)
    out = args.output
    if out.exists() and any(out.iterdir()):
        parser.error("Choose a fresh --output directory to keep the previous run")
    out.mkdir(parents=True, exist_ok=True)
    import keras
    import tensorflow as tf
    tf.config.experimental.enable_op_determinism()
    print(f"Group 3   {frame.set_id.nunique()} kinetic sets   {len(frame)} simulations", flush=True)
    best, scores = assess(frame, x, y, bounds, args)
    epochs = max(1, int(np.rint(np.median(best))))
    # The final model uses all pilot sets. Its scores come from the earlier held-out runs.
    model, h = train(x, y, np.ones(len(y), dtype=bool), None, args.seed, epochs, args.patience)
    pd.DataFrame(h).assign(epoch=np.arange(1, epochs+1)).to_csv(out/"refit_history.csv", index=False)
    model.save(out/"mirror_group3.keras")
    loaded = keras.models.load_model(out/"mirror_group3.keras", compile=False)
    np.testing.assert_allclose(loaded(x, training=False), model(x, training=False), rtol=1e-5, atol=1e-6)
    candidate, flags = identify(loaded, frame, bounds, out)
    summary = dict(seed=args.seed, sets=int(frame.set_id.nunique()), rows=len(frame),
                   dataset_sha256=hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
                   span_method="para_2022_m0_m3_m4", features=FEATURES, parameters=PARAMS, hidden=HIDDEN, keras=keras.__version__,
                   tensorflow=tf.__version__, fold_epochs=best, refit_epochs=epochs,
                   max_epochs=args.epochs, patience=args.patience, **scores, **flags)
    if any(flags.values()):
        print("WARNING: extrapolation. Inspect experimental_predictions.csv and statistics.csv",
              flush=True)
    if not args.skip_pbm:
        summary.update(check_pbm(candidate, out))
    (out/"summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    from plot_mivm_mirror import plot_run
    plot_run(out)
    print(json.dumps(summary, indent=2))
    print("Saved", out)


if __name__ == "__main__":
    main()
