"""Controlled Group 3 learning curve: fixed V6 validation/test sets."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from train_mivm_mirror import (
    BOUNDS, PARAMS, ROOT, SERIES, read_data, read_bounds, identify, check_pbm,
)
from tune_mivm_mirror import fit_candidate, error_metrics, save_verified

REFERENCE = ROOT / "data/mivm_group3_v6_reference.json"
SPLITS = ROOT / "data/mivm_group3_v6_splits.csv"
ROLES = ("train", "validation", "test")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_splits(path):
    split = pd.read_csv(path)
    if set(split.columns) != {"set_id", "role"}:
        raise ValueError("Expected set_id and role in baseline splits")
    ids = pd.to_numeric(split.set_id, errors="raise")
    if not np.isfinite(ids).all() or (ids <= 0).any() or (ids % 1 != 0).any():
        raise ValueError("Invalid split identifiers")
    split["set_id"] = ids.astype(int)
    if split.set_id.duplicated().any() or set(split.role) != set(ROLES):
        raise ValueError("Repeated identifiers or missing/unknown split roles")
    return split.set_index("set_id").role.sort_index()


def stage_masks(ids, split, sizes):
    ids = np.asarray(ids)
    if not np.isfinite(ids).all() or (ids <= 0).any() or (ids % 1 != 0).any():
        raise ValueError("Invalid dataset set IDs")
    groups = np.unique(ids)
    n = len(split)
    if sorted(set(sizes)) != list(sizes) or sizes[0] != n or sizes[-1] > len(groups):
        raise ValueError("Sizes must ascend from the original split count and be available")
    if not np.array_equal(groups[:n], split.index.to_numpy()):
        raise ValueError("The first accepted sets do not match the baseline split IDs")
    validation = np.isin(ids, split.index[split.eq("validation")])
    test = np.isin(ids, split.index[split.eq("test")])
    for size in sizes:
        included = np.isin(ids, groups[:size])
        train = included & ~(validation | test)
        if not (train | validation | test).sum() == size * len(SERIES):
            raise ValueError("Expected complete six-condition kinetic sets")
        yield size, included, train, validation, test


def test_kinetics_digest(frame, split):
    """Fingerprint the archived holdout targets at 12 significant digits."""
    data = frame[frame.set_id.isin(split.index[split.eq("test")])].sort_values("set_id").drop_duplicates("set_id")
    lines = ["%d," % row.set_id + ",".join(format(float(row[p]), ".12g") for p in PARAMS)
             for _, row in data.iterrows()]
    return hashlib.sha256(("\n".join(lines)+"\n").encode()).hexdigest()


def verify_baseline(original, expanded, bounds, split, reference):
    """Match original rows except machine-dependent wall clock; check original archive hash."""
    a, _, _ = read_data(original, bounds)
    b = expanded[expanded.set_id.isin(split.index)].reset_index(drop=True)
    if not np.array_equal(a.set_id.unique(), split.index.to_numpy()):
        raise ValueError("Original dataset IDs do not match the baseline split")
    cols = [c for c in a if c != "solver_seconds"]
    if set(cols) != set(b.columns) - {"solver_seconds"}:
        raise ValueError("Dataset columns do not match")
    pd.testing.assert_frame_equal(a[cols], b[cols], check_exact=True, check_dtype=False)
    return digest(original) == reference.get("dataset_sha256")


def finite_prediction(model, x):
    result = np.asarray(model(x, training=False), dtype=float)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite neural output")
    return result


def normalized(errors, bounds):
    return float(np.mean(100 * errors / np.ptp(bounds, axis=1)))


def stage_metrics(model, frame, x, y, train, val, test, bounds, out):
    pred = finite_prediction(model, x[test])
    _, ranges = error_metrics(y[test], pred, bounds)
    averaged = (pred-y[test]).reshape(-1, len(SERIES), len(PARAMS)).mean(axis=1)
    group_mean = normalized(np.mean(abs(averaged), axis=0), bounds)
    val_pred = finite_prediction(model, x[val])
    median = np.broadcast_to(np.median(y[train], axis=0), y[test].shape)
    predictions = frame.loc[test, ["set_id", "case"] + PARAMS].copy()
    for j, p in enumerate(PARAMS):
        predictions["pred_" + p] = pred[:, j]
    predictions.to_csv(out / "test_predictions.csv", index=False)
    pd.DataFrame(dict(parameter=PARAMS, range_mae_pct=ranges)).to_csv(
        out / "test_metrics.csv", index=False)
    return dict(test_range_mae_pct=float(ranges.mean()),
                test_group_mean_range_mae_pct=group_mean,
                validation_range_mae_pct=normalized(np.mean(abs(y[val]-val_pred), axis=0), bounds),
                test_median_range_mae_pct=normalized(np.mean(abs(y[test]-median), axis=0), bounds))


def physical_metrics(model, frame, bounds, out, skip_pbm):
    candidate, flags = identify(model, frame, bounds, out)
    ex = pd.read_csv(out / "experimental_predictions.csv")
    flags["theta_std_range_pct"] = normalized(ex[PARAMS].std(ddof=1).to_numpy(), bounds)
    if not skip_pbm:
        try:
            flags.update(check_pbm(candidate, out))
            flags["joint_mape_pct"] = .5*(flags["d43_mape_pct"] + flags["span_mape_pct"])
        except (RuntimeError, ValueError) as err:
            flags["pbm_error"] = str(err)
    return flags


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def plot_learning(summary, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics = ["test_range_mae_pct", "test_group_mean_range_mae_pct",
               "holdout_joint_mape_pct", "refit_joint_mape_pct"]
    labels = ["Test MAE / kinetic range (%)", "Test MAE of mean vector / range (%)",
              "Experimental reconstruction · holdout (%)", "Experimental reconstruction · refit (%)"]
    present = [(m, label) for m, label in zip(metrics, labels) if m in summary and summary[m].notna().any()]
    fig, axes = plt.subplots(1, len(present), figsize=(5*len(present), 4.2), squeeze=False)
    for ax, (metric, label) in zip(axes[0], present):
        for _, seedrun in summary.groupby("seed"):
            ax.plot(seedrun.sets, seedrun[metric], "o-", color="#8da9c0", alpha=.55)
        a = summary.groupby("sets")[metric].agg(["mean", "std"])
        ax.errorbar(a.index, a["mean"], yerr=a["std"].fillna(0), fmt="o-", color="#245485", capsize=4)
        ax.set(xlabel="Total accepted kinetic sets", ylabel=label, xticks=a.index)
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out / "learning_curve.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--original-dataset", type=Path)
    parser.add_argument("--bounds", type=Path, default=BOUNDS)
    parser.add_argument("--splits", type=Path, default=SPLITS)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--sizes", type=int, nargs="+", default=[2000, 4000])
    parser.add_argument("--seeds", type=int, nargs="+", default=[2027, 2028, 2029])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--output", type=Path, default=ROOT/"results/mirror_group3_v9")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--skip-pbm", action="store_true")
    parser.add_argument("--refit", action="store_true", help="Also refit each stage on all its included sets")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.patience) < 1 or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive epochs/patience and distinct nonnegative seeds")

    reference = json.loads(args.reference.read_text())
    if reference.get("splits_sha256") and digest(args.splits) != reference["splits_sha256"]:
        parser.error("Baseline split hash does not match the reference")
    if reference.get("bounds_sha256") and digest(args.bounds) != reference["bounds_sha256"]:
        parser.error("Bounds hash does not match the reference")
    bounds = read_bounds(args.bounds)
    frame, x, y = read_data(args.dataset, bounds)
    split = read_splits(args.splits)
    stages = list(stage_masks(frame.set_id.to_numpy(), split, args.sizes))
    counts = {role: int(split.eq(role).sum()) for role in ROLES}
    if "split" in reference and reference["split"] != counts:
        parser.error("Baseline split counts differ from the reference")
    expected_kinetics = reference.get("test_kinetics_sha256")
    if expected_kinetics and test_kinetics_digest(frame, split) != expected_kinetics:
        parser.error("Held-out kinetic vectors differ from the V6 archive")
    original_hash_match = None
    if args.original_dataset:
        original_hash_match = verify_baseline(args.original_dataset, frame, bounds, split, reference)
    print(f"Validated {len(frame)//len(SERIES)} sets; fixed baseline {counts}; "
          f"original dataset archive hash match: {original_hash_match}", flush=True)
    for n, _, tr, val, test in stages:
        print(n, dict(zip(ROLES, [int(m.sum()/len(SERIES)) for m in (tr,val,test)])), flush=True)
    if args.check_only:
        return 0

    import keras
    import tensorflow as tf
    tf.config.experimental.enable_op_determinism()
    hp = reference["selected_hyperparameters"]
    out = args.output.resolve()
    settings = dict(dataset_sha256=digest(args.dataset), splits_sha256=digest(args.splits),
                    original_dataset_sha256=digest(args.original_dataset) if args.original_dataset else None,
                    original_archive_hash_match=original_hash_match,
                    archived_test_kinetics_checked=bool(expected_kinetics),
                    reference_sha256=digest(args.reference), bounds_sha256=digest(args.bounds),
                    scripts={name: digest(Path(__file__).with_name(name)) for name in
                             [Path(__file__).name, "train_mivm_mirror.py", "tune_mivm_mirror.py"]},
                    sizes=args.sizes, seeds=args.seeds, epochs=args.epochs, patience=args.patience,
                    refit=args.refit, skip_pbm=args.skip_pbm, keras=keras.__version__, tensorflow=tf.__version__,
                    hyperparameters=hp)
    manifest = out / "run_config.json"
    if out.exists() and any(out.iterdir()):
        if not args.resume or not manifest.is_file() or json.loads(manifest.read_text()) != settings:
            parser.error("Choose a fresh output directory or resume an identical run")
    else:
        if args.resume:
            parser.error("No run to resume")
        out.mkdir(parents=True, exist_ok=True)
        write_json(manifest, settings)
    rows = []
    for n, included, tr, val, test in stages:
        for seed in args.seeds:
            dest = out / f"sets_{n}_seed_{seed}"
            if dest.exists():
                row = json.loads((dest/"summary.json").read_text())
                rows.append(row)
                continue
            tmp = Path(tempfile.mkdtemp(prefix=f".sets_{n}_seed_{seed}_", dir=out))
            stage = frame.loc[included].copy()
            print(f"Training {n} sets, seed {seed}", flush=True)
            model, hist = fit_candidate(hp, x, y, tr, val, seed, args.epochs, args.patience)
            best_epoch = 1 + int(np.argmin(hist["val_loss"]))
            pd.DataFrame(hist).to_csv(tmp/"history.csv", index_label="epoch_0")
            holdout = tmp/"holdout"
            holdout.mkdir()
            model = save_verified(model, holdout/"model.keras", x[test])
            row = dict(sets=n, seed=seed, train_sets=int(tr.sum()/len(SERIES)),
                       validation_sets=int(val.sum()/len(SERIES)), test_sets=int(test.sum()/len(SERIES)),
                       best_epoch=best_epoch, validation_scaled_mae=float(min(hist["val_loss"])),
                       **stage_metrics(model, frame, x, y, tr, val, test, bounds, holdout))
            row.update({"holdout_"+k:v for k,v in physical_metrics(model, frame.loc[tr], bounds, holdout, args.skip_pbm).items()})
            if args.refit:
                refit = tmp/"refit"
                refit.mkdir()
                final, rh = fit_candidate(hp, x, y, included, None, seed+1, best_epoch, args.patience)
                pd.DataFrame(rh).to_csv(refit/"history.csv", index_label="epoch_0")
                final = save_verified(final, refit/"model.keras", x[included])
                row.update({"refit_"+k:v for k,v in physical_metrics(final, stage, bounds, refit, args.skip_pbm).items()})
            write_json(tmp/"summary.json", row)
            tmp.rename(dest)
            rows.append(row)
            pd.DataFrame(rows).to_csv(out/"learning_curve.csv", index=False)
            print(json.dumps(row, allow_nan=False), flush=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(out/"learning_curve.csv", index=False)
    numeric = [c for c in summary.select_dtypes(include="number") if c not in ("sets", "seed")]
    summary.groupby("sets")[numeric].agg(["mean", "std"]).to_csv(out/"learning_curve_grouped.csv")
    plot_learning(summary, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
