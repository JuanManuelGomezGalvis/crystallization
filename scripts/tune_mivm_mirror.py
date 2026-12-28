"""Group 3 inverse model: Hyperband, independent group holdout, final refit."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

# Import first: sets TensorFlow CPU-thread and logging defaults before Keras.
from train_mivm_mirror import (
    BATCH_SIZE, BOUNDS, FEATURES, HIDDEN, PARAMS, PILOT, ROOT, SERIES,
    check_pbm, identify, read_bounds, read_data, scaling,
)

BASELINE = dict(zip([f"units_{i}" for i in range(1, 7)], HIDDEN))
BASELINE["learning_rate"] = 1e-3
LEARNING_RATES = [1e-1, 1e-2, 1e-3, 5e-4, 1e-4, 1e-5]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def group_split(ids, seed):
    """Fixed 70/15/15 split of independent kinetic vectors, never of rows."""
    groups = np.random.default_rng(seed).permutation(np.unique(ids))
    if len(groups) < 12:
        raise ValueError("At least 12 independent kinetic sets are required")
    n = max(1, int(round(.15*len(groups))))
    return tuple(np.isin(ids, g) for g in (groups[2*n:], groups[:n], groups[n:2*n]))


def setup_scales(x, y, mask):
    lo, dx = scaling(x[mask])
    base, dy = scaling(y[mask])
    return lo, dx, base, dy


def scaled_data(x, y, scales):
    lo, dx, base, dy = scales
    return ((x-lo)/dx).astype("float32"), ((y-base)/dy).astype("float32")


def batch(xx, yy, mask, seed, shuffle):
    import tensorflow as tf
    ds = tf.data.Dataset.from_tensor_slices((xx[mask], yy[mask]))
    if shuffle:
        ds = ds.shuffle(int(mask.sum()), seed=seed, reshuffle_each_iteration=True)
    opts = tf.data.Options()
    opts.threading.private_threadpool_size = 1
    return ds.batch(BATCH_SIZE).with_options(opts)


def build(params):
    import keras
    layers = [keras.Input(shape=(3,))]
    layers += [keras.layers.Dense(int(params[f"units_{i}"]), activation="relu",
                                  kernel_initializer="normal") for i in range(1, 7)]
    layers += [keras.layers.Dense(len(PARAMS), activation="linear", kernel_initializer="normal")]
    model = keras.Sequential(layers, name="inverse_map")
    model.compile(optimizer=keras.optimizers.Adam(float(params["learning_rate"])), loss="mae")
    return model


def hypermodel(hp):
    params = {f"units_{i}": hp.Int(f"units_{i}", 16, 256, step=16) for i in range(1, 7)}
    params["learning_rate"] = hp.Choice("learning_rate", LEARNING_RATES)
    return build(params)


def portable(net, scales):
    import keras
    lo, dx, base, dy = scales
    raw = keras.Input(shape=(3,), name="features")
    norm = keras.layers.Normalization(mean=lo.tolist(), variance=(dx**2).tolist(),
                                      name="input_minmax")(raw)
    output = keras.layers.Normalization(mean=base.tolist(), variance=(dy**2).tolist(),
                                        invert=True, name="pbm_coordinates")(net(norm))
    return keras.Model(raw, output, name="mivm_group3")


def fit_candidate(params, x, y, tr, val, seed, epochs, patience):
    import keras
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    scales = setup_scales(x, y, tr)
    xx, yy = scaled_data(x, y, scales)
    net = build(params)
    callbacks = [keras.callbacks.TerminateOnNaN()]
    kwargs = {}
    if val is not None:
        callbacks.append(keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True))
        kwargs["validation_data"] = batch(xx, yy, val, seed, False)
    hist = net.fit(batch(xx, yy, tr, seed, True), epochs=epochs, callbacks=callbacks,
                   verbose=0, shuffle=False, **kwargs).history
    if not hist["loss"] or not all(np.isfinite(v).all() for v in hist.values()):
        raise RuntimeError("Nonfinite or empty training history")
    return portable(net, scales), hist


def trial_table(tuner):
    rows = []
    for trial in tuner.oracle.trials.values():
        values = trial.hyperparameters.values
        rows.append(dict(trial_id=trial.trial_id, status=trial.status, val_loss=trial.score,
                         allocated_epochs=values.get("tuner/epochs"),
                         initial_epoch=values.get("tuner/initial_epoch"),
                         **{p: values.get(p) for p in BASELINE}))
    return pd.DataFrame(rows)


def top_candidates(tuner, n):
    """Unique completed configurations, ranked only by validation loss."""
    result, seen = [], set()
    for trial in tuner.oracle.get_best_trials(len(tuner.oracle.trials)):
        if trial.status != "COMPLETED" or trial.score is None or not np.isfinite(trial.score):
            continue
        params = {p: trial.hyperparameters.values[p] for p in BASELINE}
        key = tuple(params.values())
        if key in seen:
            continue
        seen.add(key)
        result.append((params, trial.trial_id, float(trial.score)))
        if len(result) == n:
            break
    if not result:
        raise RuntimeError("No completed finite Hyperband trial")
    return result


def error_metrics(actual, pred, bounds):
    if actual.shape != pred.shape or not np.isfinite(pred).all():
        raise ValueError("Invalid prediction array")
    width = np.ptp(bounds, axis=1)
    mae = np.mean(abs(pred-actual), axis=0)
    return mae, 100*mae/width


def save_verified(model, path, x):
    import keras
    model.save(path)
    restored = keras.models.load_model(path, compile=False)
    np.testing.assert_allclose(restored(x, training=False), model(x, training=False),
                               rtol=1e-5, atol=1e-6)
    return restored


def init_output(args, settings):
    out = args.output
    manifest = out/"run_config.json"
    if out.exists() and any(out.iterdir()):
        if not args.resume or not manifest.is_file():
            raise ValueError("Use a fresh --output directory, or --resume for the same tuning run")
        if (out/"summary.json").exists():
            raise ValueError("Already completed; use a fresh --output directory")
        if json.loads(manifest.read_text()) != settings:
            raise ValueError("Resume settings or input hashes differ from the original run")
    else:
        if args.resume:
            raise ValueError("No existing run to resume")
        out.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(settings, indent=2)+"\n")
    return out


def plot_diagnostics(out, histories, metrics, selected):
    from plot_mivm_mirror import style, plt, NAVY, GREEN
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    a, b = axes
    for ax in axes:
        style(ax)
    for name, h in histories.items():
        a.plot(np.arange(1, len(h["val_loss"])+1), h["val_loss"], label=name,
               lw=2 if name == selected else 1.1)
    a.set_title("Validation loss (candidate selection)", loc="left")
    a.set_xlabel("Epoch")
    a.set_ylabel("MAE on training-scaled targets")
    a.legend(frameon=False, fontsize=9)
    t = np.arange(len(PARAMS))
    b.bar(t-.25, metrics.selected_range_mae_pct, width=.24, color=GREEN, label="Selected")
    b.bar(t, metrics.baseline_range_mae_pct, width=.24, color=NAVY, label="Original architecture")
    b.bar(t+.25, metrics.median_range_mae_pct, width=.24,
          color="#a9bac4", label="Training median")
    b.set_xticks(t, PARAMS)
    b.set_ylabel("MAE / parameter range (%)")
    b.set_title("Independent test sets", loc="left")
    b.legend(frameon=False, fontsize=9)
    fig.suptitle("Group 3 · Hyperband tuning and held-out evaluation", weight="bold")
    fig.savefig(out/"tuning_diagnostics.png", dpi=160)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=PILOT)
    p.add_argument("--bounds", type=Path, default=BOUNDS)
    p.add_argument("--output", type=Path, default=ROOT/"results/mirror_group3_tuned")
    p.add_argument("--require-sets", type=int, default=None)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--search-epochs", type=int, default=81)
    p.add_argument("--fit-epochs", type=int, default=300)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--top", type=int, default=2)
    p.add_argument("--iterations", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--skip-pbm", action="store_true")
    args = p.parse_args(argv)
    if min(args.search_epochs, args.fit_epochs, args.patience, args.top, args.iterations) < 1:
        p.error("Epochs, patience, top and iterations must be positive")
    if args.seed < 0 or (args.require_sets is not None and args.require_sets < 12):
        p.error("Invalid seed or --require-sets")
    bounds = read_bounds(args.bounds)
    frame, x, y = read_data(args.dataset, bounds)
    n = int(frame.set_id.nunique())
    if args.require_sets is not None and n != args.require_sets:
        p.error(f"Expected {args.require_sets} complete kinetic sets; got {n}")
    tr, val, test = group_split(frame.set_id.to_numpy(), args.seed)
    counts = dict(zip(["train", "validation", "test"], [int(m.sum()/len(SERIES)) for m in (tr, val, test)]))
    print(f"Validated {n} sets / {len(frame)} simulations; split {counts}", flush=True)
    if args.check_only:
        return 0

    import keras
    try:
        import keras_tuner as kt
        from tensorboard.plugins.hparams import api as _hparams_api
    except ImportError as exc:
        p.error(f"Install KerasTuner and TensorBoard in the active environment: {exc}")
    import tensorflow as tf
    tf.config.experimental.enable_op_determinism()
    keras.utils.set_random_seed(args.seed)
    settings = dict(dataset_sha256=digest(args.dataset), bounds_sha256=digest(args.bounds),
                    script_sha256=digest(Path(__file__)),
                    train_script_sha256=digest(Path(__file__).with_name("train_mivm_mirror.py")),
                    seed=args.seed, groups=n, rows=len(frame), split=counts,
                    search_epochs=args.search_epochs, fit_epochs=args.fit_epochs,
                    patience=args.patience, top=args.top, iterations=args.iterations,
                    skip_pbm=args.skip_pbm, keras=keras.__version__,
                    tensorflow=tf.__version__, keras_tuner=kt.__version__)
    out = init_output(args, settings)
    roles = np.select([tr, val], ["train", "validation"], default="test")
    frame[["set_id"]].assign(role=roles).drop_duplicates().to_csv(out/"splits.csv", index=False)

    scales = setup_scales(x, y, tr)
    xx, yy = scaled_data(x, y, scales)
    tuner = kt.Hyperband(
        hypermodel, objective="val_loss", max_epochs=args.search_epochs, factor=3,
        hyperband_iterations=args.iterations, seed=args.seed, directory=str(out/"tuner"),
        project_name="group3", overwrite=not args.resume, max_retries_per_trial=0,
        max_consecutive_failed_trials=5)
    tuner.search(batch(xx, yy, tr, args.seed, True),
                 validation_data=batch(xx, yy, val, args.seed, False),
                 epochs=args.search_epochs, verbose=0,
                 callbacks=[keras.callbacks.TerminateOnNaN(),
                            keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience)])
    trials = trial_table(tuner)
    trials.to_csv(out/"hyperband_trials.csv", index=False)
    top = top_candidates(tuner, args.top)

    # Refit short-listed trials under the same budget as the original architecture.
    candidates = [("baseline", BASELINE.copy(), "", None)]
    candidates += [(f"tuned_{i}", hp, tid, score) for i, (hp, tid, score) in enumerate(top, 1)]
    records, histories, models = [], {}, {}
    for name, hp, tid, score in candidates:
        try:
            model, hist = fit_candidate(hp, x, y, tr, val, args.seed+1, args.fit_epochs, args.patience)
        except RuntimeError as err:
            records.append(dict(candidate=name, trial_id=tid, search_val_loss=score,
                                status=str(err), **hp))
            continue
        best = int(np.argmin(hist["val_loss"]))+1
        records.append(dict(candidate=name, trial_id=tid, search_val_loss=score, status="ok",
                            validation_mae=float(min(hist["val_loss"])), best_epoch=best, **hp))
        histories[name], models[name] = hist, model
        print(f"{name}: validation MAE {records[-1]['validation_mae']:.6g}, epoch {best}", flush=True)
    scores = pd.DataFrame(records)
    scores.to_csv(out/"candidate_scores.csv", index=False)
    valid = scores[scores.status.eq("ok")]
    if "baseline" not in models or not valid.candidate.str.startswith("tuned_").any():
        raise RuntimeError("Baseline or all tuned candidates failed; inspect candidate_scores.csv")
    chosen = valid.sort_values("validation_mae", kind="stable").iloc[0]
    tuned = valid[valid.candidate.str.startswith("tuned_")].sort_values("validation_mae", kind="stable").iloc[0]
    selected = str(chosen.candidate)
    selected_hp = {k: (int(chosen[k]) if k.startswith("units_") else float(chosen[k])) for k in BASELINE}
    print("Selected solely by validation:", selected, selected_hp, flush=True)

    # Test is first used here, after the configuration is selected.
    actual = y[test]
    preds = {name: models[name](x[test], training=False).numpy()
             for name in {selected, "baseline", str(tuned.candidate)}}
    preds["median"] = np.broadcast_to(np.median(y[tr], axis=0), actual.shape)
    predictions = frame.loc[test, ["set_id", "case"]+PARAMS].copy()
    metrics = pd.DataFrame({"parameter": PARAMS})
    for label, name in [("selected", selected), ("baseline", "baseline"),
                        ("best_tuned", str(tuned.candidate)), ("median", "median")]:
        pred = preds[name]
        mae, percent = error_metrics(actual, pred, bounds)
        metrics[label+"_mae"], metrics[label+"_range_mae_pct"] = mae, percent
        for j, k in enumerate(PARAMS):
            predictions[label+"_"+k] = pred[:, j]
    metrics.to_csv(out/"test_metrics.csv", index=False)
    predictions.to_csv(out/"test_predictions.csv", index=False)
    pd.concat([pd.DataFrame(h).assign(candidate=name, epoch=np.arange(1,len(h["loss"])+1))
               for name,h in histories.items()]).to_csv(out/"candidate_history.csv", index=False)
    save_verified(models[selected], out/"holdout_model.keras", x[test])

    # The deployable model is refit on all simulated sets for the selected epoch count.
    # Holdout scores above describe the unfitted-on-test model, not this final refit.
    refit_epochs = int(chosen.best_epoch)
    final, hist = fit_candidate(selected_hp, x, y, np.ones(len(y), dtype=bool), None,
                                args.seed+2, refit_epochs, args.patience)
    pd.DataFrame(hist).assign(epoch=np.arange(1,len(hist["loss"])+1)).to_csv(out/"refit_history.csv", index=False)
    restored = save_verified(final, out/"mirror_group3.keras", x)
    candidate, flags = identify(restored, frame, bounds, out)
    summary = dict(**settings, span_method="para_2022_m0_m3_m4", features=FEATURES, parameters=PARAMS,
                   trials=int(len(trials)), selected_candidate=selected,
                   selected_hyperparameters=selected_hp, best_tuned_candidate=str(tuned.candidate),
                   best_tuned_hyperparameters={k: (int(tuned[k]) if k.startswith("units_") else float(tuned[k])) for k in BASELINE},
                   selected_validation_mae=float(chosen.validation_mae),
                   refit_epochs=refit_epochs,
                   test_mean_range_mae_pct={k: float(metrics[k+"_range_mae_pct"].mean())
                                            for k in ["selected", "baseline", "best_tuned", "median"]},
                   **flags)
    plot_diagnostics(out, histories, metrics, selected)
    status = 0
    if not args.skip_pbm:
        try:
            summary.update(check_pbm(candidate, out))
            from plot_mivm_mirror import comparison
            comparison(out)
        except (RuntimeError, ValueError) as err:
            summary["pbm_error"] = str(err)
            status = 2
    (out/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2), flush=True)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
