"""Group 3 joint calibration and leave-one-concentration-out sensitivity checks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np
import scipy
from scipy.optimize import least_squares

from generate_mivm_dataset import PARAMETERS, model_fingerprint, read_bounds
from run_mivm_pilot import ROOT, SERIES, get_experiments
from validate_mivm_search import observed, run_case

HERE = Path(__file__).resolve().parent
PREDICTIONS = ROOT/"data/mivm_group3_nn_v6.csv"
BOUNDS = HERE/"mivm_focused_bounds.yml"
ARCHIVE = HERE/"mivm_refinement_endpoints.csv"
FROZEN_PREDICTIONS = "7e2a4e85d4fa115b5f4934351af6171114f7302c4b182e41b64c5b446a6952b9"
FROZEN_BOUNDS = "006bb4decbe5684810b4564c1b1e54710b98036bafaf8ecba2f5945625725b59"
FROZEN_ENDPOINTS = "3c064c9043cdb917b8d8f88935beeea5679942560b74f9cf2fcef5408c2a30b3"
FOLDS = ("all", *SERIES)
TOL, STRICT = 1e-8, 1e-9
SCALE, STEP, BUDGET = 0.01, 1e-4, 250


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as src:
        return list(csv.DictReader(src))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def coefficients(x):
    return dict(zip(PARAMETERS, map(float, x), strict=True))


def vector(row, bounds):
    x = np.array([float(row[k]) for k in PARAMETERS])
    if not (np.all(np.isfinite(x)) and np.all(x >= bounds[:, 0]) and
            np.all(x <= bounds[:, 1]) and x[0] > x[2] and x[1] > x[3]):
        raise ValueError(f"Invalid kinetics in {row}")
    return x


def load_inputs(predictions=PREDICTIONS):
    bounds = read_bounds(BOUNDS)
    ex = get_experiments()
    rows = read_csv(predictions)
    if len(rows) != len(SERIES) or {r["case"] for r in rows} != set(SERIES):
        raise ValueError("Expected the six unique Group 3 cases")
    records = {r["case"]: r for r in rows}
    data = {}
    for c in SERIES:
        row, exp = records[c], ex[c]
        feed = float(exp[8])
        ref = [feed, observed(exp[13]), observed(exp[14])]
        got = [float(row[k]) for k in ("metal_feed_mol_L", "d43_um", "span")]
        if (exp[12] != "1:0.5" or float(exp[5]) != 70 or float(exp[7]) != 121
                or not np.allclose(got, ref, rtol=1e-10, atol=0) or not min(ref) > 0):
            raise ValueError(f"Wrong Group 3 measurements or conditions at {c}")
        data[c] = (feed, np.array(ref[1:]), vector(row, bounds))
    return data, bounds


def fold_data(data, omit):
    if omit not in FOLDS:
        raise ValueError("Unknown fold")
    fit = [c for c in SERIES if c != omit]
    theta = {c: data[c][2] for c in fit}
    starts = {"mean": np.mean(list(theta.values()), axis=0), **theta}
    return fit, starts


def jobs(data, bounds, screen_path):
    for omit in FOLDS:
        fit, starts = fold_data(data, omit)
        cs = [data[c][0] for c in fit]
        targets = np.vstack([data[c][1] for c in fit])
        for method in ("relative", "log"):
            for seed, x0 in starts.items():
                yield omit, method, seed, x0, cs, targets, bounds, screen_path


def propose(job):
    """Use only the calibration cases, including for the starting vectors."""
    from _mivm_screen import screen
    omit, method, seed, x0, cs, targets, bounds, screen_path = job
    calls = failed = 0

    def residuals(x):
        nonlocal calls, failed
        calls += 1
        ratio = np.array([screen(x, c, screen_path) for c in cs])/targets
        if not (np.all(np.isfinite(ratio)) and np.all(ratio > 0)):
            failed += 1
            return np.full(targets.size, 100.)
        return (np.log(ratio) if method == "log" else ratio-1).ravel()

    res = least_squares(residuals, x0, bounds=tuple(bounds.T), diff_step=STEP,
                        x_scale=np.ptp(bounds, axis=1), max_nfev=BUDGET,
                        ftol=1e-6, xtol=1e-6, gtol=1e-6,
                        loss="soft_l1" if method == "relative" else "linear",
                        f_scale=SCALE if method == "relative" else 1.)
    return dict(omitted=omit, objective=method, start=seed, nfev=res.nfev,
                calls=calls, failed=failed, stop_code=res.status,
                screen_cost=float(res.cost), **coefficients(res.x))


def search(data, bounds, workers, path):
    from _mivm_screen import compile_screen
    with TemporaryDirectory() as temp:
        screen_path = compile_screen(temp)
        todo = list(jobs(data, bounds, screen_path))
        result = []
        with ProcessPoolExecutor(workers) as pool:
            for i, row in enumerate(pool.map(propose, todo), 1):
                print(f"{i}/{len(todo)}  omit={row['omitted']}  {row['objective']}  "
                      f"start={row['start']}  cost={row['screen_cost']:.5g}", flush=True)
                result.append(row)
        write_csv(path, result)
    return result


def metrics(rows, cases):
    if (len(rows) != len(cases) or {r["case"] for r in rows} != set(cases)
            or any(r["failure"] for r in rows)):
        raise ValueError("An incomplete or failed solve cannot enter a score")
    pred = np.array([[r["d43_um"], r["span_para_2022"]] for r in rows], dtype=float)
    obs = np.array([[r["d43_exp_um"], r["span_exp"]] for r in rows], dtype=float)
    mb = np.array([r["metal_balance_relative_error"] for r in rows], dtype=float)
    if not (np.all(np.isfinite([pred, obs])) and min(pred.min(), obs.min()) > 0
            and np.all(np.isfinite(mb)) and np.all((mb >= 0) & (mb <= 1e-5))):
        raise ValueError("Nonphysical or unbalanced solve")
    ratio = pred/obs
    ape = 100*abs(ratio-1)
    return dict(d43_mape_pct=float(ape[:, 0].mean()), span_mape_pct=float(ape[:, 1].mean()),
                joint_mape_pct=float(ape.mean()), log_rmse=float(np.sqrt(np.mean(np.log(ratio)**2))),
                max_ape_pct=float(ape.max()), max_metal_balance_error=float(mb.max()))


def checked_table(table, data, bounds):
    expected = {j[:3] for j in jobs(data, bounds, None)}
    found = {}
    for rec in table:
        key = tuple(rec[k] for k in ("omitted", "objective", "start"))
        if key not in expected or key in found:
            raise ValueError(f"Unexpected or duplicate endpoint {key}")
        found[key] = vector(rec, bounds)
    if set(found) != expected:
        raise ValueError("Incomplete set of search endpoints")
    return found


def select(candidates, objective):
    metric = {"relative": "joint_mape_pct", "log": "log_rmse"}[objective]
    eligible = [r for r in candidates if r["objective"] in (objective, "mean") and r["valid"]]
    if not eligible:
        raise ValueError("No complete PBM candidate for this fit")
    return min(eligible, key=lambda x: (x[metric], x["start"], x["objective"]))


def evaluate_group(pool, tasks):
    rows = list(pool.map(run_case, tasks))
    for rec, (_, _, row, _) in zip(rows, tasks, strict=True):
        rec["metal_feed_mol_L"] = float(row[8])
    return rows


def calibrate(data, bounds, endpoints, out, pool):
    """Select on fit cases only. The omitted PBM run happens after selection."""
    ex = get_experiments()
    candidates = checked_table(endpoints, data, bounds)
    fit_tasks, ids = [], []
    for omit in FOLDS:
        fit, starts = fold_data(data, omit)
        group = {("mean", "mean"): starts["mean"]}
        group.update({(objective, seed): x for (f, objective, seed), x in candidates.items() if f == omit})
        for (objective, seed), x in group.items():
            name = f"{omit}_{objective}_{seed}"
            ids.append((name, omit, objective, seed, x, fit))
            fit_tasks.extend((name, coefficients(x), ex[c], TOL) for c in fit)
    print(f"Scoring {len(ids)} candidates with {len(fit_tasks)} Python PBM runs...", flush=True)
    results = evaluate_group(pool, fit_tasks)
    write_csv(out/"calibration_runs.csv", results)
    by_fold = {f: [] for f in FOLDS}
    by_id = {}
    for name, omit, objective, seed, x, fit in ids:
        rows = [r for r in results if r["candidate"] == name]
        by_id[name] = rows
        row = dict(candidate=name, omitted=omit, objective=objective, start=seed, **coefficients(x))
        try:
            row.update(metrics(rows, fit), valid=True)
        except ValueError:
            row.update({k: "" for k in ("d43_mape_pct", "span_mape_pct", "joint_mape_pct",
                                         "log_rmse", "max_ape_pct", "max_metal_balance_error")}, valid=False)
        by_fold[omit].append(row)
    write_csv(out/"candidate_scores.csv", [r for rows in by_fold.values() for r in rows])
    winners = {f: select(group, "relative") for f, group in by_fold.items()}
    secondary = {f: select(group, "log") for f, group in by_fold.items()}
    write_csv(out/"chosen_by_fold.csv", [dict(criterion=key, **r) for key, chosen in
              (("joint_mape", winners), ("log_rmse", secondary)) for r in chosen.values()])
    for fold, winner in winners.items():
        print(f"{fold}  {winner['candidate']}  fit MAPE {winner['joint_mape_pct']:.3f}%", flush=True)
    return winners, secondary, by_id


def named(rows, name):
    return [dict(row, candidate=name) for row in rows]


def compare(data, bounds, winners, secondary, by_id, out, pool):
    ex = get_experiments()
    full = winners["all"]
    prior = next(r for r in read_csv(HERE/"mivm_span_candidates.csv") if r["candidate"] == "para_joint")
    p = coefficients(vector(prior, bounds))
    chosen = coefficients(vector(full, bounds))
    tasks = []
    for case in SERIES:
        # The omitted condition is never used in ranking for this fold.
        _, starts = fold_data(data, case)
        tasks.extend([("v5_joint", p, ex[case], TOL),
                      ("individual", coefficients(data[case][2]), ex[case], TOL),
                      ("omitted_mean", coefficients(starts["mean"]), ex[case], TOL),
                      ("omitted_fit", coefficients(vector(winners[case], bounds)), ex[case], TOL),
                      ("omitted_log", coefficients(vector(secondary[case], bounds)), ex[case], TOL),
                      ("strict", chosen, ex[case], STRICT),
                      ("strict_log", coefficients(vector(secondary["all"], bounds)), ex[case], STRICT)])
    other = evaluate_group(pool, tasks)
    write_csv(out/"diagnostic_runs.csv", other)
    groups = {k: [r for r in other if r["candidate"] == k] for k in
              ("v5_joint", "individual", "omitted_mean", "omitted_fit", "omitted_log", "strict", "strict_log")}
    groups.update(mirror_mean=named(by_id["all_mean_mean"], "mirror_mean"),
                  refined=named(by_id[full["candidate"]], "refined"),
                  log_fit=named(by_id[secondary["all"]["candidate"]], "log_fit"))
    summaries = {key: metrics(rows, SERIES) for key, rows in groups.items()}
    order = ("mirror_mean", "refined", "log_fit", "v5_joint", "individual",
             "omitted_mean", "omitted_fit", "omitted_log", "strict", "strict_log")
    write_csv(out/"metrics.csv", [dict(method=k, **summaries[k]) for k in order])
    write_csv(out/"comparison.csv", [r for k in order for r in groups[k]])
    write_csv(out/"joint_sets.csv", [dict(candidate=k, **coefficients(vector(groups[k][0], bounds)))
                                     for k in order[:4]])
    change = max(abs(float(rb[col])/float(ra[col])-1)*100
                 for a, b in (("refined", "strict"), ("log_fit", "strict_log"))
                 for ra, rb in zip(groups[a], groups[b], strict=True)
                 for col in ("d43_um", "span_para_2022"))
    if change > 0.1:
        raise ValueError(f"PBM tolerance check failed: maximum change = {change:g}%")
    return groups, summaries, change


def run(args):
    data, bounds = load_inputs(args.predictions)
    out = args.output
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("Choose a new or empty --output directory to keep earlier runs intact")
    if not args.refit:
        if sha256(ARCHIVE.read_bytes()).hexdigest() != FROZEN_ENDPOINTS:
            raise ValueError("The archived candidates changed. Restore the original CSV or use --refit.")
        if sha256(args.predictions.read_bytes()).hexdigest() != FROZEN_PREDICTIONS:
            raise ValueError("The fixed endpoints require the supplied V6 CSV. Otherwise use --refit.")
        if sha256(BOUNDS.read_bytes()).hexdigest() != FROZEN_BOUNDS:
            raise ValueError("The fixed endpoints require the supplied V6 bounds.")
    out.mkdir(parents=True, exist_ok=True)
    path = out/"search_endpoints.csv"
    if args.refit:
        table = search(data, bounds, args.workers, path)
    else:
        table = read_csv(ARCHIVE)
        write_csv(path, table)
    with ProcessPoolExecutor(args.workers) as pool:
        winners, secondary, by_id = calibrate(data, bounds, table, out, pool)
        groups, summaries, change = compare(data, bounds, winners, secondary, by_id, out, pool)
    summary = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                   mode="refit" if args.refit else "replay", model_fingerprint=model_fingerprint(),
                   predictions_sha256=sha256(args.predictions.read_bytes()).hexdigest(),
                   bounds_sha256=sha256(BOUNDS.read_bytes()).hexdigest(),
                   endpoints_sha256=sha256(path.read_bytes()).hexdigest(),
                   winner=winners["all"]["candidate"], log_winner=secondary["all"]["candidate"],
                   n_endpoints=len(table), rtol=TOL, strict_rtol=STRICT,
                   n_screen_calls=sum(int(t["calls"]) for t in table),
                   n_screen_rejected=sum(int(t["failed"]) for t in table),
                   n_pbm_calibration=sum(map(len, by_id.values())),
                   n_pbm_diagnostics=len(read_csv(out/"diagnostic_runs.csv")),
                   n_ineligible=sum(r["valid"] == "False" for r in read_csv(out/"candidate_scores.csv")),
                   screen_budget=BUDGET, screen_diff_step=STEP, relative_soft_l1_scale=SCALE,
                   n_budget_limited=sum(int(t["stop_code"]) == 0 for t in table),
                   n_budget_limited_selected=sum(int(t["stop_code"]) == 0 for t in table
                        if "_".join(str(t[k]) for k in ("omitted", "objective", "start"))
                        in {v["candidate"] for v in [*winners.values(), *secondary.values()]}),
                   max_strict_change_pct=change, methods=summaries)
    (out/"summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2)+"\n")
    if not args.no_plots:
        from plot_mivm_refinement import plot
        plot(groups, out)
    for method, row in summaries.items():
        print(f"{method:14}   diameter {row['d43_mape_pct']:6.2f}%   span {row['span_mape_pct']:6.2f}%")
    print(f"Results: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS)
    parser.add_argument("--refit", action="store_true", help="Repeat the optional accelerated search")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT/"results/mirror_group3_refined_v7")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    run(args)
