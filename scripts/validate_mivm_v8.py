"""Group 3. Replay common kinetic vectors and a nested concentration holdout study."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np
import scipy

from _mivm_screen import V6_MODEL, compile_screen
from generate_mivm_dataset import model_fingerprint
from mivm_mixing import (factors, omitted_cases, propose, python_case, training_inputs,
                         unmixed_fraction)
from refine_mivm import (ARCHIVE, BOUNDS, FOLDS, FROZEN_BOUNDS, FROZEN_ENDPOINTS,
                         FROZEN_PREDICTIONS, PREDICTIONS, ROOT, SERIES, STRICT, TOL,
                         coefficients, get_experiments, load_inputs, metrics, read_csv,
                         vector, write_csv)

HERE = Path(__file__).resolve().parent
ENDPOINTS = HERE / "mivm_v8_endpoints.csv"
FROZEN = "8a5fd378a207832ac11beefd7bbfd08ce5bdab55bde137f18cb405e2a1638023"
DEFAULT_OUT = ROOT / "results/mirror_group3_v8"
PAIRS = tuple("+".join(cs) for cs in combinations(SERIES, 2))
GRID = {f"s{s:02}_r{p}": (s/100., "log", p) for s in (0, 50, 60) for p in (1, 4)}
DIAGNOSTICS = {"s60_fit": (.6, "relative", 0), "s60_log": (.6, "log", 0)}
MODELS = {**GRID, **DIAGNOSTICS}
REFERENCES = ("v6_mean", "v7_fit", "v7_log", "s60_mean")


def jobs(data, bounds, path):
    for omit in (*FOLDS, *PAIRS):
        for name, (spread, loss, penalty) in MODELS.items():
            if omit in PAIRS and name not in GRID:
                continue
            for start in (("mean", "low", "high") if name in GRID else ("mean",)):
                inputs = training_inputs(data, omit, start)
                yield name, omit, spread, loss, penalty, start, inputs, bounds, path


def search(data, bounds, workers, out):
    with TemporaryDirectory() as temp:
        path = compile_screen(temp)
        todo = list(jobs(data, bounds, path))
        rows = []
        with ProcessPoolExecutor(workers) as pool:
            for i, row in enumerate(pool.map(propose, todo), 1):
                rows.append(row)
                if i % 10 == 0 or i == len(todo):
                    print(f"Screened {i}/{len(todo)} fits", flush=True)
                    write_csv(out / "search.csv", rows)
    return rows


def selected(rows, data, bounds):
    """Check all endpoints before ranking starts by their own retained-data cost."""
    specs = {(n, o, start): (s, l, p) for n, o, s, l, p, start, *_ in jobs(data, bounds, None)}
    best = {}
    for r in rows:
        name, omit, start = (r[k] for k in ("method", "omitted", "start"))
        if specs.pop((name, omit, start), None) != (float(r["spread"]), r["loss"], float(r["penalty"])):
            raise ValueError(f"Unknown, mismatched or duplicate endpoint {name}/{omit}/{start}")
        vector(r, bounds)
        cost = float(r["screen_cost"])
        if not 0 <= cost < 100 or int(r["stop_code"]) <= 0:
            continue
        key = name, omit
        if key not in best or (cost, start) < (float(best[key]["screen_cost"]), best[key]["start"]):
            best[key] = r
    if specs or len(best) != len(MODELS)*len(FOLDS) + len(GRID)*len(PAIRS):
        raise ValueError("Incomplete search or a fit without a converged start")
    return best


# Identifiers from the V7 Python ranking (chosen_by_fold.csv). No V8 re-ranking.
V7_STARTS = {
    "v7_fit": ("relative", ("P004", "P007", "P004", "P004", "P004", "P004", "P004")),
    "v7_log": ("log", ("mean", "P007", "P004", "P004", "mean", "P004", "P007")),
}


def all_vectors(data, bounds, best):
    v7 = {(r["omitted"], r["objective"], r["start"]): vector(r, bounds) for r in read_csv(ARCHIVE)}
    vectors = {key: (float(row["spread"]), vector(row, bounds)) for key, row in best.items()}
    for i, omit in enumerate(FOLDS):
        mean = training_inputs(data, omit)[0]
        vectors["v6_mean", omit] = 0., mean
        vectors["s60_mean", omit] = .6, mean
        for tag, (loss, starts) in V7_STARTS.items():
            vectors[tag, omit] = 0., v7[omit, loss, starts[i]]
    return vectors


def requests(vectors, names, folds, tolerance):
    ex = get_experiments()
    for name in names:
        for omit in folds:
            spread, x = vectors[name, omit]
            for c in omitted_cases(omit) or SERIES:
                yield name, omit, spread, x, ex[c], tolerance


def inner_case(task):
    """Retry a capped inner solve once, then retain a failed prediction explicitly."""
    name, omit, spread, x, row, rtol = task
    if omit not in PAIRS or row[1] not in omitted_cases(omit):
        raise ValueError("Inner evaluation needs an omitted pair and one of its members")
    errors = []
    for tol in (rtol, STRICT):
        try:
            prediction, parts = python_case((*task[:-1], tol))
            return dict(**prediction, attempts=len(errors)+1, notes=" | ".join(errors)), parts
        except RuntimeError as exc:
            if "exceeded" not in str(exc) or "PBM evaluations" not in str(exc):
                raise
            errors.append(f"rtol={tol:g} {exc}")
    from validate_mivm_search import observed
    return (dict(method=name, omitted=omit, case=row[1], rtol=STRICT,
                 metal_feed_mol_L=float(row[8]), spread=spread,
                 d43_exp_um=observed(row[13]), span_exp=observed(row[14]),
                 d43_um="", span_para_2022="", d43_error_pct="", span_error_pct="",
                 metal_balance_relative_error="", failure="evaluation limit", **coefficients(x),
                 attempts=len(errors), notes=" | ".join(errors)), [])


def evaluate(pool, tasks, *, inner=False):
    rows, branches = [], []
    for row, parts in pool.map(inner_case if inner else python_case, tasks):
        rows.append(row)
        branches.extend(parts)
    return rows, branches


def pair_id(a, b):
    if a == b or a not in SERIES or b not in SERIES:
        raise ValueError("Expected distinct Group 3 cases")
    return "+".join(c for c in SERIES if c in (a, b))


def index_rows(rows):
    by_key = {}
    for row in rows:
        key = row["method"], row["omitted"], row["case"]
        if key in by_key:
            raise ValueError(f"Duplicate result {key}")
        by_key[key] = row
    return by_key


def pick(index, outer):
    """Select a recipe from predictions on training cases only.

    For a held-out case A, every inner prediction for B was trained with
    BOTH A and B absent. The 'all' choice uses six ordinary holdouts.
    """
    if outer not in FOLDS:
        raise ValueError("Invalid outer omission")
    cases = [c for c in SERIES if c != outer]
    ranking = []
    for method in GRID:
        rows = [index[method, c if outer == "all" else pair_id(outer, c), c] for c in cases]
        failed = [r["case"] for r in rows if r["failure"]]
        result = dict(outer=outer, method=method, n=len(cases)-len(failed),
                      failed_cases="+".join(failed))
        if failed:
            # Never score an incomplete subset as if it covered all five conditions.
            result.update(d43_mape_pct="", span_mape_pct="", joint_mape_pct="",
                          log_rmse="", max_ape_pct="", max_metal_balance_error="")
        else:
            result.update(metrics(rows, cases))
        ranking.append(result)
    eligible = [r for r in ranking if not r["failed_cases"]]
    if not eligible:
        raise ValueError(f"No complete candidate for {outer}")
    chosen = min(eligible, key=lambda r: (r["joint_mape_pct"], r["method"]))["method"]
    return chosen, [dict(**r, selected=(r["method"] == chosen)) for r in ranking]


def summarize(rows, names, choices):
    index = index_rows(rows)
    summary, predictions = [], []
    for mode in ("fit", "held_out"):
        for method in names:
            group = []
            for c in SERIES:
                omission = "all" if mode == "fit" else c
                source = choices[omission] if method == "nested" else method
                row = index[source, omission, c]
                group.append(dict(evaluation=mode, **{**row, "method": method}, recipe=source))
            summary.append(dict(evaluation=mode, method=method, **metrics(group, SERIES)))
            predictions.extend(group)
    return summary, predictions


def numerical_check(rows, strict):
    a, b = index_rows(rows), index_rows(strict)
    if a.keys() != b.keys() or not a:
        raise ValueError("Mismatched or missing tolerance runs")
    changes = []
    for key in a:
        for col in ("d43_um", "span_para_2022"):
            lo, hi = float(a[key][col]), float(b[key][col])
            if not (np.all(np.isfinite([lo, hi])) and min(lo, hi) > 0):
                raise ValueError("Invalid tolerance run")
            changes.append(100*abs(hi/lo-1))
    if max(changes) > .1:
        raise ValueError(f"Tolerance check failed ({max(changes):.4g}%)")
    return max(changes)


def check_source(path, expected):
    digest = sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"Unexpected {path.name}. Restore the archived Group 3 inputs.")
    return digest


def run(args):
    out = args.output
    if args.workers < 1:
        raise ValueError("Expected at least one worker")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("Choose a new or empty output directory")
    if model_fingerprint() != V6_MODEL:
        raise ValueError("PBM or Group 3 data changed since V6")
    for path, digest in ((ARCHIVE, FROZEN_ENDPOINTS), (BOUNDS, FROZEN_BOUNDS),
                         (PREDICTIONS, FROZEN_PREDICTIONS)):
        check_source(path, digest)
    data, bounds = load_inputs()
    out.mkdir(exist_ok=True, parents=True)
    if args.refit:
        table = search(data, bounds, args.workers, out)
    else:
        check_source(ENDPOINTS, FROZEN)
        table = read_csv(ENDPOINTS)
        write_csv(out / "search.csv", table)
    best = selected(table, data, bounds)
    write_csv(out / "selected_starts.csv", list(best.values()))
    vectors = all_vectors(data, bounds, best)
    names = [*REFERENCES, *MODELS]
    print("Replaying each six-case fit and each separate holdout in the Python PBM...", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        outer, parts = evaluate(pool, requests(vectors, names, FOLDS, TOL))
        write_csv(out / "fixed_runs.csv", outer)
        print("Replaying all inner holdouts from four-case fits...", flush=True)
        inner, subparts = evaluate(pool, requests(vectors, GRID, PAIRS, TOL), inner=True)
        write_csv(out / "inner_runs.csv", inner)
        write_csv(out / "branches.csv", parts + subparts)
        choices, ranking = {}, []
        idx = index_rows(outer + inner)
        for omit in FOLDS:
            choice, scores = pick(idx, omit)
            ranking.extend(scores)
            choices[omit] = choice
        write_csv(out / "inner_scores.csv", ranking)
        summary, predictions = summarize(outer, [*names, "nested"], choices)
        print(f"Selected from six holdouts: {choices['all']}. Checking tighter tolerances...", flush=True)
        strict, strict_parts = evaluate(pool, requests(vectors, names, FOLDS, STRICT))
        write_csv(out / "strict.csv", strict)
        change = numerical_check(outer, strict)
    write_csv(out / "metrics.csv", summary)
    write_csv(out / "predictions.csv", predictions)
    write_csv(out / "common_vectors.csv", [
        dict(method=m, spread=vectors[m, "all"][0], **coefficients(vectors[m, "all"][1])) for m in names])
    report = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  mode="refit" if args.refit else "replay", model=V6_MODEL, neural_sha256=FROZEN_PREDICTIONS,
                  bounds_sha256=FROZEN_BOUNDS, endpoints_sha256=sha256((out/"search.csv").read_bytes()).hexdigest(),
                  proposals=len(table), nonconverged=sum(int(r["stop_code"]) <= 0 for r in table),
                  grid=list(GRID), selection=choices, fixed_predictions=len(outer), inner_predictions=len(inner),
                  python_branches_in_valid_predictions=len(parts)+len(subparts)+len(strict_parts),
                  inner_retries=sum(r["attempts"]-1 for r in inner),
                  inner_failures=sum(bool(r["failure"]) for r in inner), rtol=TOL, strict_rtol=STRICT,
                  max_change_pct=change, max_balance_error=max(float(r["metal_balance_relative_error"])
                      for r in parts + subparts + strict_parts),
                  unmixed_at_outlet={str(f): unmixed_fraction(f) for f in (.4, .5, 1., 1.5, 1.6)})
    (out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    for row in summary:
        print(f"{row['evaluation']:9} {row['method']:10}  d43 {row['d43_mape_pct']:6.2f}%  "
              f"span {row['span_mape_pct']:6.2f}%  joint {row['joint_mape_pct']:6.2f}%")
    if not args.no_plots:
        from plot_mivm_v8 import plot
        plot(out)
    print(f"Results: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--refit", action="store_true", help="Repeat the optional C++ search")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--no-plots", action="store_true")
    run(parser.parse_args())
