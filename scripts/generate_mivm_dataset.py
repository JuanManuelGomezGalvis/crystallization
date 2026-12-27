"""Generate six PBM rows per kinetic set, with a resumable SQLite checkpoint."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import csv
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile
import warnings

import numpy as np
import yaml

from run_mivm_pilot import (
    KINETIC_YAML_PATHS, MODEL, ROOT, SERIES, get_experiments, simulate,
)
from importScripts.exceptions import RealizabilityErr


DEFAULT_BOUNDS = Path(__file__).with_name("mivm_sampling_bounds.yml")
RTOLS = (1e-8, 1e-9)
MAX_EVALUATIONS = 12000
NUMERIC_ERRORS = (ValueError, RuntimeError, RuntimeWarning, ArithmeticError, RealizabilityErr)
PARAMETERS = tuple(KINETIC_YAML_PATHS)
DATA_COLUMNS = (
    "set_id", "case", "metal_feed_mol_L", "t_out_s", "d43_um",
    "span_lognormal", "span_para_2022", *(f"m{i}" for i in range(6)), *PARAMETERS, "rtol",
    "metal_balance_relative_error", "ode_evaluations", "solver_seconds",
)
ATTEMPT_COLUMNS = ("set_id", "status", *PARAMETERS, "failed_case", "numerical_notes")


def read_bounds(path):
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if set(raw) != set(PARAMETERS):
        raise ValueError(f"{path} must specify exactly {', '.join(PARAMETERS)}")
    bounds = np.asarray([raw[name] for name in PARAMETERS], dtype=float)
    if bounds.shape != (len(PARAMETERS), 2) or not np.all(np.isfinite(bounds)):
        raise ValueError(f"{path}: each parameter needs two finite limits")
    if np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError(f"{path}: each lower limit must be below its upper limit")
    if bounds[0, 1] <= bounds[2, 0] or bounds[1, 1] <= bounds[3, 0]:
        raise ValueError(f"{path}: the limits allow no k1 > k2 and B1 > B2 combinations")
    return bounds


def model_fingerprint():
    files = [
        Path(__file__), Path(__file__).with_name("run_mivm_pilot.py"),
        MODEL / "caseSetup.yml", MODEL / "constants/constantDict.yml",
        ROOT / "data/MIVM_exp_data.ods", ROOT / "data/MIVM_turb_data.ods",
        *sorted((MODEL / "importScripts").rglob("*.py")),
    ]
    digest = sha256()
    for path in files:
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def sample(seed, set_id, bounds):
    rng = np.random.default_rng(np.random.SeedSequence([seed, set_id]))
    values = rng.uniform(bounds[:, 0], bounds[:, 1])
    return dict(zip(PARAMETERS, map(float, values)))


def evaluate(task):
    set_id, theta, cases = task
    notes = []
    attempt = {"set_id": set_id, **theta, "status": "rejected", "failed_case": ""}
    if theta["k1"] <= theta["k2"] or theta["B1"] <= theta["B2"]:
        attempt["numerical_notes"] = "Nucleation ordering failed"
        return attempt, []

    rows = []
    for case in SERIES:
        for tolerance in RTOLS:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", category=RuntimeWarning)
                    result = simulate(cases[case], tolerance, theta, MAX_EVALUATIONS)
            except NUMERIC_ERRORS as exc:
                message = " ".join(str(exc).split())
                notes.append(f"{case} rtol={tolerance:g}: {type(exc).__name__}: {message}")
            else:
                rows.append({
                    "set_id": set_id, "case": case,
                    "metal_feed_mol_L": result["metal_feed_mol_L"],
                    "t_out_s": result["t_out_s"], "d43_um": result["d43_pbm_um"],
                    "span_lognormal": result["span_lognormal_pilot"],
                    "span_para_2022": result["span_para_2022"],
                    **{f"m{i}": result[f"m{i}"] for i in range(6)}, **theta,
                    "rtol": tolerance,
                    "metal_balance_relative_error": result["metal_balance_relative_error"],
                    "ode_evaluations": result["ode_evaluations"],
                    "solver_seconds": result["solver_seconds"],
                })
                break
        else:
            attempt.update(failed_case=case, numerical_notes=" | ".join(notes))
            return attempt, []

    attempt.update(status="accepted", numerical_notes=" | ".join(notes))
    return attempt, rows


def initialize_checkpoint(db, settings):
    db.execute("CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY, settings TEXT NOT NULL)")
    db.execute("""CREATE TABLE IF NOT EXISTS attempts (
        set_id INTEGER PRIMARY KEY, status TEXT NOT NULL,
        attempt_json TEXT NOT NULL, results_json TEXT NOT NULL
    )""")
    record = json.dumps(settings, sort_keys=True)
    with db:
        db.execute("INSERT OR IGNORE INTO metadata VALUES (1, ?)", (record,))
    saved, = db.execute("SELECT settings FROM metadata WHERE id = 1").fetchone()
    if saved != record:
        raise ValueError("Checkpoint settings or PBM inputs changed. Use a new --output directory.")


def progress(db):
    last, accepted = db.execute("""
        SELECT COALESCE(MAX(set_id), 0), COUNT(CASE WHEN status = 'accepted' THEN 1 END)
        FROM attempts
    """).fetchone()
    return last, accepted


def save_attempt(db, attempt, rows):
    with db:
        db.execute("INSERT OR IGNORE INTO attempts VALUES (?, ?, ?, ?)", (
            attempt["set_id"], attempt["status"],
            json.dumps(attempt, allow_nan=False), json.dumps(rows, allow_nan=False),
        ))


def write_csv(path, columns, rows):
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False,
    ) as handle:
        temp_path = Path(handle.name)
        try:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
            handle.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def export_checkpoint(db, output_dir):
    records = list(db.execute("SELECT attempt_json, results_json FROM attempts ORDER BY set_id"))
    write_csv(output_dir / "sampling_attempts.csv", ATTEMPT_COLUMNS,
              (json.loads(attempt) for attempt, _ in records))
    write_csv(output_dir / "mivm_dataset.csv", DATA_COLUMNS,
              (row for _, results in records for row in json.loads(results)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=12, help="Total accepted sets to retain.")
    parser.add_argument("--max-attempts", type=int, default=24, help="Total candidate IDs to try.")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--bounds", type=Path, default=DEFAULT_BOUNDS)
    parser.add_argument("--output", type=Path, default=Path("results/mivm_para_dataset"))
    args = parser.parse_args()
    if args.target < 1 or args.max_attempts < args.target or args.workers < 1 or args.seed < 0:
        parser.error("Use positive target/workers, max-attempts >= target and a nonnegative seed")
    bounds = read_bounds(args.bounds)
    cases = get_experiments()
    if set(cases) != set(SERIES):
        raise ValueError("The experimental table does not contain all six project cases")
    settings = {
        "seed": args.seed, "cases": SERIES, "parameter_names": PARAMETERS,
        "bounds": bounds.tolist(), "rtols": RTOLS, "max_evaluations": MAX_EVALUATIONS,
        "model_fingerprint": model_fingerprint(),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(args.output / "checkpoint.sqlite3")) as db:
        initialize_checkpoint(db, settings)
        last_id, accepted = progress(db)
        print(f"Checkpoint: {accepted} sets retained, {last_id} attempted", flush=True)
        try:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                while accepted < args.target and last_id < args.max_attempts:
                    wave = min(args.workers, args.target - accepted, args.max_attempts - last_id)
                    tasks = [
                        (set_id, sample(args.seed, set_id, bounds), cases)
                        for set_id in range(last_id + 1, last_id + wave + 1)
                    ]
                    for attempt, rows in pool.map(evaluate, tasks):
                        save_attempt(db, attempt, rows)
                        print(f"Set {attempt['set_id']}: {attempt['status']}"
                              f" {attempt['failed_case']}", flush=True)
                    last_id, accepted = progress(db)
        finally:
            export_checkpoint(db, args.output)
        print(f"Retained {accepted} of {last_id} attempts in {args.output}", flush=True)
        return 0 if accepted >= args.target else 1


if __name__ == "__main__":
    raise SystemExit(main())
