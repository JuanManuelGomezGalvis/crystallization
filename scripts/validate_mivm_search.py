"""Re-run a CSV of kinetic candidates with the corrected Python PBM."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import math
from pathlib import Path
from statistics import mean
import warnings

from generate_mivm_dataset import NUMERIC_ERRORS, PARAMETERS, MAX_EVALUATIONS
from run_mivm_pilot import SERIES, get_experiments, simulate


def observed(text):
    return mean(float(x.strip().replace(",", ".")) for x in text.split("/"))


def run_case(task):
    name, theta, row, rtol = task
    out = dict(candidate=name, case=row[1], rtol=rtol, **theta,
               d43_exp_um=observed(row[13]), span_exp=observed(row[14]),
               d43_um="", span_lognormal="", span_para_2022="", d43_error_pct="", span_error_pct="", legacy_span_error_pct="",
               metal_balance_relative_error="", log_mse="", failure="")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", category=RuntimeWarning)
            run = simulate(row, rtol, theta, MAX_EVALUATIONS)
        d, s = float(run["d43_pbm_um"]), float(run["span_para_2022"])
        rd, rs = d/out["d43_exp_um"], s/out["span_exp"]
        out.update(d43_um=d, span_lognormal=run["span_lognormal_pilot"], span_para_2022=s,
                   legacy_span_error_pct=100*(run["span_lognormal_pilot"]/out["span_exp"]-1),
                   d43_error_pct=100*(rd-1),
                   span_error_pct=100*(rs-1),
                   metal_balance_relative_error=run["metal_balance_relative_error"])
        if not (math.isfinite(rd) and math.isfinite(rs) and min(rd, rs) > 0):
            raise ValueError("Nonpositive or nonfinite metric in log objective")
        out["log_mse"] = (math.log(rd)**2 + math.log(rs)**2)/2
    except NUMERIC_ERRORS as exc:
        out["failure"] = " ".join(str(exc).split())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("mivm_candidates.csv"))
    parser.add_argument("--candidate", default="all")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument("--output", type=Path, default=Path("results/mivm_search/validation.csv"))
    args = parser.parse_args()
    if args.workers < 1 or not math.isfinite(args.rtol) or args.rtol <= 0:
        parser.error("Choose positive workers and rtol")
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different files")
    candidates = {}
    with args.input.open(encoding="utf-8", newline="") as src:
        for record in csv.DictReader(src):
            name = record["candidate"]
            if args.candidate not in ("all", name):
                continue
            theta = {key: float(record[key]) for key in PARAMETERS}
            if name in candidates or not name or not all(map(math.isfinite, theta.values())):
                parser.error(f"Invalid candidate {name}")
            if theta["k1"] <= theta["k2"] or theta["B1"] <= theta["B2"]:
                parser.error(f"Invalid nucleation ordering for {name}")
            candidates[name] = theta
    if not candidates:
        parser.error("No candidates matched")
    ex = get_experiments()
    tasks = [(name, th, ex[c], args.rtol) for name, th in candidates.items() for c in SERIES]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.workers) as pool, args.output.open("w", newline="") as dst:
        writer, rows = None, []
        for row in pool.map(run_case, tasks):
            if writer is None:
                writer = csv.DictWriter(dst, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            rows.append(row)
            if len(rows) == len(SERIES):
                dst.flush()
                if any(r["failure"] for r in rows):
                    print(row["candidate"], "incomplete, excluded from ranking", flush=True)
                else:
                    score = math.sqrt(mean(r["log_mse"] for r in rows))
                    print(row["candidate"], "RMS log ratio", round(score, 6), flush=True)
                rows = []


if __name__ == "__main__":
    main()
