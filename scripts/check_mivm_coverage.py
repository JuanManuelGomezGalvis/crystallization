"""Check pilot coverage and a necessary quantile bound using the exported CSV."""

import argparse
from collections import defaultdict
import csv
from math import asinh, expm1, isfinite, sqrt
from pathlib import Path
from statistics import NormalDist

from run_mivm_pilot import SERIES, KINETIC_YAML_PATHS, get_experiments


def span_bound(span):
    """Bound the span for any volume PSD preserving the PBM mean and variance.

    Recover CV from the pilot lognormal span (rounded to 7 decimal places).
    For any nonnegative quantile function Q with median > 0 and span s,
    take w = -10, -s/0.4, 0, 10 on the four intervals partitioned by
    0, 0.1, 0.5, 0.9, 1. Then E[w Q] >= Q90 - Q10 - s Q50 = 0.
    E[w] = -s, Var(w) = 20 + 1.5 s^2. Cauchy-Schwarz therefore gives
    s <= CV sqrt(20 + 1.5 s^2). This necessary test cannot prove a fit.
    """
    sigma = asinh((span + 5e-8)/2) / NormalDist().inv_cdf(0.9)
    cv2 = expm1(sigma**2)
    if 1.5*cv2 >= 1:
        return float("inf")
    return sqrt(20*cv2/(1 - 1.5*cv2))


def measurements(text):
    return [float(v) for v in text.replace(",", ".").split("/")]


def check(path):
    groups = defaultdict(dict)
    theta = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key, case = row["set_id"], row["case"]
            values = tuple(float(row[p]) for p in KINETIC_YAML_PATHS)
            if theta.setdefault(key, values) != values or case in groups[key]:
                raise ValueError(f"Duplicate case or inconsistent parameters for set {key}")
            d, s = float(row["d43_um"]), float(row["span_lognormal"])
            if not (isfinite(d) and d > 0 and isfinite(s) and s >= 0):
                raise ValueError(f"Invalid outlet metrics for {key}, {case}")
            groups[key][case] = d, s
    if not groups or any(set(g) != set(SERIES) for g in groups.values()):
        raise ValueError("Expected complete sets of six conditions")
    experiments = get_experiments()
    for case in SERIES:
        exp_d, exp_s = experiments[case][13:15]
        d, s = zip(*(g[case] for g in groups.values()))
        upper = [span_bound(v) for v in s]
        yield dict(case=case, sets=len(groups), d43_min_um=min(d), d43_max_um=max(d),
                   d43_exp_um=exp_d, d43_in_range=all(min(d) <= x <= max(d)
                                                       for x in measurements(exp_d)),
                   span_min=min(s), span_max=max(s), span_exp=exp_s,
                   span_in_range=all(min(s) <= x <= max(s) for x in measurements(exp_s)),
                   max_span_upper_bound=max(upper),
                   sets_not_excluded_by_bound=sum(v >= max(measurements(exp_s)) for v in upper))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = list(check(args.dataset))
    output = args.output or args.dataset.with_name("coverage_mivm.csv")
    if output.resolve() == args.dataset.resolve():
        parser.error("Choose an output path distinct from the dataset")
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row["case"], "max lognormal span", row["span_max"],
              "experimental", row["span_exp"], "upper bound", round(row["max_span_upper_bound"], 4))


if __name__ == "__main__":
    main()
