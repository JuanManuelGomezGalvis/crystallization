"""Sensitivity only. Reconstruct the volume CDF of outlet branches after V8 selection."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

from run_mivm_pilot import SERIES, span_para_from_moments


def volume_quantiles(parts):
    """Match m0, m3 and m4 separately for each lognormal and mix by solid volume."""
    shares = np.array([float(b["volume_share"]) for b in parts])
    rows = np.array([[float(b[f"m{i}"]) for i in range(6)] for b in parts])
    if (len(parts) not in (1, 2) or not np.all(np.isfinite(rows)) or rows.min() <= 0
            or not np.allclose(shares, 1/len(parts), rtol=1e-12, atol=0)):
        raise ValueError("Invalid moments or branch weights")
    sigma = np.arcsinh(np.array([span_para_from_moments(m) for m in rows])/2)/ndtri(.9)
    if np.any(sigma <= 0):
        raise ValueError("Expected a non-degenerate lognormal for this diagnostic")
    mu = np.log(1e6*rows[:, 4]/rows[:, 3]) - .5*sigma**2
    weights = shares*rows[:, 3]
    weights /= weights.sum()
    lo, hi = min(mu-10*sigma), max(mu+10*sigma)

    def diameter(p):
        return np.exp(brentq(lambda z: weights @ ndtr((z-mu)/sigma) - p, lo, hi))

    return tuple(diameter(p) for p in (.1, .5, .9))


def read(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def write(path, rows):
    with path.open("w", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check(directory):
    by_key = defaultdict(list)
    for r in read(directory/"branches.csv"):
        by_key[r["method"], r["omitted"], r["case"]].append(r)
    diagnostics, grouped = [], defaultdict(list)
    for r in read(directory/"predictions.csv"):
        branches = by_key[r["recipe"], r["omitted"], r["case"]]
        if len(branches) != (2 if float(r["spread"]) else 1):
            raise ValueError("Missing or repeated trajectory")
        q10, q50, q90 = volume_quantiles(branches)
        observed, pooled = float(r["span_exp"]), float(r["span_para_2022"])
        mixture = (q90-q10)/q50
        diagnostics.append(dict(evaluation=r["evaluation"], method=r["method"], recipe=r["recipe"],
                                case=r["case"], span_exp=observed, span_pooled=pooled,
                                span_mixture=mixture, mixture_d10_um=q10, mixture_d50_um=q50,
                                mixture_d90_um=q90))
        grouped[r["evaluation"], r["method"]].append((r["case"], observed, pooled, mixture))
    results = []
    for (mode, method), group in grouped.items():
        if sorted(r[0] for r in group) != list(SERIES):
            raise ValueError("Incomplete six-case diagnostic")
        x = np.array([r[1:] for r in group])
        pooled, mixture = np.mean(np.abs(x[:, 1:]/x[:, :1]-1)*100, axis=0)
        results.append(dict(evaluation=mode, method=method, pooled_span_mape_pct=pooled,
                            mixture_span_mape_pct=mixture))
    write(directory/"span_sensitivity.csv", diagnostics)
    write(directory/"span_sensitivity_metrics.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    check(parser.parse_args().directory)
