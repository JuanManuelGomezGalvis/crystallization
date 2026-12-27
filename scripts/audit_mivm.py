"""Reproduce the MIVM sensitivity checks with fixed nominal kinetics."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import math
from pathlib import Path
import warnings

from run_mivm_pilot import SERIES, get_experiments, simulate, zeroDModel


def variable_cphi(k, eps, nu):
    """Woo et al., Crystal Growth & Design 9 (2009), p. 157, Eq. 10.

    This sensitivity variant includes the constant term a0. Para et al.
    (2022), Eq. 4, print a sum starting at n=1. Keep the course default
    in the dataset generator pending clarification of the convention.
    """
    re_local = k / math.sqrt(eps * nu)
    if re_local < 0.2:
        raise ValueError("Local Reynolds number outside the correlation domain")
    x = math.log10(re_local)
    return 0.4903 + x*(0.6015 + x*(0.5851 + x*(0.09472 + x*(
        -0.3903 + x*(0.1461 - x*0.01604)))))


class DiagnosticModel(zeroDModel):
    def __init__(self, *args, variant):
        super().__init__(*args)
        self.variant = variant
        if variant == "no_aggregation":
            self.aggregation.clear()
        elif variant == "brownian_only":
            del self.aggregation["Hydrodynamic"]
        elif variant == "turbulent_only":
            del self.aggregation["Brownian"]

    def mixing_rate(self, k_turb, epsilon):
        if self.variant == "variable_cphi" and k_turb > 0 and epsilon > 0:
            return 0.25 * variable_cphi(k_turb, epsilon, self.aggrEfficiency.nu) * epsilon / k_turb
        rate = super().mixing_rate(k_turb, epsilon)
        return rate * {"half_rate": 0.5, "double_rate": 2.0}.get(self.variant, 1.0)


VARIANTS = ("nominal", "strict", "no_aggregation", "brownian_only",
            "turbulent_only", "half_rate", "double_rate", "variable_cphi")


def evaluate(task):
    row, variant = task
    tolerance = 1e-9 if variant == "strict" else 1e-8
    with warnings.catch_warnings():
        warnings.simplefilter("error", category=RuntimeWarning)
        result = simulate(row, tolerance, max_evaluations=12000,
                          model_type=partial(DiagnosticModel, variant=variant))
    return {"variant": variant, "rtol": tolerance, **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*SERIES, "low", "all"), default="low")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("audit_mivm.csv"))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    cases = {"low": SERIES[:2], "all": SERIES}.get(args.case, (args.case,))
    experiments = get_experiments()
    tasks = [(experiments[case], variant) for case in cases for variant in VARIANTS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(evaluate, tasks))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    for result in results:
        print(result["case"], result["variant"], result["d43_pbm_um"],
              result["span_lognormal_pilot"])


if __name__ == "__main__":
    main()
