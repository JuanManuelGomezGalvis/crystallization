"""Run the 70 mL/min MIVM pilot without overwriting the course example."""

import argparse
from contextlib import redirect_stdout
import csv
import io
from pathlib import Path
from statistics import NormalDist
import sys
import time
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from scipy.integrate import solve_ivp
import yaml


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "PBMmodel"
sys.path.insert(0, str(MODEL))

from importScripts.init_run import initializer
from importScripts.momentCalc import adaptiveWheeler
from importScripts.NiMnCoHydroxidePrec import zeroDModel


SERIES = ("P004", "P007", "P011", "P014", "P018", "P021")
KINETIC_YAML_PATHS = {
    "k1": ("nucleation", "k1"),
    "B1": ("nucleation", "B1"),
    "k2": ("nucleation", "k2"),
    "B2": ("nucleation", "B2"),
    "kg": ("growth", "K"),
    "CT": ("aggregation", "Hydrodynamic", "C_adjust"),
    "Ap": ("aggrEfficiency", "A"),
}
OFFICE = "urn:oasis:names:tc:opendocument:xmlns:office:1.0"
TABLE = "urn:oasis:names:tc:opendocument:xmlns:table:1.0"
TEXT = "urn:oasis:names:tc:opendocument:xmlns:text:1.0"
NAMESPACES = {"o": OFFICE, "t": TABLE, "x": TEXT}


class QuietOutput(io.TextIOBase):
    def write(self, text):
        return len(text)


def read_ods_rows(path, sheet_name, column_count):
    with ZipFile(path) as ods:
        document = ET.fromstring(ods.read("content.xml"))
    tables = document.findall("o:body/o:spreadsheet/t:table", NAMESPACES)
    sheet = next((t for t in tables if t.get(f"{{{TABLE}}}name") == sheet_name), None)
    if sheet is None:
        raise ValueError(f"{path.name}: sheet {sheet_name!r} not found")

    for row in sheet.findall("t:table-row", NAMESPACES):
        values = []
        for cell in row:
            if cell.tag not in (f"{{{TABLE}}}table-cell", f"{{{TABLE}}}covered-table-cell"):
                continue
            value = cell.get(f"{{{OFFICE}}}value")
            if value is None:
                value = " ".join(
                    "".join(p.itertext()) for p in cell.findall("x:p", NAMESPACES)
                ).strip()
            count = int(cell.get(f"{{{TABLE}}}number-columns-repeated", "1"))
            values.extend([value] * min(count, column_count - len(values)))
            if len(values) == column_count:
                break
        yield values + [""] * (column_count - len(values))


def get_experiments():
    rows = read_ods_rows(ROOT / "data/MIVM_exp_data.ods", "MIVM_exp_data", 15)
    return {row[1]: row for row in rows if row[1] in SERIES}


def get_profile(sheet_name, end_time):
    rows = read_ods_rows(ROOT / "data/MIVM_turb_data.ods", sheet_name, 5)
    points = []
    for row in rows:
        try:
            point = (float(row[3]), float(row[4]))  # Columns D:E, 70 mL/min.
        except ValueError:
            continue
        points.append(point)
    if len(points) < 2:
        raise ValueError(f"{sheet_name}: no usable 70 mL/min CFD profile")
    profile = np.asarray(points, dtype=float).T
    if not np.all(np.isfinite(profile)) or np.any(np.diff(profile[0]) <= 0):
        raise ValueError(f"{sheet_name}: invalid or unordered CFD data")
    if np.any(profile[1] < 0) or profile[0, -1] < end_time:
        raise ValueError(f"{sheet_name}: CFD profile does not cover a valid outlet")
    return profile


def case_inputs(row):
    flow = float(row[5])
    residence_time = float(row[7]) / 1000
    metal, naoh, nh3 = map(float, row[8:11])
    if flow != 70 or row[12] != "1:0.5":
        raise ValueError(f"{row[1]} is outside the 70 mL/min, 1:0.5 series")

    config = yaml.safe_load((MODEL / "caseSetup.yml").read_text())
    config["finalTimes"] = [residence_time]
    config["initialCond"]["concentrations"] = {
        "type": "userDefined",
        "Ni": 0.8 * metal / 4,
        "Mn": 0.1 * metal / 4,
        "Co": 0.1 * metal / 4,
        "NH3": nh3 / 4,
        "NaOH": naoh / 2,
    }
    config["operatingCond"]["flowrate"] = {
        "metals": flow / 4, "NH3": flow / 4, "NaOH": flow / 2
    }
    # The initializer requires a pH target for diagnostics. The outlet
    # integration below does not use a pH-based event.
    config["operatingCond"]["targetPH"] = 11.0
    config["turbulence"]["turbDissRate"]["profile"] = get_profile("Epsilon", residence_time)
    config["turbulence"]["turbKineticEnergy"]["profile"] = get_profile("TKE_k", residence_time)
    return config


def outlet_metrics(moments):
    m3, m4, m5 = moments[3:6]
    if not np.all(np.isfinite(moments)) or np.any(np.asarray(moments) <= 0):
        raise ValueError("The outlet particle moments are not finite and positive")

    d43 = m4 / m3
    # Provisional closure: the first two moments of the volume-weighted
    # distribution are m4/m3 and m5/m3. Fit a lognormal to those moments.
    moment_ratio = m5 * m3 / m4**2
    if moment_ratio < 1 - 1e-10:
        raise ValueError("Outlet moments imply a negative volume-weighted variance")
    # A nonnegative variance alone does not ensure the six moments can be
    # represented by a physical quadrature. Check all orders at the outlet.
    weights, nodes = adaptiveWheeler(moments, len(moments) // 2, 0.0)
    reconstructed = weights @ (nodes[:, None] ** np.arange(len(moments)))
    if not np.allclose(reconstructed, moments, rtol=1e-6, atol=0):
        raise ValueError("Outlet quadrature cannot reproduce all particle moments")
    sigma_log = np.sqrt(np.log(max(1.0, moment_ratio)))
    span_lognormal = 2 * np.sinh(NormalDist().inv_cdf(0.9) * sigma_log)
    return d43 * 1e6, span_lognormal



def span_para_from_moments(moments):
    """Para et al. (2022), Supplementary Material sec. 3, Eqs. 2–3.

    Match number moments m0, m3 and m4 to a lognormal. Volume weighting
    shifts its log-mean by 3*sigma**2 and leaves sigma unchanged.
    """
    m = np.asarray(moments, dtype=float)
    if m.shape != (6,) or not np.all(np.isfinite(m)) or np.any(m <= 0):
        raise ValueError("Expected six finite positive moments")
    log_m0, log_m3, log_m4 = np.log(m[[0, 3, 4]])
    sigma2 = 0.5 * (log_m4 - log_m3 - (log_m3 - log_m0)/3)
    if sigma2 < -1e-10:
        raise ValueError("Negative lognormal variance from m0, m3, m4")
    sigma = np.sqrt(max(0.0, sigma2))
    span = 2 * np.sinh(NormalDist().inv_cdf(0.9) * sigma)
    if not np.isfinite(span):
        raise ValueError("Nonfinite reconstructed span")
    return float(span)

def simulate(row, rtol, kinetics=None, max_evaluations=None, *, model_type=zeroDModel):
    config = case_inputs(row)
    for name, value in (kinetics or {}).items():
        *path, key = KINETIC_YAML_PATHS[name]
        section = config["PBM"]
        for component in path:
            section = section[component]
        section[key] = float(value)
    if max_evaluations is not None:
        config["odeSolver"]["maxFuncEval"] = max_evaluations
    (equilibria, start, end_times, _, n_nodes, mixed, ratios, moments0, _, target_ph,
     _, molar_mass, density, options, max_evals, pbm_config, _, turbulence, c_phi,
     p0, feed) = initializer(str(MODEL), case_config=config)
    model = model_type(
        equilibria, n_nodes, ratios, molar_mass, density, max_evals, pbm_config,
        target_ph, turbulence, c_phi, feed,
    )
    end = end_times[-1]
    y0 = np.concatenate((p0, np.zeros(6), moments0))
    scale = np.concatenate((np.ones(9), 1e10 * (1e-6)**np.arange(2 * n_nodes)))

    def rhs(t, state):
        if model.countFuncEval >= max_evals:
            raise RuntimeError(f"{row[1]} exceeded {max_evals} PBM evaluations")
        return model.odeEqs(t, state * scale) / scale

    started = time.monotonic()
    with redirect_stdout(QuietOutput()):
        solution = solve_ivp(
            rhs, (start, end), y0 / scale, method=options["method"],
            rtol=rtol, atol=rtol * 0.01, first_step=1e-16, max_step=5e-4,
        )
    elapsed = time.monotonic() - started
    if not solution.success or not np.isclose(solution.t[-1], end, rtol=0, atol=1e-12):
        raise RuntimeError(f"{row[1]} did not reach the outlet: {solution.message}")
    if model.countFuncEval > max_evals:
        raise RuntimeError(f"{row[1]} exceeded the PBM evaluation limit")

    final = solution.y[:, -1] * scale
    d43_um, span = outlet_metrics(final[9:])
    span_para = span_para_from_moments(final[9:])
    solid_metal = model.kv * final[12] * density / molar_mass
    total_feed_metal = sum(mixed[:3])
    metal_balance = final[3:6].sum() + final[0] * sum(feed[:3]) + solid_metal
    balance_error = abs(metal_balance / total_feed_metal - 1)
    if balance_error > 1e-5:
        raise RuntimeError(f"{row[1]} relative metal balance error: {balance_error:.3g}")

    return {
        "case": row[1],
        "metal_feed_mol_L": float(row[8]),
        "t_out_s": round(float(solution.t[-1]), 12),
        "d43_pbm_um": round(d43_um, 7),
        "d43_exp_um": row[13],
        "span_lognormal_pilot": round(float(span), 7),  # legacy m3,m4,m5 diagnostic
        "span_para_2022": round(span_para, 7),
        **{f"m{i}": float(v) for i, v in enumerate(final[9:])},
        "span_exp": row[14],
        "metal_balance_relative_error": f"{balance_error:.3g}",
        "ode_evaluations": solution.nfev,
        "solver_seconds": round(elapsed, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*SERIES, "all"), default="P004")
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument("--output", type=Path, help="Optional path for the pilot CSV.")
    args = parser.parse_args()
    if not np.isfinite(args.rtol) or args.rtol <= 0:
        parser.error("--rtol must be finite and positive")
    experiments = get_experiments()
    cases = SERIES if args.case == "all" else (args.case,)
    results = [simulate(experiments[case], args.rtol) for case in cases]
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)
    if args.output:
        with args.output.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)


if __name__ == "__main__":
    main()
