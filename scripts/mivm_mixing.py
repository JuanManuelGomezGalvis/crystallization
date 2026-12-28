"""Exploratory Group 3 models. No changes to the course PBM or neural network."""
import math
from functools import partial
import warnings

import numpy as np
from scipy.integrate import quad
from scipy.optimize import least_squares

from generate_mivm_dataset import MAX_EVALUATIONS, NUMERIC_ERRORS
from refine_mivm import SERIES, coefficients
from run_mivm_pilot import (get_profile, outlet_metrics, simulate,
                            span_para_from_moments, zeroDModel)
from validate_mivm_search import observed


def factors(spread):
    """Equal outlet volume fractions. The arithmetic mean rate factor is one."""
    if not 0 <= spread < 1:
        raise ValueError("Expected 0 <= spread < 1")
    return (1.,) if spread == 0 else (1. - spread, 1. + spread)


def unmixed_fraction(factor):
    """Solve dp_i/dt = -factor*gamma*p_i*(1-p_i) analytically given integral gamma."""
    e, k = (get_profile(n, .121) for n in ("Epsilon", "TKE_k"))
    grid = np.union1d(e[0], k[0])
    integral = quad(lambda t: .5*np.interp(t, *e)/np.interp(t, *k), 0., .121,
                    points=grid[(grid > 0) & (grid < .121)], limit=2*len(grid)+5)[0]
    p0 = np.array([.25, .25, .5])
    return float((p0 / (p0 + (1.-p0)*math.exp(factor*integral))).sum())


class MixingSensitivity(zeroDModel):
    """Scale only the micromixing term, keeping the supplied CFD data intact."""

    def __init__(self, *args, rate_factor):
        super().__init__(*args)
        if not math.isfinite(rate_factor) or rate_factor <= 0:
            raise ValueError("Invalid micromixing rate factor")
        self.rate_factor = rate_factor

    def mixing_rate(self, k_turb, epsilon):
        return self.rate_factor * super().mixing_rate(k_turb, epsilon)


def pooled_metrics(moments):
    """Pool bulk number moments first. Size ratios and quantiles are nonlinear."""
    m = np.asarray(moments, dtype=float)
    if m.shape not in ((1, 6), (2, 6)) or not np.isfinite(m).all() or m.min() <= 0:
        raise ValueError("Expected one or two sets of six positive moments")
    bulk = m.mean(axis=0)
    return outlet_metrics(bulk)[0], span_para_from_moments(bulk)


def python_case(task):
    """Evaluate one prediction from full Python solves at one shared kinetic vector."""
    name, omit, spread, x, row, rtol = task
    theta = coefficients(x)
    branches, moments, balances = [], [], []
    identity = dict(method=name, omitted=omit, case=row[1], rtol=rtol,
                    metal_feed_mol_L=float(row[8]), spread=spread)
    with warnings.catch_warnings():
        warnings.simplefilter("error", category=RuntimeWarning)
        for f in factors(spread):
            model = zeroDModel if f == 1 else partial(MixingSensitivity, rate_factor=f)
            run = simulate(row, rtol, theta, MAX_EVALUATIONS, model_type=model)
            m = [run[f"m{i}"] for i in range(6)]
            moments.append(m)
            mb = float(run["metal_balance_relative_error"])
            if not (0 <= mb <= 1e-5 and run["t_out_s"] == .121):
                raise ValueError(f"Unbalanced or incomplete solve at {row[1]}")
            balances.append(mb)
            branches.append(dict(**identity, factor=f, volume_share=1/len(factors(spread)),
                                 d43_um=run["d43_pbm_um"], span_para_2022=run["span_para_2022"],
                                 metal_balance_relative_error=mb, nfev=run["ode_evaluations"],
                                 **{f"m{i}": value for i, value in enumerate(m)}))
        d, s = pooled_metrics(moments)
    y, z = observed(row[13]), observed(row[14])
    return (dict(**identity, d43_exp_um=y, span_exp=z, d43_um=d, span_para_2022=s,
                 d43_error_pct=100*(d/y-1), span_error_pct=100*(s/z-1),
                 metal_balance_relative_error=max(balances), failure="", **theta), branches)


def omitted_cases(omit):
    cases = () if omit == "all" else tuple(omit.split("+"))
    if (len(cases) > 2 or cases != tuple(c for c in SERIES if c in cases)):
        raise ValueError(f"Unknown, duplicate or unsorted omission {omit}")
    return cases


def training_inputs(data, omit, start="mean"):
    """Build the prior, starting point and targets without accessing any omitted row."""
    excluded = omitted_cases(omit)
    fitted = [c for c in SERIES if c not in excluded]
    prior = np.mean([data[c][2] for c in fitted], axis=0)
    seeds = {"mean": prior, "low": data[fitted[0]][2], "high": data[fitted[-1]][2]}
    return (prior, seeds[start], [data[c][0] for c in fitted],
            np.stack([data[c][1] for c in fitted]))


def objective(pred, obs, x, prior, widths, loss, penalty):
    ratio = np.asarray(pred)/obs
    if not np.all(np.isfinite(ratio)) or ratio.min() <= 0:
        raise ValueError("Invalid simulated response")
    if loss == "relative" and penalty == 0:
        return (ratio-1).ravel()
    if loss != "log" or not math.isfinite(penalty) or penalty < 0:
        raise ValueError("Unsupported objective")
    errors = np.log(ratio).ravel()
    if penalty == 0:
        return errors
    return np.r_[errors, np.sqrt(penalty)*(x-prior)/widths]


def propose(job):
    """Optimize on retained cases only. The fast RHS proposes vectors for Python replay."""
    from _mivm_screen import screen
    name, omit, spread, loss, penalty, start, inputs, bounds, path = job
    prior, seed, concentrations, obs = inputs
    widths = np.ptp(bounds, axis=1)
    rates = factors(spread)
    calls = failed = 0

    def residuals(x):
        nonlocal calls, failed
        calls += 1
        try:
            pred = [pooled_metrics([screen(x, c, path, rate_factor=f, moments=True)
                                    for f in rates]) for c in concentrations]
            return objective(pred, obs, x, prior, widths, loss, penalty)
        except NUMERIC_ERRORS:
            failed += 1
            return np.full(obs.size + (len(x) if penalty else 0), 100.)

    res = least_squares(residuals, seed, bounds=tuple(bounds.T), diff_step=1e-4,
                        x_scale=widths, max_nfev=250, ftol=1e-6, xtol=1e-6, gtol=1e-6,
                        loss="soft_l1" if loss == "relative" else "linear", f_scale=.01)
    return dict(method=name, omitted=omit, spread=spread, loss=loss, penalty=penalty, start=start,
                nfev=res.nfev, calls=calls, failed=failed, stop_code=res.status,
                screen_cost=res.cost, **coefficients(res.x))
