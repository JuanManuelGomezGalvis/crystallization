"""Optional Linux accelerator for proposing Group 3 kinetics. Never used to score the final PBM."""
from ctypes import CDLL, c_double, c_int, c_void_p
from functools import lru_cache
import math
from pathlib import Path
import subprocess
import warnings

import numpy as np
from scipy.integrate import odeint

from generate_mivm_dataset import NUMERIC_ERRORS, model_fingerprint
from run_mivm_pilot import (MODEL, SERIES, case_inputs, get_experiments,
                            get_profile, initializer, outlet_metrics, span_para_from_moments)

# Fixed chemistry and dimensions in the accelerator require these V6 sources and inputs.
V6_MODEL = "2a9b4ab7ec0c22b6053e097c563742e6d11bcb3ded65d78177eb2a4a86dd8b66"


def compile_screen(directory):
    if model_fingerprint() != V6_MODEL:
        raise ValueError("The fixed Group 3 screen requires the original V6 model and input files.")
    target = Path(directory).resolve()/"screen.so"
    source = Path(__file__).with_name("mivm_screen.cpp")
    subprocess.run(["g++", "-std=c++17", "-O3", "-fPIC", "-shared", str(source),
                    "-o", str(target), "-l:liblapack.so.3"], check=True)
    return str(target)


@lru_cache(maxsize=1)
def setup(path):
    raw = get_experiments()
    eq = initializer(str(MODEL), case_config=case_inputs(raw[SERIES[0]]))[0]
    kn = np.ascontiguousarray(eq.Kn_NMC, dtype=np.float64)
    e, k = [np.ascontiguousarray(get_profile(name, .121), dtype=np.float64)
            for name in ("Epsilon", "TKE_k")]
    if kn.shape != (3, 6) or any(t.shape[0] != 2 for t in (e, k)) or np.any(k[1] <= 0):
        raise ValueError("Unsupported equilibrium or turbulence data")
    rhs = CDLL(path).rhs
    rhs.restype = c_int
    rhs.argtypes = [c_double, c_void_p, c_void_p, c_void_p, c_void_p, c_int,
                    c_void_p, c_int, c_void_p]
    return rhs, e, k, kn


Y0 = np.r_[.25, .25, .5, np.zeros(12)]
SCALE = 1e10 * (1e-6)**np.arange(6)


def screen(x, concentration, path, *, rate_factor=1., moments=False):
    """Optionally return the six bulk moments for the V8 mixing sensitivity study."""
    rhs, e, k, kn = setup(path)
    if rate_factor != 1.:
        if not math.isfinite(rate_factor) or rate_factor <= 0:
            raise ValueError("Invalid micromixing rate factor")
        # In this specific C++ RHS, k occurs only in gamma = 0.5 * epsilon/k.
        # Keep the cached profiles immutable and epsilon unchanged for collisions.
        k = k.copy()
        k[1] /= rate_factor
    k1, b1, k2, b2, g, ct, ap = x
    a = np.array([10**(k1-10.), math.exp(b1), 10**(k2-10.), math.exp(b2), 10**(g+6),
                  2.2943e-5*10**ct, 1000*10**(-.5*ap), concentration], dtype=np.float64)
    dy = np.empty(15)
    params = (dy.ctypes.data, a.ctypes.data, e.ctypes.data, e.shape[1],
              k.ctypes.data, k.shape[1], kn.ctypes.data)
    calls = 0

    def derivative(y, t):
        nonlocal calls
        calls += 1
        if calls > 5200 or rhs(t, y.ctypes.data, *params):
            raise ValueError("Screen failed")
        return dy

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            state = odeint(derivative, Y0, [0, .121], rtol=2e-7, atol=2e-9,
                           h0=1e-16, hmax=.0005, mxstep=4500)[-1]
            m = state[9:]*SCALE
            solid = m[3]*np.pi/6*3953/92.3555239
            balance = (sum(state[3:6])+state[0]*concentration+solid)/(.25*concentration)
            if not abs(balance-1) < 1e-5:
                raise ValueError("Metal balance")
            if moments:
                return m
            return outlet_metrics(m)[0], span_para_from_moments(m)
    except (Warning, *NUMERIC_ERRORS):
        return np.full(6, np.nan) if moments else (np.nan, np.nan)
