"""Regression and equation checks. Run with python scripts/test_mivm.py."""

from contextlib import redirect_stdout
import math
import unittest
from unittest.mock import patch

import numpy as np
from scipy.integrate import solve_ivp

import run_mivm_pilot as pilot
from audit_mivm import variable_cphi
from check_mivm_coverage import span_bound


def make_model():
    config = pilot.case_inputs(pilot.get_experiments()["P004"])
    (eq, _, _, _, nodes, _, ratios, _, _, ph, _, mass, rho, _, limit, pbm,
     _, turbulence, cphi, p0, feed) = pilot.initializer(str(pilot.MODEL), case_config=config)
    return pilot.zeroDModel(eq, nodes, ratios, mass, rho, limit, pbm, ph, turbulence,
                            cphi, feed), p0


class ModelChecks(unittest.TestCase):
    def setUp(self):
        self.model, self.p0 = make_model()
        self.eq = self.model.equilibria
        self.totals = np.array([0.008, 0.001, 0.001, 0.005, 0.02, 0.01])

    def test_jacobian(self):
        p = np.array([3.0, 3.5, 3.5, 2.5, 1.8])
        f = lambda x: self.eq.equilibriaEqs(x, self.totals)[0]
        h = 1e-5
        finite = np.column_stack([(f(p+d)-f(p-d))/(2*h) for d in h*np.eye(5)])
        np.testing.assert_allclose(self.eq.equilibriaEqs(p, self.totals)[1],
                                   finite, rtol=2e-6, atol=1e-12)

    def test_bromley_ions_and_equilibrium(self):
        activity = self.eq.activityModel
        with patch.object(activity, "ionic_strength", wraps=activity.ionic_strength) as strength:
            _, c = self.eq.solve(self.totals, -np.log10(self.totals[:5]))
        cats, anions = strength.call_args.args
        np.testing.assert_allclose(cats, [*self.totals[:3], self.totals[4],
                                          self.eq.k_NH3*c[3]/c[4], self.eq.kw/c[4]])
        np.testing.assert_allclose(anions, [self.totals[5], c[4]])
        residual, _ = self.eq.equilibriaEqs(-np.log10(c), self.totals)
        np.testing.assert_allclose(residual, 0, atol=1e-12)

    def test_mixing(self):
        # At constant k and epsilon the odds p/(1-p) decay exponentially.
        np.testing.assert_allclose(self.p0, [0.25, 0.25, 0.5])
        self.assertAlmostEqual(variable_cphi(1, 1, 1), 0.4903)
        gamma = self.model.mixing_rate(0.01, 4)
        self.assertAlmostEqual(gamma, 200)
        with patch.object(self.model.turbDissRate, "epsilon", return_value=4), \
             patch.object(self.model.turbKineticEnergy, "k", return_value=0.01), \
             redirect_stdout(pilot.QuietOutput()):
            def mixing(t, p):
                return self.model.odeEqs(t, np.r_[p, np.zeros(12)])[:3]
            sol = solve_ivp(mixing, (0, 0.01), self.p0, rtol=1e-10, atol=1e-12)
        self.assertTrue(sol.success)
        odds = self.p0/(1-self.p0)*math.exp(-gamma*0.01)
        np.testing.assert_allclose(sol.y[:, -1], odds/(1+odds), rtol=1e-8)

    def test_reduced_quadrature_growth(self):
        # Force one active node while retaining the full ODE moment vector.
        moments = np.array([1., 2., 5., 14., 41., 122.])
        self.model.aggregation.clear()
        with patch.object(self.eq, "solve", return_value=(2, np.ones(5))), \
             patch.object(self.model.nucleation, "nucleationRate", return_value=0), \
             patch("importScripts.NiMnCoHydroxidePrec.adaptiveWheeler",
                   return_value=(np.array([1., 0., 0.]), np.array([2., 1., 1.]))), \
             redirect_stdout(pilot.QuietOutput()):
            out = self.model.odeEqs(0.01, np.r_[np.zeros(3), self.totals, moments])
        np.testing.assert_allclose(out[10:], np.arange(1, 6)*10**self.model.growth.K*moments[:-1])

    def test_two_nodes_and_invalid_moments(self):
        moments = 1.0 + 2.0**np.arange(6)
        d43, _ = pilot.outlet_metrics(moments)
        self.assertAlmostEqual(d43, 1e6*17/9)
        moments[5] = 0.01
        with self.assertRaisesRegex(ValueError, "negative"):
            pilot.outlet_metrics(moments)
        with self.assertRaisesRegex(ValueError, "quadrature"):
            pilot.outlet_metrics(np.array([1., 1., 1., 1., 1., 2.]))

    def test_aggregation(self):
        a, b, eps = 2e-6, 3e-6, 4.
        br, tr = (self.model.aggregation[key] for key in ("Brownian", "Hydrodynamic"))
        tr.update_C0(eps)
        for kernel, expected in [
            (br, 2*br.kB*br.T/(3*br.mu)*(a+b)**2/(a*b)),
            (tr, 2.2943*10**tr.C_adjust*math.sqrt(eps/tr.nu)*(a+b)**3),
        ]:
            for x, y in [(a, b), (b, a)]:
                self.assertAlmostEqual(kernel.aggregationRate(2, x, y)/expected, 1)
        eff = self.model.aggrEfficiency
        bridge = eff.update(eps)*eff.L_eq(a, a)
        expected = a*math.sqrt(eff.rhoLiq/10**eff.A)*(eps*eff.nu)**0.25
        self.assertAlmostEqual(bridge/expected, 1)
        # Equal particles give f(1) = 12.
        with redirect_stdout(pilot.QuietOutput()):
            prob = eff.Eff(2, a, a, bridge, 1e-5)
        self.assertAlmostEqual(prob, math.exp(-expected/(12*1e-5*math.sqrt(eff.nu/eps))))

    def test_span_bound(self):
        # The bound must contain the spans of the generating distributions.
        for points, counts in [([1., 2., 3.], [11, 78, 11]),
                               ([0.7, 1., 1.1, 1.5], [12, 39, 38, 11])]:
            samples = np.repeat(points, counts)
            q10, median, q90 = np.quantile(samples, [0.1, 0.5, 0.9])
            cv = samples.std() / samples.mean()
            sigma = math.sqrt(math.log1p(cv**2))
            span = 2*math.sinh(pilot.NormalDist().inv_cdf(0.9)*sigma)
            self.assertGreaterEqual(span_bound(round(span, 7)), (q90-q10)/median)
        self.assertLess(span_bound(0.566162), 1.115)

    def test_para_span_reconstruction(self):
        # A true lognormal must give identical spans from either moment triplet.
        k = np.arange(6)
        for mu, sigma in [(-12., .15), (-9., .42), (-7., .85)]:
            m = 1e10*np.exp(k*mu+0.5*k*k*sigma*sigma)
            expected = 2*math.sinh(pilot.NormalDist().inv_cdf(.9)*sigma)
            self.assertAlmostEqual(pilot.span_para_from_moments(m), expected, places=10)
            self.assertAlmostEqual(pilot.span_para_from_moments(m*1e-3*1e6**k), expected, places=10)
            self.assertAlmostEqual(pilot.outlet_metrics(m)[1], expected, places=10)
        with self.assertRaisesRegex(ValueError, "Negative"):
            pilot.span_para_from_moments([1, 1, 1, 1, .1, 1])

    def test_low_feed_pilot(self):
        rows = pilot.get_experiments()
        for case, d, span, paper in [("P004", 4.50093, 0.52738, .9179), ("P007", 7.94068, 0.52838, .9188)]:
            out = pilot.simulate(rows[case], 1e-8)
            self.assertAlmostEqual(out["d43_pbm_um"], d, delta=0.002)
            self.assertAlmostEqual(out["span_lognormal_pilot"], span, delta=0.0002)
            self.assertAlmostEqual(out["span_para_2022"], paper, delta=0.0002)
            self.assertLess(float(out["metal_balance_relative_error"]), 1e-7)


if __name__ == "__main__":
    unittest.main(verbosity=2)
