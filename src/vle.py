"""
vle.py
------
Vapor-Liquid Equilibrium (VLE) engine for binary mixtures.

Implements:
- Antoine equation for pure-component vapor pressure
- NRTL activity coefficient model for non-ideal liquid phase
- Modified Raoult's law bubble-point (T-xy) solver
- Relative volatility and McCabe-Thiele equilibrium curve generation

This module is intentionally written as a small reusable thermodynamics
library rather than a one-off script, so it can be imported, unit tested,
and extended (e.g. swapping NRTL for UNIQUAC/Wilson).
"""

import numpy as np
import pandas as pd
from scipy.optimize import brentq


def antoine_psat(T_C, A, B, C):
    """Antoine equation. Returns vapor pressure in mmHg.

    log10(P) = A - B / (T + C),  T in degC
    """
    return 10 ** (A - B / (T_C + C))


def antoine_temp_from_psat(P, A, B, C):
    """Invert Antoine equation to get boiling temperature (degC) at pressure P (mmHg)."""
    return B / (A - np.log10(P)) - C


class NRTLBinary:
    """NRTL (Non-Random Two-Liquid) activity coefficient model for a binary pair.

    Parameters
    ----------
    a12, a21 : NRTL interaction energy parameters (dimensionless, /RT already folded in)
    alpha : non-randomness parameter (typically 0.2 - 0.47)
    """

    def __init__(self, a12, a21, alpha=0.3):
        self.a12 = a12
        self.a21 = a21
        self.alpha = alpha

    def tau(self):
        return self.a12, self.a21

    def gammas(self, x1):
        """Return (gamma1, gamma2) activity coefficients for liquid mole fraction x1."""
        x2 = 1 - x1
        tau12, tau21 = self.tau()
        G12 = np.exp(-self.alpha * tau12)
        G21 = np.exp(-self.alpha * tau21)

        term1 = x2 ** 2 * (
            tau21 * (G21 / (x1 + x2 * G21)) ** 2
            + tau12 * G12 / (x2 + x1 * G12) ** 2
        )
        ln_g1 = term1

        term2 = x1 ** 2 * (
            tau12 * (G12 / (x2 + x1 * G12)) ** 2
            + tau21 * G21 / (x1 + x2 * G21) ** 2
        )
        ln_g2 = term2

        return np.exp(ln_g1), np.exp(ln_g2)


class BinaryVLE:
    """Binary VLE system: two Antoine components + an NRTL activity model.

    component_1, component_2 : dict with keys A, B, C (Antoine constants)
    """

    def __init__(self, comp1, comp2, nrtl: NRTLBinary, P_total=760.0):
        self.c1 = comp1
        self.c2 = comp2
        self.nrtl = nrtl
        self.P = P_total  # mmHg, default 1 atm

    def _bubble_residual(self, T, x1):
        x2 = 1 - x1
        g1, g2 = self.nrtl.gammas(x1)
        Psat1 = antoine_psat(T, **self.c1)
        Psat2 = antoine_psat(T, **self.c2)
        P_calc = x1 * g1 * Psat1 + x2 * g2 * Psat2
        return P_calc - self.P

    def bubble_point(self, x1, T_guess_low=0, T_guess_high=150):
        """Solve for bubble-point temperature at given liquid mole fraction x1."""
        try:
            T = brentq(self._bubble_residual, T_guess_low, T_guess_high, args=(x1,))
        except ValueError:
            # widen bracket if root not found
            T = brentq(self._bubble_residual, -50, 250, args=(x1,))
        return T

    def vapor_composition(self, x1, T):
        g1, _ = self.nrtl.gammas(x1)
        Psat1 = antoine_psat(T, **self.c1)
        y1 = x1 * g1 * Psat1 / self.P
        return y1

    def txy_diagram(self, n_points=101):
        """Generate full T-x-y data across composition range."""
        x1_arr = np.linspace(1e-6, 1 - 1e-6, n_points)
        T_arr = np.array([self.bubble_point(x) for x in x1_arr])
        y1_arr = np.array([self.vapor_composition(x, T) for x, T in zip(x1_arr, T_arr)])
        return pd.DataFrame({"x1": x1_arr, "y1": y1_arr, "T_C": T_arr})

    def relative_volatility(self, x1, T):
        g1, g2 = self.nrtl.gammas(x1)
        Psat1 = antoine_psat(T, **self.c1)
        Psat2 = antoine_psat(T, **self.c2)
        return (g1 * Psat1) / (g2 * Psat2)


def load_component(name, csv_path):
    df = pd.read_csv(csv_path)
    row = df[df["component"] == name].iloc[0]
    return {"A": row["A"], "B": row["B"], "C": row["C"]}
