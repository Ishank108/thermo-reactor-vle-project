"""
reactor.py
----------
Isothermal and non-isothermal reactor conversion simulator.

Models:
- PFR (Plug Flow Reactor): dX/dV = -rA / FA0, integrated along volume
- CSTR (Continuous Stirred Tank Reactor): algebraic design equation solved
  via root finding
- Arrhenius temperature dependence of rate constant k(T) = A * exp(-Ea / R T)

Used here to study a first-order liquid-phase reaction A -> B, coupled
conceptually to the upstream VLE separation (e.g. reactor feed composition
informed by the distillate composition from vle.py), to make the overall
project reflect a real chemical-engineering process: react then separate.
"""

import numpy as np
import pandas as pd
from scipy.integrate import odeint
from scipy.optimize import brentq

R = 8.314  # J/mol.K


def arrhenius_k(T_K, A_pref, Ea):
    """Rate constant from Arrhenius equation. Ea in J/mol, T in Kelvin."""
    return A_pref * np.exp(-Ea / (R * T_K))


class FirstOrderReaction:
    """First order irreversible reaction A -> B."""

    def __init__(self, A_pref, Ea):
        self.A_pref = A_pref
        self.Ea = Ea

    def rate_constant(self, T_K):
        return arrhenius_k(T_K, self.A_pref, self.Ea)

    def rate(self, CA, T_K):
        k = self.rate_constant(T_K)
        return k * CA


class PFR:
    """Plug flow reactor, isothermal operation."""

    def __init__(self, reaction: FirstOrderReaction, CA0, v0, T_K):
        self.rxn = reaction
        self.CA0 = CA0
        self.v0 = v0  # volumetric flow rate (L/s)
        self.T_K = T_K

    def simulate(self, V_max, n_points=200):
        """Integrate concentration profile along reactor volume using a
        first-order analytical-consistent ODE: dCA/dV = -k*CA / v0."""
        V_arr = np.linspace(0, V_max, n_points)
        k = self.rxn.rate_constant(self.T_K)

        def dCA_dV(CA, V):
            return -k * CA / self.v0

        CA_arr = odeint(dCA_dV, self.CA0, V_arr).flatten()
        X_arr = 1 - CA_arr / self.CA0
        return pd.DataFrame({"V_L": V_arr, "CA": CA_arr, "conversion": X_arr})


class CSTR:
    """Continuous stirred tank reactor, isothermal, first-order kinetics."""

    def __init__(self, reaction: FirstOrderReaction, CA0, v0, T_K):
        self.rxn = reaction
        self.CA0 = CA0
        self.v0 = v0
        self.T_K = T_K

    def conversion_for_volume(self, V):
        """Solve CSTR design equation: V = FA0*X / (-rA) for first order rxn.
        For first order: CA = CA0*(1-X); -rA = k*CA = k*CA0*(1-X)
        V = v0*X / (k*(1-X))  =>  solve for X given V.
        """
        k = self.rxn.rate_constant(self.T_K)
        tau = V / self.v0  # space time

        def residual(X):
            return tau - X / (k * (1 - X))

        X = brentq(residual, 1e-9, 1 - 1e-9)
        return X

    def simulate(self, V_max, n_points=100):
        V_arr = np.linspace(V_max / n_points, V_max, n_points)
        X_arr = np.array([self.conversion_for_volume(V) for V in V_arr])
        CA_arr = self.CA0 * (1 - X_arr)
        return pd.DataFrame({"V_L": V_arr, "CA": CA_arr, "conversion": X_arr})


def compare_pfr_cstr(reaction, CA0, v0, T_K, V_max, n_points=100):
    """Convenience function returning conversion-vs-volume for both reactor types."""
    pfr = PFR(reaction, CA0, v0, T_K)
    cstr = CSTR(reaction, CA0, v0, T_K)
    df_pfr = pfr.simulate(V_max, n_points)
    df_cstr = cstr.simulate(V_max, n_points)
    return df_pfr, df_cstr
