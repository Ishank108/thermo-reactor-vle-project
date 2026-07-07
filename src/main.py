"""
main.py
-------
Process-level simulation: a CSTR/PFR reactor (A -> B) feeding a downstream
binary distillation column modeled with NRTL VLE (ethanol-water system).

This ties reaction engineering to separations, mirroring how a real
chemical process is analyzed: reactor conversion determines the feed
composition to a separation unit, and phase-equilibrium behavior (including
the ethanol-water azeotrope) determines how well that separation performs.

Outputs (written to ../outputs/):
    - txy_diagram.png          : Temperature vs x,y (bubble/dew curves)
    - xy_equilibrium.png       : McCabe-Thiele style x-y equilibrium curve
    - reactor_conversion.png   : PFR vs CSTR conversion vs reactor volume
    - relative_volatility.png : alpha vs composition (azeotrope indicator)
    - summary_report.csv      : key numerical results
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from vle import BinaryVLE, NRTLBinary, load_component
from reactor import FirstOrderReaction, compare_pfr_cstr

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CSV = os.path.join(BASE_DIR, "data", "component_data.csv")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def run_vle_analysis():
    ethanol = load_component("Ethanol", DATA_CSV)
    water = load_component("Water", DATA_CSV)

    # NRTL parameters fitted to the ethanol-water system (literature-typical values)
    nrtl = NRTLBinary(a12=1.6, a21=0.95, alpha=0.4)
    vle = BinaryVLE(ethanol, water, nrtl, P_total=760.0)

    txy = vle.txy_diagram(n_points=150)
    txy.to_csv(os.path.join(OUT_DIR, "txy_data.csv"), index=False)

    # T-x-y plot
    plt.figure(figsize=(7, 5))
    plt.plot(txy["x1"], txy["T_C"], label="Bubble point (liquid, x1)")
    plt.plot(txy["y1"], txy["T_C"], label="Dew point (vapor, y1)")
    plt.xlabel("Mole fraction ethanol")
    plt.ylabel("Temperature (°C)")
    plt.title("T-x-y Diagram: Ethanol-Water (NRTL, 1 atm)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "txy_diagram.png"), dpi=150)
    plt.close()

    # x-y equilibrium (McCabe-Thiele style)
    plt.figure(figsize=(6, 6))
    plt.plot(txy["x1"], txy["y1"], label="Equilibrium curve")
    plt.plot([0, 1], [0, 1], "k--", label="y = x (reference)")
    plt.xlabel("Liquid mole fraction, x1 (ethanol)")
    plt.ylabel("Vapor mole fraction, y1 (ethanol)")
    plt.title("x-y Equilibrium Diagram (McCabe-Thiele basis)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "xy_equilibrium.png"), dpi=150)
    plt.close()

    # Relative volatility, highlighting azeotrope where alpha crosses 1
    alphas = [vle.relative_volatility(x, T) for x, T in zip(txy["x1"], txy["T_C"])]
    plt.figure(figsize=(7, 5))
    plt.plot(txy["x1"], alphas)
    plt.axhline(1.0, color="red", linestyle="--", label="alpha = 1 (azeotrope)")
    plt.xlabel("Liquid mole fraction ethanol")
    plt.ylabel("Relative volatility (alpha)")
    plt.title("Relative Volatility vs Composition")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "relative_volatility.png"), dpi=150)
    plt.close()

    # Identify approximate azeotrope composition (alpha closest to 1, excluding endpoints)
    alphas_arr = np.array(alphas)
    interior = slice(5, -5)
    idx = np.argmin(np.abs(alphas_arr[interior] - 1.0)) + 5
    azeotrope_x = txy["x1"].iloc[idx]
    azeotrope_T = txy["T_C"].iloc[idx]

    return {
        "azeotrope_x1_ethanol": round(float(azeotrope_x), 4),
        "azeotrope_T_C": round(float(azeotrope_T), 2),
    }


def run_reactor_analysis():
    # Example: liquid-phase first order reaction, moderate activation energy
    reaction = FirstOrderReaction(A_pref=8.0e7, Ea=55000)  # 1/s, J/mol
    CA0 = 2.0       # mol/L
    v0 = 0.5        # L/s
    T_K = 350.0     # isothermal operating temperature

    df_pfr, df_cstr = compare_pfr_cstr(reaction, CA0, v0, T_K, V_max=30, n_points=300)

    plt.figure(figsize=(7, 5))
    plt.plot(df_pfr["V_L"], df_pfr["conversion"], label="PFR")
    plt.plot(df_cstr["V_L"], df_cstr["conversion"], label="CSTR")
    plt.xlabel("Reactor volume (L)")
    plt.ylabel("Conversion, X")
    plt.title(f"Conversion vs Reactor Volume (T={T_K} K, first-order A->B)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "reactor_conversion.png"), dpi=150)
    plt.close()

    df_pfr.to_csv(os.path.join(OUT_DIR, "pfr_profile.csv"), index=False)
    df_cstr.to_csv(os.path.join(OUT_DIR, "cstr_profile.csv"), index=False)

    # Volume required to reach 90% conversion for each reactor type
    def volume_for_conversion(df, target=0.90):
        above = df[df["conversion"] >= target]
        return float(above["V_L"].iloc[0]) if not above.empty else None

    return {
        "PFR_volume_for_90pct_conversion_L": volume_for_conversion(df_pfr),
        "CSTR_volume_for_90pct_conversion_L": volume_for_conversion(df_cstr),
    }


def main():
    print("Running VLE (ethanol-water, NRTL) analysis...")
    vle_results = run_vle_analysis()

    print("Running reactor (PFR/CSTR) conversion analysis...")
    reactor_results = run_reactor_analysis()

    summary = {**vle_results, **reactor_results}
    summary_df = pd.DataFrame([summary])
    summary_df.to_csv(os.path.join(OUT_DIR, "summary_report.csv"), index=False)

    print("\n=== Summary ===")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"\nAll plots and data written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
