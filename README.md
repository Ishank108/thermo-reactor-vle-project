# Reactor-Separation Process Simulator (VLE + Reaction Engineering)

A Python simulation toolkit modeling a two-stage chemical process:

1. **Reaction stage** — a first-order liquid-phase reaction `A -> B` carried
   out in a PFR and a CSTR, compared on conversion vs. reactor volume.
2. **Separation stage** — a binary VLE model (ethanol-water) using the
   **NRTL activity coefficient model** and the **Antoine equation**, solving
   for bubble-point temperatures, T-x-y behavior, relative volatility, and
   the ethanol-water **azeotrope**.

This mirrors a real process-engineering workflow: a reactor produces a
product stream, and downstream separation performance is governed by
non-ideal phase equilibrium — including azeotropic limits that a purely
ideal (Raoult's law) model would miss.

## Why this project (not a "calculator")

Rather than a single input → single output tool, this is a small
**simulation and analysis library**:

- Reusable, object-oriented modules (`vle.py`, `reactor.py`) that can be
  imported and extended (swap NRTL for UNIQUAC/Wilson, add multicomponent
  systems, add non-isothermal reactor energy balances, etc.)
- Numerical methods: root-finding (Brent's method) for bubble points and
  CSTR design equations, ODE integration for PFR concentration profiles
- Produces a multi-figure report (plots + CSV data) rather than a single
  number
- Physically meaningful output: identifies the azeotrope composition,
  compares reactor types quantitatively, and reports reactor sizing for a
  target conversion

## Theory / Methods

**Antoine equation** (pure-component vapor pressure):

```
log10(Psat) = A - B / (T + C)
```

**NRTL model** for non-ideal liquid activity coefficients (accounts for
molecular interactions that Raoult's law ignores — essential for capturing
the ethanol-water azeotrope).

**Modified Raoult's law** bubble-point equation, solved numerically:

```
P = x1*gamma1*Psat1 + x2*gamma2*Psat2
```

**Reactor design equations**:
- PFR: `dCA/dV = -k*CA / v0` (integrated numerically with `scipy.odeint`)
- CSTR: `V = v0*X / (k*(1-X))` (solved algebraically for X given V via
  Brent's method)
- Arrhenius kinetics: `k(T) = A * exp(-Ea / R*T)`

## Project structure

```
thermo-project/
├── src/
│   ├── vle.py        # Antoine + NRTL + bubble-point solver
│   ├── reactor.py     # PFR / CSTR conversion models
│   └── main.py         # Orchestrates simulation, generates plots + report
├── data/
│   └── component_data.csv   # Antoine constants for common solvents
├── outputs/            # Generated plots and CSV results (created on run)
├── requirements.txt
└── README.md
```

## Usage

```bash
pip install -r requirements.txt
python src/main.py
```

Generates in `outputs/`:
- `txy_diagram.png` — bubble/dew point curves
- `xy_equilibrium.png` — McCabe-Thiele style equilibrium diagram
- `relative_volatility.png` — identifies azeotrope location
- `reactor_conversion.png` — PFR vs CSTR conversion vs volume
- `summary_report.csv` — key numerical results
- `txy_data.csv`, `pfr_profile.csv`, `cstr_profile.csv` — raw simulation data

## Sample results

With the parameters set in `main.py`:

- Predicted ethanol-water azeotrope: **~74.5 mol% ethanol at ~74°C**
  (illustrative NRTL parameters; real system azeotropes at ~89 mol%, 78.2°C —
  swapping in literature-regressed NRTL parameters would improve accuracy)
- Reactor volume needed for 90% conversion: **PFR ≈ 2.4 L** vs
  **CSTR ≈ 9.1 L** — a direct, quantitative illustration of why PFRs are
  more volume-efficient than CSTRs for positive-order kinetics.

## Possible extensions

- Multicomponent VLE (ternary diagrams)
- Non-isothermal reactor energy balance (temperature profile along PFR)
- Coupling reactor exit stream directly as distillation column feed
- Flash drum (single-stage separation) calculations
- Parameter regression against experimental VLE data (least squares fit
  of NRTL parameters)

## Tech stack

Python, NumPy, pandas, SciPy (`brentq`, `odeint`), Matplotlib.
