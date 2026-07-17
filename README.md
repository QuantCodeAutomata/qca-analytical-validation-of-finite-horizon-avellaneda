# Analytical Validation of Finite-Horizon Avellaneda-Stoikov Market-Making Model

This project provides an analytical derivation, symbolic verification, and Monte Carlo
simulation of the finite-horizon Avellaneda-Stoikov (AS) market-making model. Four
experiments reproduce and extend the key numerical results from the original paper,
exposing a spread-formula inconsistency and benchmarking alternative quoting strategies.

---

## Experiments

### Experiment 1 — Symbolic Derivation & Formula Verification (`exp/run_exp1.py`)
Derives the HJB value function, reservation prices, and optimal spread analytically
using SymPy. Verifies that every closed-form expression satisfies its defining
indifference condition exactly (to floating-point tolerance), and documents the
discrepancy between the time-varying full-spread formula and the constant "table" spread
reported in the paper.

### Experiment 2 — Intensity Calibration (`exp/run_exp2.py`)
Calibrates the exponential order-arrival intensity λ(δ) = A·exp(−k·δ) from a Pareto
order-flow distribution. Illustrates how the Pareto shape parameter α and scale K map
to (A, k) via MLE, and reproduces the paper's baseline parameter values A = 140,
k = 1.5 for a range of plausible (α, K) pairs.

### Experiment 3 — Monte Carlo Simulation & Strategy Comparison (`exp/run_exp3.py`)
Runs vectorized Monte Carlo simulations (M = 1 000 paths, N = 200 steps) across three
γ values (0.01, 0.1, 0.5) and two quoting modes ("equation-faithful" with the
time-varying spread, and "table-faithful" with the constant spread). Compares the
inventory-targeting strategy against the symmetric (δ* = c_γ) benchmark and reports
mean profit, profit standard deviation, and terminal inventory statistics.

### Experiment 4 — Appendix GBM Model (`exp/run_exp4.py`)
Implements the mean-variance approximation from the paper's appendix, which models the
mid-price as a Geometric Brownian Motion rather than Arithmetic Brownian Motion.
Derives GBM reservation prices, verifies the indifference conditions, and compares the
resulting quoting behaviour and P&L distribution against the arithmetic baseline from
Experiment 3.

---

## Setup

```bash
pip install -r requirements.txt
```

Python 3.10 or higher is recommended.

---

## Usage

Run each experiment from the repository root:

```bash
# Experiment 1: Symbolic derivation and formula verification
python exp/run_exp1.py

# Experiment 2: Intensity calibration from Pareto order flow
python exp/run_exp2.py

# Experiment 3: Monte Carlo simulation and strategy comparison
python exp/run_exp3.py

# Experiment 4: Appendix GBM model
python exp/run_exp4.py
```

Run the full test suite:

```bash
pytest tests/ -v
```

---

## Repository Structure

```
.
├── data/                        # Raw or generated data files
├── exp/                         # Experiment entry-point scripts
│   ├── __init__.py
│   ├── run_exp1.py              # Symbolic derivation & verification
│   ├── run_exp2.py              # Intensity calibration
│   ├── run_exp3.py              # Monte Carlo simulation
│   └── run_exp4.py              # Appendix GBM model
├── results/                     # Output tables and figures
├── src/                         # Core library modules
│   ├── __init__.py
│   ├── appendix_model.py        # GBM mean-variance appendix model
│   ├── formulas.py              # Closed-form AS formulas
│   ├── intensity_calibration.py # Pareto MLE & exponential intensity calibration
│   ├── metrics.py               # Performance metrics (P&L, inventory)
│   ├── parameters.py            # ModelParams dataclass
│   ├── plotting.py              # Visualization utilities
│   ├── simulator.py             # Vectorized Monte Carlo engine
│   ├── strategies.py            # Quoting strategies
│   └── symbolic_tests.py        # SymPy symbolic derivations
├── tests/                       # pytest test suite
│   ├── __init__.py
│   ├── test_appendix.py         # Tests for appendix_model.py
│   ├── test_calibration.py      # Tests for intensity_calibration.py
│   ├── test_formulas.py         # Tests for formulas.py
│   └── test_simulator.py        # Tests for simulator.py, metrics.py, strategies.py
├── AGENTS.md                    # Repository knowledge base for AI agents
├── README.md
└── requirements.txt
```

---

## Key Parameters (Paper Baseline)

| Parameter | Symbol | Value |
|-----------|--------|-------|
| Initial mid-price | s₀ | 100 |
| Horizon | T | 1 |
| Volatility | σ | 2 |
| Arrival rate intercept | A | 140 |
| Arrival rate decay | k | 1.5 |
| Risk aversion | γ | 0.01 / 0.1 / 0.5 |
| Time step | Δt | 0.005 |
| Steps per path | N | 200 |
| Monte Carlo paths | M | 1 000 |
