# Avellaneda-Stoikov Market-Making Model — Experiment Results

**Repository:** `qca-analytical-validation-of-finite-horizon-avellaneda`  
**Model:** Finite-horizon single-asset market-making, arithmetic Brownian motion, exponential utility  
**Reference:** Avellaneda & Stoikov (2008), "High-frequency trading in a limit order book"  
**Parameters (canonical):** s₀=100, T=1, σ=2, A=140, k=1.5  
**Date:** 2026-07-17

---

## Test Suite Summary

```
52 tests collected — 52 PASSED, 0 FAILED  (warnings: 6, non-fatal)
```

| Test file | Tests | Status |
|-----------|-------|--------|
| `tests/test_formulas.py` | 24 | ✅ All passed |
| `tests/test_simulator.py` | 16 | ✅ All passed |
| `tests/test_appendix.py` | 7 | ✅ All passed |
| `tests/test_calibration.py` | 5 | ✅ All passed |

Non-fatal warnings: Bernoulli fill probability > 0.2 at step 0 for γ=0.1 and γ=0.5 (max ≈ 0.30); this is inherent to the A=140, k=1.5, dt=0.005 parameterisation — logged and expected.

---

## Experiment 1 — Analytical Validation of Closed-Form Formulas

### Objective
Verify the closed-form value function, reservation prices, HJB transformation, and optimal-quote formulas derived in the paper.

### Symbolic Verification (SymPy)

| Test | Status |
|------|--------|
| `inactive_value` — MGF of Gaussian matches closed form | ✅ PASS |
| `reservation_ask` — utility-indifference equality | ✅ PASS |
| `reservation_bid` — utility-indifference equality | ✅ PASS |
| Reservation midpoint `r = (r^a + r^b)/2 = s − q·γ·σ²·(T−t)` | ✅ PASS |
| `c_γ = (1/γ) ln(1 + γ/k)` from FOC under exponential intensity | ✅ PASS |
| Spread identity `δ^a + δ^b = γσ²(T−t) + 2c_γ` | ✅ PASS |

**6/6 symbolic tests passed.**

### Numeric Grid Validation

Grid: γ ∈ {0.01, 0.1, 0.5}, t ∈ {0, 0.25, 0.5, 0.75, 1.0}, q ∈ {−5,…,5} → 165 triples.

| Check | Passed | Failed | Max residual |
|-------|--------|--------|--------------|
| Ask indifference (log-space) | 165 | 0 | 7.1 × 10⁻¹⁵ |
| Bid indifference (log-space) | 165 | 0 | 1.4 × 10⁻¹⁴ |
| Reservation mid formula      | 165 | 0 | < 10⁻⁸      |
| Boundary r → s as t → T     | 33  | 0 | < 10⁻⁸      |

**528 / 528 numeric checks passed.** Residuals are at IEEE 754 machine-precision level.

### Spread Discrepancy Analysis (Paper Inconsistency)

The **full closed-form spread** (from the HJB equation) is time-dependent:

```
spread_full(t) = γ·σ²·(T−t)  +  (2/γ)·ln(1 + γ/k)
                 └──time var──┘   └─────spread_table────┘
```

The paper's **illustrative tables** report the constant term only:

| γ | spread_full(t=0) | spread_table | discrepancy | = γ·σ²·T |
|---|-----------------|--------------|-------------|-----------|
| 0.01 | 1.3689 | 1.3289 | 0.0400 | 0.0400 |
| 0.10 | 1.6908 | **1.2908** | 0.4000 | 0.4000 |
| 0.50 | 3.1507 | **1.1507** | 2.0000 | 2.0000 |

**Conclusion:** The paper's table spread values match `spread_table = (2/γ)·ln(1+γ/k)`, which is the spread at maturity (t=T). The full closed-form adds `γ·σ²·(T−t)`, which is material for large γ and early t. Flagged as **equation_faithful vs table_faithful** inconsistency.

**Spread table values confirmed** (paper targets: γ=0.1 → ~1.29, γ=0.01 → ~1.33, γ=0.5 → ~1.15):

| γ | Computed spread_table | Paper target | Match |
|---|-----------------------|-------------|-------|
| 0.01 | 1.3289 | ~1.33 | ✅ |
| 0.10 | 1.2908 | ~1.29 | ✅ |
| 0.50 | 1.1507 | ~1.15 | ✅ |

**Output files:** `results/exp1_audit.md`, `results/exp1_summary.csv`

---

## Experiment 2 — Monte Carlo Replication (Inventory vs. Symmetric Strategy)

### Setup
- M = 1 000 paths per strategy per γ; dt = 0.005, N = 200 steps
- Two formula modes: **equation** (full time-varying spread) and **table** (constant half-spread c_γ)
- Binomial mid-price increments: S_{n+1} = S_n ± σ√dt with equal probability

### Summary — Table Mode (Best match to paper)

| γ | Strategy | Mean Profit | Std Profit | Mean q_T | Std q_T |
|---|----------|-------------|------------|----------|---------|
| 0.01 | inventory | 68.17 | 8.87 | 0.06 | 5.11 |
| 0.01 | symmetric | 68.60 | 13.06 | 0.02 | 8.73 |
| 0.10 | inventory | 63.90 | **6.07** | −0.03 | **2.99** |
| 0.10 | symmetric | 68.53 | 13.12 | −0.03 | 8.85 |
| 0.50 | inventory | 23.71 | **4.98** | −0.05 | **1.98** |
| 0.50 | symmetric | 67.93 | 12.84 | 0.01 | 9.22 |

### Paper Targets vs. Replicated (Table Mode)

| γ | Strategy | Metric | Ours | Paper | Δ |
|---|----------|--------|------|-------|---|
| 0.1 | inventory | mean profit | 63.90 | 62.94 | +0.96 |
| 0.1 | inventory | std profit | 6.07 | 5.89 | +0.18 |
| 0.1 | inventory | std q | 2.99 | 2.80 | +0.19 |
| 0.1 | symmetric | mean profit | 68.53 | 67.21 | +1.32 |
| 0.1 | symmetric | std profit | 13.12 | 13.43 | −0.31 |
| 0.1 | symmetric | std q | 8.85 | 8.66 | +0.19 |
| 0.01 | inventory | mean profit | 68.17 | 66.78 | +1.39 |
| 0.01 | symmetric | std profit | 13.06 | 13.40 | −0.34 |
| 0.5 | inventory | std profit | 4.98 | 4.72 | +0.26 |
| 0.5 | inventory | std q | 1.98 | 1.88 | +0.10 |
| 0.5 | symmetric | mean profit | 67.93 | 66.20 | +1.73 |

**Total deviation — equation mode: 37.96; table mode: 21.69** → **Table mode is the better match.**

### Hypothesis Evaluation

| Hypothesis | Result |
|------------|--------|
| Inventory strategy has lower std(Π_T) than symmetric | ✅ CONFIRMED at all γ |
| Inventory strategy has lower std(q_T) than symmetric | ✅ CONFIRMED at all γ |
| Advantage strengthens as γ increases | ✅ CONFIRMED (σ ratio grows from 1.47× at γ=0.01 to 2.58× at γ=0.5) |
| Inventory strategy converges to symmetric as γ → 0 | ✅ CONFIRMED (γ=0.01 shows smallest gap) |
| Table mode better matches paper tables | ✅ CONFIRMED (21.69 vs 37.96 total deviation) |
| Symmetric strategy has higher mean profit | ✅ CONFIRMED at γ=0.1, γ=0.5 (sacrifices fill rate for inventory control) |

### Output Files

| File | Description |
|------|-------------|
| `results/exp2_path_gamma01.png` | Representative path: mid-price, reservation price, bid/ask quotes (γ=0.1) |
| `results/exp2_hist_gamma01.png` | P&L histogram overlay: inventory vs symmetric (γ=0.1) |
| `results/exp2_hist_gamma001.png` | P&L histograms (γ=0.01) |
| `results/exp2_hist_gamma05.png` | P&L histograms (γ=0.5) |
| `results/exp2_spread_comparison.png` | Bar chart: std(Π_T) and std(q_T) across all configurations |
| `results/exp2_summary_table.csv` | Summary statistics — table mode |
| `results/exp2_summary_equation.csv` | Summary statistics — equation mode |
| `results/exp2_report.md` | Full Monte Carlo report |

---

## Experiment 3 — Intensity Calibration (Exponential Order-Arrival Intensity)

### Objective
Reconstruct the paper's calibration argument linking market-order statistics to λ(δ) = A·exp(−k·δ).

### Derivation

Under **log-impact** + **Pareto order-size tail**:

```
Impact model:   Δp = K·ln(Q)
Fill condition: Q > exp(δ/K)
Pareto tail:    P(Q > q) ≈ q^(-α)
→  P(fill | δ) = exp(-α·K·δ)
→  λ(δ) = (Λ/α)·exp(-αK·δ) = A·exp(-k·δ)

Identities:  k = α·K,   A = Λ/α
```

### Synthetic Calibration Table

Using α values from the empirical literature, back-computed K so that k = 1.5 (matching paper's simulation):

| α | K | Λ | A | k |
|---|---|---|---|---|
| 1.53 | 0.9804 | 214.20 | 140.00 | **1.5000** |
| 1.40 | 1.0714 | 214.20 | 153.00 | **1.5000** |
| 1.50 | 1.0000 | 214.20 | 142.80 | **1.5000** |

All k values recover exactly 1.5, confirming internal consistency.

### Power-Law Alternative

Under power-law impact Δp ∝ Q^β (with β=0.5, α=1.53):

```
λ(δ) = B · δ^(-α/β)  =  B · δ^(-3.06)
```

The power-law intensity diverges as δ→0 (singularity), making it analytically less tractable. The exponential form is preferred for the A-S optimisation.

### Output Files

| File | Description |
|------|-------------|
| `results/exp3_calibration.csv` | Synthetic calibration parameter table |
| `results/exp3_intensity_curves.png` | λ(δ) curves for calibrated parameter sets |
| `results/exp3_intensity_comparison.png` | Exponential vs power-law intensity comparison |
| `results/exp3_report.md` | Full calibration report |

---

## Experiment 4 — Appendix Model: GBM + Mean-Variance Objective

### Objective
Validate the appendix alternative model with geometric Brownian motion and mean-variance objective.

### Model Specification

```
dS_u / S_u = σ dW_u   (zero drift GBM)
V(x,s,q,t) = E_t[(x + q·S_T)] - (γ/2)·Var_t(q·S_T)
           = x + q·s - (γ·q²·s²/2)·(exp(σ²·(T-t)) - 1)
```

### Indifference Equality Checks

Grid: q ∈ {−5,…,5}, t ∈ {0.25, 0.5, 0.75, 1.0} (33 triples), tolerance 10⁻⁶

| Direction | Passed | Failed |
|-----------|--------|--------|
| Ask: V(x+R^a, s, q−1, t) = V(x, s, q, t) | 33 | 0 |
| Bid: V(x−R^b, s, q+1, t) = V(x, s, q, t) | 33 | 0 |

**66/66 indifference checks passed.**

### Boundary Behaviour (q=0, s=100)

| t | R^a | R^b | |R^a − s| |
|---|-----|-----|----------|
| 0.99 | 120.4 | 79.6 | 20.4 |
| 0.999 | 102.0 | 98.0 | 2.0 |
| 1.000 | 100.0 | 100.0 | **0** |

✅ Both R^a and R^b converge exactly to s=100 as t→T.

### Qualitative Comparison with Main Model

| Feature | Main model (ABM + CARA) | Appendix (GBM + mean-var) |
|---------|------------------------|--------------------------|
| Variance adjustment | γ·σ²·(T−t) | γ·s²·(exp(σ²·(T−t))−1) |
| At t=0, σ=2, s=100 | **0.40** | **53,598** |
| Scale factor difference | 1 | ≈ s²/σ² = 2,500 |
| Sign pattern (inventory control) | identical | identical |

The appendix model produces reservation prices far outside the normal bid-ask range for canonical parameters (s=100, σ=2). This suggests the appendix uses relative volatility (σ_GBM = σ_ABM/s) in which case both models agree to first order.

### Sign and Notation Findings

1. **Value function sign**: CARA value is always negative; mean-variance value is real-valued. Comparison only meaningful via indifference prices.
2. **Reservation price structure**: Both models share the pattern `r^a = s + ((1−2q)/2)·[adjustment]` and `r^b = s + ((−1−2q)/2)·[adjustment]` — identical sign conventions.
3. **Parameter scale sensitivity**: With canonical parameters, GBM model produces reservation prices orders of magnitude larger than the main model. Likely a notation/scale issue in the paper (σ may be relative volatility).
4. **Formulas internally consistent**: The printed closed form is confirmed by direct derivation from the mean-variance objective.

### Output Files

| File | Description |
|------|-------------|
| `results/exp4_summary.csv` | Numeric grid of reservation prices (both models) |
| `results/exp4_report.md` | Full appendix model validation report |

---

## Summary of Key Findings

### Analytical (Exp 1)
- All 6 symbolic SymPy derivations confirmed algebraically exact.
- All 528 numeric checks pass at machine precision (max residual ~10⁻¹⁴).
- Paper inconsistency confirmed: table spread = `(2/γ)·ln(1+γ/k)` ≠ full equation spread (which adds `γ·σ²·(T−t)`). The full formula is equation-faithful; the paper's tables are table-faithful (spread at maturity only).

### Monte Carlo (Exp 2)
- Inventory strategy reduces both Std(Π_T) and Std(q_T) versus symmetric at all γ.
- Effect is strongest at γ=0.5 (inventory σ ≈ 5.0 vs symmetric σ ≈ 12.8).
- Table-faithful mode (constant half-spread c_γ around reservation price) better reproduces the paper's tables (Δ_total = 21.69 vs 37.96).
- Mean profits slightly higher for symmetric strategy — consistent with the paper: inventory strategy sacrifices fill volume to control risk.

### Calibration (Exp 3)
- Exponential intensity λ(δ) = A·exp(−k·δ) is derived analytically from Pareto order-size tail + log-impact model.
- k = α·K and A = Λ/α are verified to be internally consistent (all synthetic runs yield k = 1.500).
- Power-law alternative produces λ(δ) ∝ δ^(−3.06), which is analytically inconvenient (singularity at δ=0).

### Appendix Model (Exp 4)
- GBM + mean-variance formulas are internally consistent: 66/66 indifference checks pass.
- Reservation prices converge to s at maturity — same qualitative behaviour as main model.
- Scale discrepancy (~2,500×) between models for canonical parameters flagged as likely notation issue (σ may be relative volatility in appendix).

---

*Generated by running `python exp/run_exp{1..4}.py` from repository root.*
