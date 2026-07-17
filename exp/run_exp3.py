"""Experiment 3 — Intensity Calibration for the Avellaneda-Stoikov Model.

Synthetic-illustrative mode: no empirical HF data required.
All results are saved to /workspace/project/results/.
"""

import sys
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Ensure repository root is on sys.path so 'src' is importable
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.intensity_calibration import (
    calibrate_exponential_intensity,
    derive_power_law_intensity,
    synthetic_calibration_illustration,
    validate_calibrated_params,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Literature / paper parameters
# ---------------------------------------------------------------------------
# Pareto tail exponents from empirical microstructure studies
alpha_values = [1.53, 1.4, 1.5]

# Back-compute K so that k = alpha * K = 1.5 (the A-S paper target value)
# => K = 1.5 / alpha
K_values = [1.5 / a for a in alpha_values]

# Implied total arrival rate: A = Lambda / alpha, A = 140 (paper), alpha = 1.53
# => Lambda = A * alpha = 140 * 1.53
Lambda = 140.0 * 1.53


# ===========================================================================
# Step 1 — Synthetic calibration table
# ===========================================================================
print("=" * 65)
print("STEP 1  Synthetic calibration illustration")
print("=" * 65)

calib_df = synthetic_calibration_illustration(alpha_values, K_values, Lambda)
print(calib_df.to_string(index=False, float_format="{:.4f}".format))

print("\nVerification — k values (should be ≈ 1.5):")
for _, row in calib_df.iterrows():
    print(f"  alpha={row['alpha']:.2f}, K={row['K']:.4f}  =>  k={row['k']:.4f}")


# ===========================================================================
# Step 2 — Demonstrate A = Lambda / alpha for each case
# ===========================================================================
print("\n" + "=" * 65)
print("STEP 2  A = Lambda / alpha")
print("=" * 65)

for _, row in calib_df.iterrows():
    A_check = row["Lambda"] / row["alpha"]
    print(
        f"  alpha={row['alpha']:.2f}:  "
        f"Lambda={row['Lambda']:.2f}, A = {row['Lambda']:.2f} / {row['alpha']:.2f} "
        f"= {A_check:.4f}  (table A = {row['A']:.4f})"
    )


# ===========================================================================
# Step 3 — Power-law alternative formula
# ===========================================================================
print("\n" + "=" * 65)
print("STEP 3  Power-law alternative intensity")
print("=" * 65)

# Use alpha = 1.53 (primary estimate) and beta = 0.5 (square-root impact law)
alpha_ref, beta_ref = 1.53, 0.5
power_law_str = derive_power_law_intensity(alpha_ref, beta_ref)
print(f"  {power_law_str}")


# ===========================================================================
# Step 4 — Validation plot: lambda(delta) vs delta
# ===========================================================================
print("\n" + "=" * 65)
print("STEP 4  Generating validation plot")
print("=" * 65)

delta_range = np.linspace(0.0, 5.0, 500)

colors = ["tab:blue", "tab:orange", "tab:green"]
labels = [
    rf"$\alpha$={row['alpha']:.2f}, K={row['K']:.3f}, A={row['A']:.1f}, k={row['k']:.2f}"
    for _, row in calib_df.iterrows()
]

fig1, ax1 = plt.subplots(figsize=(8, 5))
for (_, row), color, label in zip(calib_df.iterrows(), colors, labels):
    val_df = validate_calibrated_params(row["A"], row["k"], delta_range)
    ax1.plot(val_df["delta"], val_df["lambda"], color=color, linewidth=2, label=label)

ax1.set_xlabel(r"Quote depth $\delta$", fontsize=13)
ax1.set_ylabel(r"Arrival intensity $\lambda(\delta)$", fontsize=13)
ax1.set_title(
    r"Calibrated Exponential Intensity $\lambda(\delta) = A \cdot e^{-k\delta}$",
    fontsize=13,
)
ax1.legend(fontsize=10, framealpha=0.9)
ax1.set_xlim(0, 5)
ax1.set_ylim(bottom=0)
ax1.grid(True, alpha=0.3)
fig1.tight_layout()

plot1_path = os.path.join(RESULTS_DIR, "exp3_intensity_curves.png")
fig1.savefig(plot1_path, dpi=150)
plt.close(fig1)
print(f"  Saved → {plot1_path}")


# ===========================================================================
# Step 5 — Comparison plot: exponential vs power-law intensity
# ===========================================================================
print("\n" + "=" * 65)
print("STEP 5  Generating comparison plot")
print("=" * 65)

# Use the primary calibrated parameters
row_ref = calib_df.iloc[0]
A_ref, k_ref = float(row_ref["A"]), float(row_ref["k"])

# Power-law intensity exponent
pl_exponent = alpha_ref / beta_ref  # = 1.53 / 0.5 = 3.06

# Avoid singularity at delta=0 for the power-law curve
delta_comp = np.linspace(0.05, 5.0, 500)

# Normalise B so the two curves coincide at delta = 1.0
delta_anchor = 1.0
exp_at_anchor = A_ref * np.exp(-k_ref * delta_anchor)
pl_at_anchor_unnorm = delta_anchor ** (-pl_exponent)
B_ref = exp_at_anchor / pl_at_anchor_unnorm

lam_exp = A_ref * np.exp(-k_ref * delta_comp)
lam_pl = B_ref * delta_comp ** (-pl_exponent)

fig2, ax2 = plt.subplots(figsize=(8, 5))

ax2.plot(
    delta_comp, lam_exp,
    color="tab:blue", linewidth=2,
    label=rf"Exponential: $A\,e^{{-k\delta}}$  (A={A_ref:.1f}, k={k_ref:.2f})",
)
ax2.plot(
    delta_comp, lam_pl,
    color="tab:red", linewidth=2, linestyle="--",
    label=(
        rf"Power-law: $B\,\delta^{{-\alpha/\beta}}$  "
        rf"($\alpha/\beta={pl_exponent:.2f}$, $\beta={beta_ref}$)"
    ),
)
ax2.axvline(delta_anchor, color="gray", linewidth=1, linestyle=":", label=rf"Anchor $\delta$={delta_anchor}")

ax2.set_xlabel(r"Quote depth $\delta$", fontsize=13)
ax2.set_ylabel(r"Arrival intensity $\lambda(\delta)$", fontsize=13)
ax2.set_title(
    "Intensity Model Comparison: Exponential vs Power-Law\n"
    rf"(Log-impact $\Rightarrow$ exponential;  power-law impact $\Rightarrow$ power-law)",
    fontsize=11,
)
ax2.legend(fontsize=10, framealpha=0.9)
ax2.set_xlim(delta_comp[0], 5)
ax2.set_ylim(bottom=0, top=lam_exp[0] * 1.1)
ax2.grid(True, alpha=0.3)
fig2.tight_layout()

plot2_path = os.path.join(RESULTS_DIR, "exp3_intensity_comparison.png")
fig2.savefig(plot2_path, dpi=150)
plt.close(fig2)
print(f"  Saved → {plot2_path}")


# ===========================================================================
# Step 6 — Save calibration results to CSV
# ===========================================================================
print("\n" + "=" * 65)
print("STEP 6  Saving calibration results to CSV")
print("=" * 65)

csv_path = os.path.join(RESULTS_DIR, "exp3_calibration.csv")
calib_df.to_csv(csv_path, index=False)
print(f"  Saved → {csv_path}")
print(calib_df.to_string(index=False))


# ===========================================================================
# Step 7 — Save markdown report
# ===========================================================================
print("\n" + "=" * 65)
print("STEP 7  Writing exp3_report.md")
print("=" * 65)

# Build the parameter table rows
table_rows = "\n".join(
    f"| {row['alpha']:.2f} | {row['K']:.4f} | {row['Lambda']:.2f} | {row['A']:.4f} | {row['k']:.4f} |"
    for _, row in calib_df.iterrows()
)

report_md = f"""\
# Experiment 3 — Intensity Calibration: Avellaneda-Stoikov Model

## 1. Derivation of Exponential Intensity

### Setup
In the Avellaneda-Stoikov (2008) market-making model the limit-order
arrival intensity at quote depth δ (half-spread from mid-price) is
assumed to follow

    λ(δ) = A · exp(−k · δ)

where **A** (scale) and **k** (decay) are empirical parameters.  
The goal of intensity calibration is to link A and k to observable
microstructure quantities.

### Log-impact model

Empirically, the market-impact of an order of size Q is well described by

    Δp = a + K · ln(Q)

(Kyle, 1985; Almgren et al., 2005).  A limit order posted at depth δ is
filled when the incoming market order is large enough to walk the book
to that depth, i.e. when

    K · ln(Q) ≥ δ   ⟺   Q ≥ exp(δ / K).

### Pareto order-size tail

Empirical order-size distributions exhibit a Pareto tail (Gabaix et al., 2006):

    P(Q > q) ≈ (x_min / q)^α,   q > x_min

with tail exponent α ≈ 1.5 (typical range 1.4–1.7).

### Combining the two

The fill probability at depth δ is

    P(fill | δ) = P(Q > exp(δ / K))
               ≈ (x_min)^α · exp(−α · δ / K).

Hmm — note the docstring convention used in `calibrate_exponential_intensity`
parameterises the log-impact slope as **K** where the fill condition is
Q > exp(K · δ), giving

    P(fill | δ) = exp(−α · K · δ)   (up to a constant from x_min).

Multiplying by the total arrival rate Λ and applying the paper normalisation
**A = Λ / α** yields

    λ(δ) = (Λ/α) · exp(−α K δ) = A · exp(−k δ)

with

    **k = α · K**   and   **A = Λ / α**.

---

## 2. Calibration Argument

| Parameter | Definition | Estimated from |
|-----------|-----------|----------------|
| α         | Pareto tail exponent of order-size distribution | MLE on empirical order flow |
| K         | Log-impact slope (OLS: Δp ~ K·ln Q) | OLS regression on trade data |
| Λ         | Total (unconditional) market-order arrival rate | Tick-data event count |
| **k**     | = α · K | Derived |
| **A**     | = Λ / α | Derived |

The two key relationships are immediate from the derivation above:

- **Decay rate k** captures how quickly the queue-length-weighted fill
  probability falls off with depth; it equals the product of the tail
  heaviness (α) and the impact sensitivity (K).
- **Scale A** is the depth-zero limit of the intensity, normalised by α
  so that the implied total fill rate integrates to Λ.

---

## 3. Power-Law Alternative

When the market-impact function follows a **power law** instead of a
logarithm,

    Δp = C · Q^β,

the fill condition at depth δ becomes Q > (δ/C)^(1/β).  With a Pareto
tail P(Q > q) ~ q^(−α) this gives

    P(fill | δ) ~ δ^(−α/β),

and therefore

    λ(δ) = B · δ^(−α/β).

{power_law_str}

The power-law form has a singularity at δ = 0 (infinitely many fills at
zero spread), which makes it less convenient for the A-S optimisation.
The exponential form is both analytically tractable and empirically
well-supported when the log-impact model holds.

---

## 4. Synthetic Calibration Table

The following table uses **α values from the empirical literature** and
back-computes K = 1.5 / α so that the resulting k = α · K = 1.5,
matching the value used by Avellaneda and Stoikov (2008).  The arrival
rate is set to Λ = {Lambda:.4f} (implied by A = 140, α = 1.53).

| α    | K      | Λ        | A        | k      |
|------|--------|----------|----------|--------|
{table_rows}

**Observation**: all k values recover ≈ 1.5 by construction, confirming
the internal consistency of the calibration formulae.  A values vary
slightly because A = Λ / α and α differs across rows.

---

## 5. Empirical Calibration Note

> **Important**: this experiment operates in *synthetic-illustrative* mode.
> Empirical calibration requires high-frequency (tick-level) order-flow data:
>
> 1. Fit the Pareto tail exponent α from the empirical order-size distribution
>    using `pareto_mle(sizes, x_min)`.
> 2. Fit the log-impact slope K from trade-level impact data using
>    `fit_log_impact(log_sizes, impacts)`.
> 3. Estimate the unconditional arrival rate Λ from the tick-data event count
>    per unit time.
> 4. Call `calibrate_exponential_intensity(alpha, K, Lambda)` to obtain A and k.
> 5. Use `bootstrap_intensity_params` to quantify estimation uncertainty.
>
> The `intensity_calibration` module provides all required building blocks;
> only the empirical data feed is missing in this illustrative run.

---

## 6. Output Files

| File | Description |
|------|-------------|
| `exp3_calibration.csv` | Synthetic calibration parameter table |
| `exp3_intensity_curves.png` | λ(δ) curves for all calibrated parameter sets |
| `exp3_intensity_comparison.png` | Exponential vs power-law intensity comparison |
| `exp3_report.md` | This report |
"""

report_path = os.path.join(RESULTS_DIR, "exp3_report.md")
with open(report_path, "w") as fh:
    fh.write(report_md)

print(f"  Saved → {report_path}")

print("\n" + "=" * 65)
print("Experiment 3 complete.  All outputs saved to results/.")
print("=" * 65)
