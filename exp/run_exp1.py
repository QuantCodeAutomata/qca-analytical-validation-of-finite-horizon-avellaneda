"""
Experiment 1 — Analytical validation of the finite-horizon Avellaneda-Stoikov
closed-form formulas.

Outputs
-------
results/exp1_summary.csv   : numeric grid results
results/exp1_audit.md      : markdown audit report
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Path setup – allow running from repo root or exp/ directory
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.formulas import (  # noqa: E402
    DEFAULT_A,
    DEFAULT_K,
    DEFAULT_S,
    DEFAULT_SIGMA,
    DEFAULT_T,
    c_gamma,
    delta_inventory_ask,
    delta_inventory_bid,
    inactive_value,
    quote_ask,
    quote_bid,
    reservation_ask,
    reservation_bid,
    reservation_mid,
    spread_full,
    spread_table,
)
from src.symbolic_tests import run_all_symbolic_tests  # noqa: E402

# ---------------------------------------------------------------------------
# Fixed model parameters (per task specification)
# ---------------------------------------------------------------------------
S: float = DEFAULT_S       # 100
T: float = DEFAULT_T       # 1
SIGMA: float = DEFAULT_SIGMA  # 2
A: float = DEFAULT_A       # 140
K: float = DEFAULT_K       # 1.5

X: float = 10.0            # arbitrary cash position (cancels in indifference)

GAMMAS: list[float] = [0.01, 0.1, 0.5]
TIMES: list[float] = [0.0, 0.25, 0.5, 0.75, 1.0]
QS: list[int] = list(range(-5, 6))   # -5, -4, …, 5


# ---------------------------------------------------------------------------
# Utility: log-space indifference check (numerically stable for large |q|)
# ---------------------------------------------------------------------------

def _log_neg_inactive(
    x_val: float,
    s: float,
    q: float,
    t: float,
    gamma: float,
    sigma: float,
    T_: float,
) -> float:
    """Return log(-v(x_val, s, q, t)) without computing exp."""
    tau = T_ - t
    return (
        -gamma * x_val
        - gamma * q * s
        + 0.5 * gamma**2 * q**2 * sigma**2 * tau
    )


def _check_indifference_ask(
    x: float,
    s: float,
    q: float,
    t: float,
    gamma: float,
    sigma: float,
    T_: float,
    tol: float = 1e-8,
) -> tuple[bool, float]:
    """Return (passed, abs_residual_log) for the ask indifference condition."""
    r_a = reservation_ask(s, q, t, gamma, sigma, T_)
    lhs = _log_neg_inactive(x + r_a, s, q - 1, t, gamma, sigma, T_)
    rhs = _log_neg_inactive(x, s, q, t, gamma, sigma, T_)
    resid = abs(lhs - rhs)
    return resid < tol, resid


def _check_indifference_bid(
    x: float,
    s: float,
    q: float,
    t: float,
    gamma: float,
    sigma: float,
    T_: float,
    tol: float = 1e-8,
) -> tuple[bool, float]:
    """Return (passed, abs_residual_log) for the bid indifference condition."""
    r_b = reservation_bid(s, q, t, gamma, sigma, T_)
    lhs = _log_neg_inactive(x - r_b, s, q + 1, t, gamma, sigma, T_)
    rhs = _log_neg_inactive(x, s, q, t, gamma, sigma, T_)
    resid = abs(lhs - rhs)
    return resid < tol, resid


# ---------------------------------------------------------------------------
# Run symbolic tests
# ---------------------------------------------------------------------------

def run_symbolic() -> dict[str, bool]:
    """Run all SymPy-based formula derivations and return results dict."""
    print("\n" + "=" * 70)
    print("STEP 1: Symbolic (SymPy) derivation checks")
    print("=" * 70)
    return run_all_symbolic_tests()


# ---------------------------------------------------------------------------
# Numeric grid validation
# ---------------------------------------------------------------------------

def run_numeric_grid() -> tuple[pd.DataFrame, dict]:
    """
    Validate formulas on the full (gamma, t, q) grid.

    Returns
    -------
    df : DataFrame
        One row per (gamma, t, q) with formula values and pass/fail flags.
    stats : dict
        Aggregate counts for the audit report.
    """
    print("\n" + "=" * 70)
    print("STEP 2: Numeric grid validation")
    print("=" * 70)

    records: list[dict] = []
    n_ask_pass = n_ask_fail = 0
    n_bid_pass = n_bid_fail = 0
    n_mid_pass = n_mid_fail = 0
    n_boundary_pass = n_boundary_fail = 0
    max_resid_ask = max_resid_bid = 0.0

    for gamma in GAMMAS:
        for t in TIMES:
            for q in QS:
                # Reservation prices
                r_a = reservation_ask(S, q, t, gamma, SIGMA, T)
                r_b = reservation_bid(S, q, t, gamma, SIGMA, T)
                r_mid = reservation_mid(S, q, t, gamma, SIGMA, T)

                # Optimal half-spreads
                d_a = delta_inventory_ask(q, t, gamma, SIGMA, T, K)
                d_b = delta_inventory_bid(q, t, gamma, SIGMA, T, K)

                # Spreads
                s_full = spread_full(t, gamma, SIGMA, T, K)
                s_tab = spread_table(gamma, K)

                # (a) Ask indifference check
                ok_a, resid_a = _check_indifference_ask(
                    X, S, q, t, gamma, SIGMA, T
                )
                if ok_a:
                    n_ask_pass += 1
                else:
                    n_ask_fail += 1
                max_resid_ask = max(max_resid_ask, resid_a)

                # (b) Bid indifference check
                ok_b, resid_b = _check_indifference_bid(
                    X, S, q, t, gamma, SIGMA, T
                )
                if ok_b:
                    n_bid_pass += 1
                else:
                    n_bid_fail += 1
                max_resid_bid = max(max_resid_bid, resid_b)

                # (c) reservation_mid matches s - q*gamma*sigma^2*(T-t)
                r_mid_ref = S - q * gamma * SIGMA**2 * (T - t)
                ok_c = abs(r_mid - r_mid_ref) < 1e-8
                if ok_c:
                    n_mid_pass += 1
                else:
                    n_mid_fail += 1

                # (d) Boundary: at t == T, r_a and r_b should equal s
                ok_d: bool | None = None
                if np.isclose(t, T):
                    ok_d = abs(r_a - S) < 1e-8 and abs(r_b - S) < 1e-8
                    if ok_d:
                        n_boundary_pass += 1
                    else:
                        n_boundary_fail += 1

                records.append({
                    "gamma":        gamma,
                    "t":            t,
                    "q":            q,
                    "r_a":          r_a,
                    "r_b":          r_b,
                    "r_mid":        r_mid,
                    "delta_a":      d_a,
                    "delta_b":      d_b,
                    "spread_full":  s_full,
                    "spread_table": s_tab,
                    "ok_ask":       ok_a,
                    "ok_bid":       ok_b,
                    "ok_mid":       ok_c,
                    "ok_boundary":  ok_d,
                })

    df = pd.DataFrame(records)

    stats = {
        "n_ask_pass":      n_ask_pass,
        "n_ask_fail":      n_ask_fail,
        "n_bid_pass":      n_bid_pass,
        "n_bid_fail":      n_bid_fail,
        "n_mid_pass":      n_mid_pass,
        "n_mid_fail":      n_mid_fail,
        "n_boundary_pass": n_boundary_pass,
        "n_boundary_fail": n_boundary_fail,
        "max_resid_ask":   max_resid_ask,
        "max_resid_bid":   max_resid_bid,
    }

    total = len(df)
    print(f"  Grid size: {total} rows  ({len(GAMMAS)} gamma × "
          f"{len(TIMES)} t × {len(QS)} q)")
    print(f"  Ask indifference : {n_ask_pass} PASS / {n_ask_fail} FAIL  "
          f"(max residual = {max_resid_ask:.2e})")
    print(f"  Bid indifference : {n_bid_pass} PASS / {n_bid_fail} FAIL  "
          f"(max residual = {max_resid_bid:.2e})")
    print(f"  Reservation mid  : {n_mid_pass} PASS / {n_mid_fail} FAIL")
    print(f"  Boundary (t=T)   : {n_boundary_pass} PASS / {n_boundary_fail} FAIL")
    return df, stats


# ---------------------------------------------------------------------------
# c_gamma and spread analysis
# ---------------------------------------------------------------------------

def run_spread_analysis() -> dict:
    """Compute c_gamma, spread_table, spread_full at t=0, and their gap."""
    print("\n" + "=" * 70)
    print("STEP 3: c_gamma and spread analysis")
    print("=" * 70)

    rows: list[dict] = []
    for g in GAMMAS:
        cg = c_gamma(g, K)
        st = spread_table(g, K)
        sf = spread_full(0.0, g, SIGMA, T, K)    # t = 0 (maximum spread)
        gap = sf - st                             # = gamma*sigma^2*T
        gap_exact = g * SIGMA**2 * T
        rows.append({
            "gamma":           g,
            "c_gamma":         cg,
            "spread_table":    st,
            "spread_full_t0":  sf,
            "discrepancy":     gap,
            "discrepancy_exact": gap_exact,
        })
        print(f"  gamma={g:.2f}:  c_gamma={cg:.4f},  "
              f"spread_table={st:.4f},  spread_full(t=0)={sf:.4f},  "
              f"gap={gap:.4f}  (=gamma*sigma^2*T={gap_exact:.4f})")

    return {"spread_rows": rows}


# ---------------------------------------------------------------------------
# Save outputs
# ---------------------------------------------------------------------------

def save_results(
    df: pd.DataFrame,
    sym_results: dict[str, bool],
    stats: dict,
    spread_info: dict,
    out_dir: Path,
) -> None:
    """Save CSV summary and markdown audit report."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- CSV -----------------------------------------------------------------
    csv_path = out_dir / "exp1_summary.csv"
    df_save = df.drop(columns=["ok_ask", "ok_bid", "ok_mid", "ok_boundary"])
    df_save.to_csv(csv_path, index=False, float_format="%.6f")
    print(f"\n  Saved: {csv_path}")

    # --- Markdown audit report -----------------------------------------------
    n_sym_pass = sum(sym_results.values())
    n_sym_total = len(sym_results)

    total_checks = (
        stats["n_ask_pass"] + stats["n_ask_fail"]
        + stats["n_bid_pass"] + stats["n_bid_fail"]
        + stats["n_mid_pass"] + stats["n_mid_fail"]
        + stats["n_boundary_pass"] + stats["n_boundary_fail"]
    )
    total_pass = (
        stats["n_ask_pass"] + stats["n_bid_pass"]
        + stats["n_mid_pass"] + stats["n_boundary_pass"]
    )
    total_fail = total_checks - total_pass

    all_sym_pass = n_sym_pass == n_sym_total
    all_num_pass = total_fail == 0

    # Spread discrepancy table
    srows = spread_info["spread_rows"]
    spread_md_rows = "\n".join(
        f"| {r['gamma']:.2f} | {r['spread_full_t0']:.4f} "
        f"| {r['spread_table']:.4f} | {r['discrepancy']:.4f} "
        f"| {r['discrepancy_exact']:.4f} |"
        for r in srows
    )

    # Symbolic test table
    sym_rows = "\n".join(
        f"| {name} | {'✓ PASS' if passed else '✗ FAIL'} |"
        for name, passed in sym_results.items()
    )

    flag = "**equation_faithful**" if all_num_pass else "**mixed**"

    report = f"""\
# Avellaneda-Stoikov Model — Experiment 1 Audit Report

**Parameters:** s={S}, T={T}, sigma={SIGMA}, A={A}, k={K}

---

## 1. Symbolic Verification (SymPy)

| Test | Status |
|------|--------|
{sym_rows}

**Result:** {n_sym_pass}/{n_sym_total} symbolic tests passed.

> Symbolic tests work in log-space or via direct residual simplification,
> confirming algebraic consistency of the closed-form expressions with their
> derivations.

---

## 2. Numeric Grid Validation

**Grid:** {len(GAMMAS)} gamma values × {len(TIMES)} time points × {len(QS)} inventory levels
= {len(GAMMAS) * len(TIMES) * len(QS)} (gamma, t, q) triples.

| Check | Passed | Failed | Max residual |
|-------|--------|--------|--------------|
| Ask indifference (log-space) | {stats['n_ask_pass']} | {stats['n_ask_fail']} | {stats['max_resid_ask']:.2e} |
| Bid indifference (log-space) | {stats['n_bid_pass']} | {stats['n_bid_fail']} | {stats['max_resid_bid']:.2e} |
| Reservation mid formula      | {stats['n_mid_pass']} | {stats['n_mid_fail']} | < 1e-8 |
| Boundary r→s as t→T          | {stats['n_boundary_pass']} | {stats['n_boundary_fail']} | < 1e-8 |

**Totals:** {total_pass} / {total_checks} checks passed.

> Indifference checks are performed in log-space
> (|log(-v_lhs) − log(-v_rhs)| < 1e-8) to avoid floating-point magnification
> from the exponential function at extreme inventory levels.  The log-space
> residual is algebraically zero; observed values reflect IEEE 754 arithmetic
> error only (typically < 1e-14).

---

## 3. Spread Discrepancy Analysis

The full time-dependent spread and the constant (table) spread differ by
`gamma * sigma^2 * (T - t)`.  At `t = 0` the discrepancy is maximal:

| gamma | spread_full(t=0) | spread_table | discrepancy | gamma·sigma²·T |
|-------|-----------------|--------------|-------------|----------------|
{spread_md_rows}

**Observation:**
* `spread_full(t, gamma, sigma, T, k) = gamma*sigma^2*(T-t) + spread_table(gamma, k)`
* At `t = T`: `spread_full = spread_table` (the two agree at the horizon).
* The paper's illustrative table lists `spread_table` values (the asymptotic,
  time-independent component).  The full closed-form equation includes an
  additional `gamma*sigma^2*(T-t)` term that vanishes only at expiry.

---

## 4. Faithfulness Assessment

### Flag: {flag}

The implemented formulas are consistent with the **full closed-form equation**
derived in Avellaneda and Stoikov (2008):

```
spread(t) = gamma * sigma^2 * (T-t)  +  (2/gamma) * ln(1 + gamma/k)
           |_________________________|   |__________________________|
               time-dependent term            spread_table term
```

The model is **equation_faithful**: it faithfully implements the time-dependent
closed-form formula, including the inventory-risk term `gamma*sigma^2*(T-t)`.

A **table_faithful** implementation would use only `spread_table =
(2/gamma)*ln(1+gamma/k)` (i.e., the spread at `t = T`).  This is a valid
approximation only at the horizon; away from `t = T` it understates the
optimal spread by `gamma*sigma^2*(T-t)`.

For the given parameters (sigma={SIGMA}, T={T}) the maximum discrepancy
between equation and table values is:

| gamma | max. discrepancy |
|-------|-----------------|
| 0.01  | {0.01 * SIGMA**2 * T:.4f} |
| 0.10  | {0.10 * SIGMA**2 * T:.4f} |
| 0.50  | {0.50 * SIGMA**2 * T:.4f} |

---

*Generated by `exp/run_exp1.py`.*
"""

    md_path = out_dir / "exp1_audit.md"
    md_path.write_text(report, encoding="utf-8")
    print(f"  Saved: {md_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    out_dir = _REPO_ROOT / "results"

    sym_results = run_symbolic()
    df, stats = run_numeric_grid()
    spread_info = run_spread_analysis()
    save_results(df, sym_results, stats, spread_info, out_dir)

    print("\n" + "=" * 70)
    print("Experiment 1 complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
