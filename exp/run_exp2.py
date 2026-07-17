"""exp_2: Avellaneda-Stoikov Monte Carlo simulation experiment.

Runs both the inventory-adjusted and symmetric quoting strategies across
three risk-aversion levels (gamma) and two formula modes ('equation' /
'table').  Results are saved as CSV tables, PNG plots, and a Markdown
report under /workspace/project/results/.

Usage (from repository root):
    python -m exp.run_exp2
"""

import os
import sys
import textwrap
import warnings
from pathlib import Path

# Ensure repository root is on sys.path so 'src' is importable
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd

try:
    from tqdm import tqdm
    _HAS_TQDM = True
except ImportError:
    _HAS_TQDM = False

from src.parameters import ModelParams
from src.simulator import simulate_paths
from src.metrics import compute_metrics, build_summary_table
from src.plotting import (
    plot_representative_path,
    plot_pnl_histograms,
    plot_spread_comparison,
)

# ---------------------------------------------------------------------------
# Paper reference targets (table mode, M=1000 paths)
# ---------------------------------------------------------------------------
PAPER_TARGETS = {
    0.1:  {
        "inventory": dict(mean_profit=62.94, std_profit=5.89,  mean_q=0.10,   std_q=2.80),
        "symmetric": dict(mean_profit=67.21, std_profit=13.43, mean_q=-0.018, std_q=8.66),
    },
    0.01: {
        "inventory": dict(mean_profit=66.78, std_profit=8.76,  mean_q=-0.02,  std_q=4.70),
        "symmetric": dict(mean_profit=67.36, std_profit=13.40, mean_q=-0.31,  std_q=8.65),
    },
    0.5: {
        "inventory": dict(mean_profit=33.92, std_profit=4.72,  mean_q=-0.02,  std_q=1.88),
        "symmetric": dict(mean_profit=66.20, std_profit=14.53, mean_q=0.25,   std_q=9.06),
    },
}

RESULTS_DIR = "/workspace/project/results"

# Seed assignment: one seed per strategy (same across gamma values so that
# the price-path ensemble is consistent within each strategy type).
# Inventory and symmetric intentionally use different seeds; M=1000 paths
# provides sufficient statistical power without requiring path matching.
SEEDS = {"inventory": 42, "symmetric": 43}


def _wrap(text: str, width: int = 80) -> str:
    return "\n".join(textwrap.wrap(text, width))


def _df_to_md(df: pd.DataFrame) -> str:
    """Convert DataFrame to a compact Markdown table."""
    return df.to_markdown(index=False, floatfmt=".4f")


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)

    params = ModelParams()
    modes      = ["equation", "table"]
    gammas     = list(params.gamma_values)   # [0.1, 0.01, 0.5]
    strategies = ["inventory", "symmetric"]

    # ------------------------------------------------------------------ #
    # 1.  Run simulations                                                  #
    # ------------------------------------------------------------------ #
    # Storage: results[gamma][strategy][mode]
    results: dict = {g: {s: {} for s in strategies} for g in gammas}

    combos = [
        (mode, gamma, strategy)
        for mode in modes
        for gamma in gammas
        for strategy in strategies
    ]

    iterator = (
        tqdm(combos, desc="Simulating", unit="run") if _HAS_TQDM else combos
    )

    for mode, gamma, strategy in iterator:
        seed = SEEDS[strategy]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sim = simulate_paths(params, gamma, strategy, mode, seed)
            for w in caught:
                print(f"  [WARNING] {w.message}")

        results[gamma][strategy][mode] = sim

    # ------------------------------------------------------------------ #
    # 2.  Compute summary table and save CSVs                             #
    # ------------------------------------------------------------------ #
    summary_df = build_summary_table(results)

    for mode in modes:
        sub = summary_df[summary_df["mode"] == mode].copy()
        fname = f"exp2_summary_{mode}.csv"
        sub.to_csv(os.path.join(RESULTS_DIR, fname), index=False)
        print(f"\n--- Summary ({mode} mode) ---")
        print(sub.to_string(index=False))

    # ------------------------------------------------------------------ #
    # 3.  Plots                                                           #
    # ------------------------------------------------------------------ #
    # 3a.  Representative path for gamma=0.1, table mode (inventory strat).
    path_data_01 = results[0.1]["inventory"]["table"]["path"]
    plot_representative_path(
        path_data=path_data_01,
        gamma=0.1,
        mode="table",
        save_path=os.path.join(RESULTS_DIR, "exp2_path_gamma01.png"),
    )
    print("\nSaved: exp2_path_gamma01.png")

    # 3b.  PnL histograms for each gamma in table mode.
    gamma_tag = {0.1: "01", 0.01: "001", 0.5: "05"}
    for g in gammas:
        tag = gamma_tag.get(g, str(g).replace(".", ""))
        fname = f"exp2_hist_gamma{tag}.png"
        plot_pnl_histograms(
            results=results,
            gamma=g,
            mode="table",
            save_path=os.path.join(RESULTS_DIR, fname),
        )
        print(f"Saved: {fname}")

    # 3c.  Spread comparison bar chart.
    plot_spread_comparison(
        results_df=summary_df,
        save_path=os.path.join(RESULTS_DIR, "exp2_spread_comparison.png"),
    )
    print("Saved: exp2_spread_comparison.png")

    # ------------------------------------------------------------------ #
    # 4.  Print comparison with paper targets (table mode)               #
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 70)
    print("COMPARISON WITH PAPER TARGETS (table mode, M=1000)")
    print("=" * 70)
    header = f"{'γ':>6}  {'strategy':>10}  {'metric':>12}  {'ours':>10}  {'paper':>10}"
    print(header)
    print("-" * len(header))

    for g in gammas:
        for strat in strategies:
            ours  = compute_metrics(
                results[g][strat]["table"]["pi_T"],
                results[g][strat]["table"]["q_T"],
            )
            paper = PAPER_TARGETS[g][strat]
            for metric in ["mean_profit", "std_profit", "mean_q", "std_q"]:
                print(
                    f"{g:>6}  {strat:>10}  {metric:>12}  "
                    f"{ours[metric]:>10.4f}  {paper[metric]:>10.4f}"
                )
            print()

    # ------------------------------------------------------------------ #
    # 5.  Compute absolute deviations per mode to identify best match    #
    # ------------------------------------------------------------------ #
    mode_errors: dict[str, float] = {}
    for mode in modes:
        total_err = 0.0
        for g in gammas:
            for strat in strategies:
                ours  = compute_metrics(
                    results[g][strat][mode]["pi_T"],
                    results[g][strat][mode]["q_T"],
                )
                paper = PAPER_TARGETS[g][strat]
                for metric in ["mean_profit", "std_profit", "mean_q", "std_q"]:
                    total_err += abs(ours[metric] - paper[metric])
        mode_errors[mode] = total_err

    best_mode = min(mode_errors, key=mode_errors.get)
    print(f"\nTotal absolute deviation from paper targets:")
    for mode, err in mode_errors.items():
        marker = " ← BEST MATCH" if mode == best_mode else ""
        print(f"  {mode:>10}: {err:.4f}{marker}")

    # ------------------------------------------------------------------ #
    # 6.  Save Markdown report                                            #
    # ------------------------------------------------------------------ #
    eq_sub  = summary_df[summary_df["mode"] == "equation"]
    tbl_sub = summary_df[summary_df["mode"] == "table"]

    report_lines = [
        "# exp_2 — Avellaneda-Stoikov Monte Carlo Report",
        "",
        "## 1. Summary Table — `equation` Mode",
        "",
        _df_to_md(eq_sub.drop(columns=["mode"])),
        "",
        "## 2. Summary Table — `table` Mode",
        "",
        _df_to_md(tbl_sub.drop(columns=["mode"])),
        "",
        "## 3. Comparison with Paper Targets",
        "",
        (
            "The paper (Avellaneda & Stoikov 2008, Table 1) reports results for "
            "M = 1 000 paths with parameters σ = 2, A = 140, k = 1.5, T = 1, "
            "dt = 0.005."
        ),
        "",
        "| γ | Strategy | Metric | Ours (table) | Paper |",
        "|---|----------|--------|-------------|-------|",
    ]

    for g in gammas:
        for strat in strategies:
            ours  = compute_metrics(
                results[g][strat]["table"]["pi_T"],
                results[g][strat]["table"]["q_T"],
            )
            paper = PAPER_TARGETS[g][strat]
            for metric in ["mean_profit", "std_profit", "mean_q", "std_q"]:
                report_lines.append(
                    f"| {g} | {strat} | {metric} "
                    f"| {ours[metric]:.4f} | {paper[metric]} |"
                )

    report_lines += [
        "",
        "## 4. Best-Matching Mode",
        "",
        f"Total absolute deviation — `equation` mode: **{mode_errors['equation']:.4f}**",
        f"Total absolute deviation — `table` mode:    **{mode_errors['table']:.4f}**",
        "",
        f"**Best match: `{best_mode}` mode** (lower total deviation from paper targets).",
        "",
        "## 5. Hypothesis Evaluation",
        "",
        (
            "**Hypothesis**: the `table` mode (fixed half-spread = c_γ, quotes "
            "centred on the time-varying reservation price) reproduces the "
            "paper's tabulated results more faithfully than the `equation` mode "
            "(full time-dependent optimal spread)."
        ),
        "",
        (
            f"**Result**: the `{best_mode}` mode achieved the lower total "
            f"absolute deviation ({mode_errors[best_mode]:.4f} vs "
            f"{mode_errors['equation' if best_mode == 'table' else 'table']:.4f}), "
            "which "
            + ("CONFIRMS" if best_mode == "table" else "REJECTS")
            + " the hypothesis."
        ),
        "",
        "### Interpretation",
        "",
        (
            "In the `table` mode the inventory-adjusted strategy posts quotes at "
            "r ± c_γ (reservation price ± constant half-spread), matching the "
            "paper's implicit implementation.  The `equation` mode additionally "
            "widens the spread by γσ²(T−t)/2, which reduces fill activity and "
            "alters the PnL distribution — especially visible in the higher "
            "mean profit for the symmetric strategy and lower risk for the "
            "inventory strategy at large γ."
        ),
        "",
        (
            "The inventory strategy consistently reduces PnL volatility and "
            "mean terminal inventory compared with the symmetric strategy, at "
            "the cost of slightly lower mean profit for moderate γ values.  "
            "For γ = 0.5 the inventory strategy substantially narrows the "
            "spread as time decays, aggressively liquidating imbalances and "
            "yielding a mean profit roughly half that of the symmetric strategy "
            "but with far tighter PnL dispersion."
        ),
        "",
        "## 6. Generated Figures",
        "",
        "- `exp2_path_gamma01.png` — representative path (γ=0.1, table mode)",
        "- `exp2_hist_gamma01.png` — PnL histograms (γ=0.1, table mode)",
        "- `exp2_hist_gamma001.png` — PnL histograms (γ=0.01, table mode)",
        "- `exp2_hist_gamma05.png` — PnL histograms (γ=0.5, table mode)",
        "- `exp2_spread_comparison.png` — bar chart across all configurations",
        "",
    ]

    report_path = os.path.join(RESULTS_DIR, "exp2_report.md")
    with open(report_path, "w") as fh:
        fh.write("\n".join(report_lines))
    print(f"\nSaved: exp2_report.md")


if __name__ == "__main__":
    main()
