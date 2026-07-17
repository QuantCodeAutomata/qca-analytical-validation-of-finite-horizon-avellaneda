"""Visualisation utilities for the Avellaneda-Stoikov exp_2 results.

Matplotlib is configured to use the non-interactive 'Agg' backend so that
figures can be generated in headless environments.
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns


# ---------------------------------------------------------------------------
# Representative path
# ---------------------------------------------------------------------------

def plot_representative_path(
    path_data: dict,
    gamma: float,
    mode: str,
    save_path: str,
) -> None:
    """Plot mid-price, indifference price, and bid/ask quotes over time.

    Parameters
    ----------
    path_data : dict
        Path dict returned by ``simulate_paths`` (the ``'path'`` key).
        Must contain arrays ``t``, ``S``, ``r``, ``p_ask``, ``p_bid``.
    gamma : float
        Risk-aversion coefficient (used in the title).
    mode : str
        Formula mode (used in the title).
    save_path : str
        Full file path where the PNG will be saved.
    """
    t     = path_data["t"]
    S     = path_data["S"]
    r     = path_data["r"]
    p_ask = path_data["p_ask"]   # NaN at terminal step
    p_bid = path_data["p_bid"]

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(t, S,     color="steelblue",  linewidth=1.2, label="Mid-price $S_t$")
    ax.plot(t, r,     color="darkorange", linewidth=1.2, linestyle="--",
            label="Indifference price $r_t$")
    ax.plot(t, p_ask, color="firebrick",  linewidth=0.9, linestyle="-.",
            label="Ask quote $p^a_t$")
    ax.plot(t, p_bid, color="seagreen",   linewidth=0.9, linestyle=":",
            label="Bid quote $p^b_t$")

    ax.set_xlabel("Time $t$", fontsize=12)
    ax.set_ylabel("Price", fontsize=12)
    ax.set_title(
        f"Representative path — inventory strategy\n"
        f"$\\gamma={gamma}$, mode='{mode}'",
        fontsize=13,
    )
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# PnL histograms
# ---------------------------------------------------------------------------

def plot_pnl_histograms(
    results: dict,
    gamma: float,
    mode: str,
    save_path: str,
) -> None:
    """Overlay terminal PnL distributions for inventory and symmetric strategies.

    Parameters
    ----------
    results : dict
        Nested ``results[gamma][strategy][mode]`` as built in ``run_exp2.py``.
    gamma : float
        Risk-aversion coefficient to plot.
    mode : str
        Formula mode to extract from the results dict.
    save_path : str
        Full file path where the PNG will be saved.
    """
    pi_inv = results[gamma]["inventory"][mode]["pi_T"]
    pi_sym = results[gamma]["symmetric"][mode]["pi_T"]

    fig, ax = plt.subplots(figsize=(8, 5))

    bins = np.linspace(
        min(pi_inv.min(), pi_sym.min()),
        max(pi_inv.max(), pi_sym.max()),
        50,
    )

    ax.hist(pi_inv, bins=bins, alpha=0.55, color="steelblue",
            label=f"Inventory  (μ={pi_inv.mean():.2f}, σ={pi_inv.std(ddof=1):.2f})",
            edgecolor="white", linewidth=0.4)
    ax.hist(pi_sym, bins=bins, alpha=0.55, color="firebrick",
            label=f"Symmetric  (μ={pi_sym.mean():.2f}, σ={pi_sym.std(ddof=1):.2f})",
            edgecolor="white", linewidth=0.4)

    ax.axvline(pi_inv.mean(), color="steelblue", linestyle="--", linewidth=1.5)
    ax.axvline(pi_sym.mean(), color="firebrick",  linestyle="--", linewidth=1.5)

    ax.set_xlabel("Terminal PnL $\\Pi_T$", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(
        f"Terminal PnL distribution — $\\gamma={gamma}$, mode='{mode}'",
        fontsize=13,
    )
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Spread comparison bar chart
# ---------------------------------------------------------------------------

def plot_spread_comparison(
    results_df: pd.DataFrame,
    save_path: str,
) -> None:
    """Bar chart of mean profit (with std error bars) across all configurations.

    Shows one subplot per formula mode; within each subplot, bars are grouped
    by gamma value and coloured by strategy.

    Parameters
    ----------
    results_df : pd.DataFrame
        DataFrame returned by ``build_summary_table``.
    save_path : str
        Full file path where the PNG will be saved.
    """
    modes = results_df["mode"].unique()
    n_modes = len(modes)

    palette = {"inventory": "steelblue", "symmetric": "firebrick"}
    strategies = results_df["strategy"].unique()
    gammas = sorted(results_df["gamma"].unique())
    n_gammas = len(gammas)
    n_strats = len(strategies)

    bar_width = 0.35
    x = np.arange(n_gammas)

    fig, axes = plt.subplots(1, n_modes, figsize=(6 * n_modes, 5), sharey=False)
    if n_modes == 1:
        axes = [axes]

    for ax, mode in zip(axes, sorted(modes)):
        sub = results_df[results_df["mode"] == mode]
        for i, strat in enumerate(sorted(strategies)):
            s = sub[sub["strategy"] == strat].set_index("gamma")
            means = [s.loc[g, "mean_profit"] if g in s.index else 0.0 for g in gammas]
            stds  = [s.loc[g, "std_profit"]  if g in s.index else 0.0 for g in gammas]
            offset = (i - (n_strats - 1) / 2.0) * bar_width
            bars = ax.bar(
                x + offset, means, bar_width,
                yerr=stds, capsize=4,
                color=palette.get(strat, f"C{i}"),
                alpha=0.8, label=strat,
            )

        ax.set_xticks(x)
        ax.set_xticklabels([f"γ={g}" for g in gammas], fontsize=11)
        ax.set_xlabel("Risk aversion γ", fontsize=12)
        ax.set_ylabel("Mean terminal PnL", fontsize=12)
        ax.set_title(f"Strategy comparison — mode='{mode}'", fontsize=13)
        ax.legend(fontsize=10)
        ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        "Mean profit ± std across strategies and γ values",
        fontsize=14, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
