"""Summary statistics and table-building utilities for exp_2 results."""

import numpy as np
import pandas as pd


def compute_metrics(pi_T: np.ndarray, q_T: np.ndarray) -> dict:
    """Compute summary statistics for one simulation run.

    Parameters
    ----------
    pi_T : ndarray, shape (M,)
        Terminal wealth across all Monte Carlo paths.
    q_T : ndarray, shape (M,)
        Terminal inventory across all Monte Carlo paths.

    Returns
    -------
    dict with keys ``mean_profit``, ``std_profit``, ``mean_q``, ``std_q``.
    Standard deviations use Bessel's correction (ddof=1).
    """
    return {
        "mean_profit": float(np.mean(pi_T)),
        "std_profit":  float(np.std(pi_T, ddof=1)),
        "mean_q":      float(np.mean(q_T)),
        "std_q":       float(np.std(q_T, ddof=1)),
    }


def build_summary_table(results: dict) -> pd.DataFrame:
    """Flatten the nested results dict into a tidy summary DataFrame.

    Parameters
    ----------
    results : dict
        Nested structure ``results[gamma][strategy][mode]`` where each leaf
        is the dict returned by ``simulate_paths``.

    Returns
    -------
    pd.DataFrame
        Columns: gamma, strategy, mode, mean_profit, std_profit, mean_q, std_q.
        Rows are sorted by mode → gamma → strategy for readability.
    """
    rows = []
    for gamma, strat_dict in results.items():
        for strategy, mode_dict in strat_dict.items():
            for mode, sim_result in mode_dict.items():
                m = compute_metrics(sim_result["pi_T"], sim_result["q_T"])
                rows.append(
                    {
                        "gamma":       gamma,
                        "strategy":    strategy,
                        "mode":        mode,
                        "mean_profit": round(m["mean_profit"], 4),
                        "std_profit":  round(m["std_profit"],  4),
                        "mean_q":      round(m["mean_q"],      4),
                        "std_q":       round(m["std_q"],       4),
                    }
                )

    df = pd.DataFrame(rows)
    df = df.sort_values(["mode", "gamma", "strategy"]).reset_index(drop=True)
    return df
