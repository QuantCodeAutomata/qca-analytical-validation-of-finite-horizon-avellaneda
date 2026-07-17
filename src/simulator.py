"""Vectorised Monte Carlo simulation engine for the Avellaneda-Stoikov model.

All M paths are advanced simultaneously at every time step, keeping the
per-step Python overhead to a minimum.  A single representative path
(path index 0) is recorded in full for diagnostic plots.
"""

import warnings
import numpy as np

from src.parameters import ModelParams
from src.strategies import inventory_quotes_eq, symmetric_quotes, c_gamma_val

_STRATEGY_FN = {
    "inventory": inventory_quotes_eq,
    "symmetric": symmetric_quotes,
}


def simulate_paths(
    params: ModelParams,
    gamma: float,
    strategy: str,
    mode: str,
    seed: int,
) -> dict:
    """Simulate ``params.M`` independent paths and return aggregated results.

    Parameters
    ----------
    params : ModelParams
        All model constants.
    gamma : float
        Risk-aversion coefficient for this run.
    strategy : {'inventory', 'symmetric'}
        Quoting strategy to apply at every step.
    mode : {'equation', 'table'}
        Formula variant passed to the strategy function.
    seed : int
        NumPy random seed (set before any draw so results are reproducible).

    Returns
    -------
    dict with keys:

    ``pi_T``  : ndarray, shape (M,)
        Terminal wealth  Pi_T = x_N + q_N * S_N  for every path.
    ``q_T``   : ndarray, shape (M,)
        Terminal inventory for every path.
    ``path``  : dict
        Full time-series of the representative path (index 0), with arrays
        ``t``, ``S``, ``q``, ``x``, ``r``, ``p_ask``, ``p_bid``  of shape
        (N+1,); quotes at the terminal step are NaN.
    """
    if strategy not in _STRATEGY_FN:
        raise ValueError(f"Unknown strategy '{strategy}'. Choose from {list(_STRATEGY_FN)}")
    if mode not in ("equation", "table"):
        raise ValueError(f"Unknown mode '{mode}'. Choose 'equation' or 'table'.")

    np.random.seed(seed)

    N = int(params.T / params.dt)   # number of time steps (200)
    M = params.M
    dt = params.dt
    sigma = params.sigma
    T = params.T
    A = params.A
    k = params.k

    quote_fn = _STRATEGY_FN[strategy]

    # ------------------------------------------------------------------ #
    # Pre-draw all random variables in one block for reproducibility.
    # epsilon: mid-price innovations in {-1, +1}.
    # uniform_a / uniform_b: used to determine ask / bid fills.
    # ------------------------------------------------------------------ #
    epsilon = np.random.choice([-1.0, 1.0], size=(N, M))
    uniform_a = np.random.uniform(size=(N, M))
    uniform_b = np.random.uniform(size=(N, M))

    # Initialise state vectors (float for arithmetic correctness).
    S = np.full(M, float(params.s0))
    q = np.full(M, float(params.q0))
    x = np.full(M, float(params.x0))

    # ------------------------------------------------------------------ #
    # Representative-path (index 0) storage                              #
    # ------------------------------------------------------------------ #
    t_grid = np.linspace(0.0, T, N + 1)   # shape (N+1,)
    path = {
        "t":     t_grid,
        "S":     np.empty(N + 1),
        "q":     np.empty(N + 1),
        "x":     np.empty(N + 1),
        "r":     np.empty(N + 1),
        "p_ask": np.full(N + 1, np.nan),
        "p_bid": np.full(N + 1, np.nan),
    }
    # Record initial state.
    path["S"][0] = S[0]
    path["q"][0] = q[0]
    path["x"][0] = x[0]
    path["r"][0] = S[0] - q[0] * gamma * sigma**2 * T

    prob_warned = False   # emit the warning at most once per call

    # ------------------------------------------------------------------ #
    # Main simulation loop                                               #
    # ------------------------------------------------------------------ #
    sqrt_dt = np.sqrt(dt)

    for n in range(N):
        t_n = t_grid[n]

        # --- Compute quotes for all M paths simultaneously ---------------
        p_ask, p_bid, delta_a, delta_b = quote_fn(
            S, q, t_n, gamma, sigma, T, k, mode
        )

        # --- Fill intensities and probabilities -------------------------
        lambda_a = A * np.exp(-k * delta_a)
        lambda_b = A * np.exp(-k * delta_b)
        prob_a = lambda_a * dt
        prob_b = lambda_b * dt

        if not prob_warned and (np.any(prob_a > 0.2) or np.any(prob_b > 0.2)):
            warnings.warn(
                f"[simulate_paths] Fill probability exceeds 0.2 at step {n} "
                f"(gamma={gamma}, strategy={strategy}, mode={mode}). "
                f"max(p_a)={prob_a.max():.4f}, max(p_b)={prob_b.max():.4f}.",
                RuntimeWarning,
                stacklevel=2,
            )
            prob_warned = True

        # --- Record representative-path quotes (step n) -----------------
        path["p_ask"][n] = p_ask[0]
        path["p_bid"][n] = p_bid[0]

        # --- Bernoulli fills (vectorised comparison) --------------------
        fill_a = uniform_a[n] < prob_a
        fill_b = uniform_b[n] < prob_b

        # --- Update cash and inventory ----------------------------------
        x[fill_a] += p_ask[fill_a]
        q[fill_a] -= 1.0

        x[fill_b] -= p_bid[fill_b]
        q[fill_b] += 1.0

        # --- Evolve mid-price: dS = sigma * dW ≈ sigma*sqrt(dt)*epsilon -
        S += epsilon[n] * sigma * sqrt_dt

        # --- Record representative-path state after updates (step n+1) --
        path["S"][n + 1] = S[0]
        path["q"][n + 1] = q[0]
        path["x"][n + 1] = x[0]
        # Indifference price at the *new* time point t_{n+1}
        tau_next = T - t_grid[n + 1]
        path["r"][n + 1] = S[0] - q[0] * gamma * sigma**2 * tau_next

    # ------------------------------------------------------------------ #
    # Terminal PnL: cash + mark-to-market inventory                      #
    # ------------------------------------------------------------------ #
    pi_T = x + q * S

    return {
        "pi_T": pi_T,
        "q_T": q,
        "path": path,
    }
