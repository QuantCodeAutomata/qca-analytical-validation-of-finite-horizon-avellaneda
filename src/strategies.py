"""Quoting strategies for the Avellaneda-Stoikov market-making model.

All functions accept and return numpy arrays so they can be called
element-wise over the full vectorised path ensemble.

Two strategies:
  inventory  -- asymmetric quotes centred on the reservation price.
  symmetric  -- symmetric quotes around the current mid-price.

Two modes:
  equation   -- full closed-form formula (time-dependent spread).
  table      -- simplified formula that matches the paper's numerical tables
                (constant c_gamma spread only; time-dependent term omitted
                from the half-spread, kept only in the reservation price).
"""

import numpy as np


def c_gamma_val(gamma: float, k: float) -> float:
    """Return the constant part of the optimal half-spread.

    c_gamma = (1/gamma) * ln(1 + gamma/k)

    Parameters
    ----------
    gamma : float
        Risk-aversion coefficient.
    k : float
        Intensity decay parameter.
    """
    return (1.0 / gamma) * np.log1p(gamma / k)


def inventory_quotes_eq(
    s: np.ndarray,
    q: np.ndarray,
    t: float,
    gamma: float,
    sigma: float,
    T: float,
    k: float,
    mode: str = "equation",
) -> tuple:
    """Compute inventory-adjusted bid/ask quotes for all paths simultaneously.

    Parameters
    ----------
    s : array_like
        Current mid-prices, shape (M,).
    q : array_like
        Current inventories, shape (M,).
    t : float
        Current time.
    gamma, sigma, T, k : float
        Model parameters.
    mode : {'equation', 'table'}
        'equation' uses the full closed-form asymmetric-spread formula.
        'table'    derives quotes from the reservation price with a fixed
                   half-spread of c_gamma (reproduces the paper's tables).

    Returns
    -------
    p_ask, p_bid, delta_ask, delta_bid : ndarrays of shape (M,)
    """
    c_gamma = c_gamma_val(gamma, k)
    tau = T - t  # time remaining

    if mode == "equation":
        delta_ask = ((1 - 2 * q) * gamma * sigma**2 * tau) / 2.0 + c_gamma
        delta_bid = ((1 + 2 * q) * gamma * sigma**2 * tau) / 2.0 + c_gamma
        p_ask = s + delta_ask
        p_bid = s - delta_bid
    else:  # 'table'
        r = s - q * gamma * sigma**2 * tau       # reservation (indifference) price
        p_ask = r + c_gamma
        p_bid = r - c_gamma
        delta_ask = p_ask - s                    # = c_gamma - q*gamma*sigma^2*tau
        delta_bid = s - p_bid                    # = c_gamma + q*gamma*sigma^2*tau

    return p_ask, p_bid, delta_ask, delta_bid


def symmetric_quotes(
    s: np.ndarray,
    q: np.ndarray,
    t: float,
    gamma: float,
    sigma: float,
    T: float,
    k: float,
    mode: str = "equation",
) -> tuple:
    """Compute symmetric bid/ask quotes for all paths simultaneously.

    The symmetric strategy ignores the current inventory when computing the
    spread centre (always quotes around the mid-price).

    Parameters
    ----------
    s : array_like
        Current mid-prices, shape (M,).
    q : array_like
        Current inventories (unused for quote placement, kept for API parity).
    t : float
        Current time.
    gamma, sigma, T, k : float
        Model parameters.
    mode : {'equation', 'table'}
        'equation' uses the full optimal spread (time-varying component).
        'table'    uses only the constant c_gamma half-spread.

    Returns
    -------
    p_ask, p_bid, delta_ask, delta_bid : ndarrays of shape (M,)
    """
    c_gamma = c_gamma_val(gamma, k)
    tau = T - t

    if mode == "equation":
        spread = gamma * sigma**2 * tau + 2.0 * c_gamma
        p_ask = s + spread / 2.0
        p_bid = s - spread / 2.0
    else:  # 'table'
        p_ask = s + c_gamma
        p_bid = s - c_gamma

    delta_ask = p_ask - s
    delta_bid = s - p_bid

    return p_ask, p_bid, delta_ask, delta_bid
