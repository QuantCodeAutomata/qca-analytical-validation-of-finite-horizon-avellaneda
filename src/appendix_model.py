"""
GBM mean-variance appendix model for the Avellaneda-Stoikov (2008) paper.

This module implements the ``exp_4`` variant that replaces the arithmetic
Brownian motion / CARA framework of the main paper with:

  * Geometric Brownian motion (zero-drift martingale):  dS = sigma*S*dW
  * Mean-variance objective:  E[W_T] - (gamma/2)*Var[W_T]

Under GBM the terminal wealth is W_T = x + q*S_T where
    E[S_T | S_t=s] = s
    Var[S_T | S_t=s] = s^2 * (exp(sigma^2*(T-t)) - 1)

Notation note
-------------
The value function here is *positive-signed* (unlike the CARA case which is
always negative), because the mean-variance objective is unbounded above.
Paper sign conventions for the appendix reservation prices may differ from the
body of the paper by sign flips in the inventory adjustment term; the formulas
below follow the derivation from first principles via indifference equalities.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# GBM moments
# ---------------------------------------------------------------------------

def gbm_moments(
    s: float,
    sigma: float,
    t: float,
    T: float,
) -> tuple[float, float]:
    """Return the mean and variance of S_T under zero-drift GBM.

    The stock price follows  dS = sigma * S * dW  (no drift), so S_T is a
    martingale: E[S_T | S_t = s] = s.  The variance follows from the
    log-normal second moment:

        E[S_T^2] = s^2 * exp(sigma^2 * (T-t))
        Var[S_T] = E[S_T^2] - (E[S_T])^2 = s^2 * (exp(sigma^2*(T-t)) - 1)

    Parameters
    ----------
    s : float
        Current stock price S_t = s.
    sigma : float
        GBM volatility coefficient.
    t : float
        Current time.
    T : float
        Terminal horizon.

    Returns
    -------
    tuple[float, float]
        (mean, variance) of S_T conditioned on S_t = s.
    """
    tau: float = T - t
    mean: float = s
    variance: float = s**2 * (np.exp(sigma**2 * tau) - 1.0)
    return mean, variance


# ---------------------------------------------------------------------------
# Value function
# ---------------------------------------------------------------------------

def appendix_value(
    x: float,
    s: float,
    q: float,
    t: float,
    gamma: float,
    sigma: float,
    T: float,
) -> float:
    """Return the mean-variance value function V(x, s, q, t).

    The market maker maximises the mean-variance objective for terminal wealth
    W_T = x + q * S_T:

        V = E[x + q*S_T] - (gamma/2) * Var[q*S_T]
          = x + q*s - (gamma/2) * q^2 * s^2 * (exp(sigma^2*(T-t)) - 1)

    Sign convention note
    --------------------
    Unlike the CARA value function (always negative), V can take any real
    value.  For large positive inventory q and long remaining time, the
    variance penalty dominates and V decreases.  The paper's appendix
    derivation uses the same mean-variance form; any sign discrepancy in
    the published reservation-price expressions relative to the main body
    of the paper arises because the CARA and mean-variance frameworks
    produce structurally different indifference conditions.

    Parameters
    ----------
    x : float
        Cash position.
    s : float
        Current mid-price (GBM stock price at time t).
    q : float
        Inventory (signed share count).
    t : float
        Current time.
    gamma : float
        Risk-aversion coefficient (gamma > 0).
    sigma : float
        GBM volatility.
    T : float
        Terminal horizon.

    Returns
    -------
    float
        Mean-variance value V(x, s, q, t).
    """
    _, var_S = gbm_moments(s, sigma, t, T)
    return x + q * s - (gamma / 2.0) * q**2 * var_S


# ---------------------------------------------------------------------------
# Reservation prices
# ---------------------------------------------------------------------------

def appendix_reservation_ask(
    s: float,
    q: float,
    t: float,
    gamma: float,
    sigma: float,
    T: float,
) -> float:
    """Return the GBM mean-variance reservation ask price R^a.

    Derived from the indifference condition:
        V(x + R^a, s, q-1, t) = V(x, s, q, t)

    Solving gives:
        R^a = s + ((1 - 2*q) / 2) * gamma * s^2 * (exp(sigma^2*(T-t)) - 1)

    As t -> T the variance vanishes and R^a -> s (consistent with main model).

    Parameters
    ----------
    s : float
        Current mid-price.
    q : float
        Current inventory.
    t : float
        Current time.
    gamma : float
        Risk-aversion coefficient.
    sigma : float
        GBM volatility.
    T : float
        Terminal horizon.

    Returns
    -------
    float
        Reservation ask price R^a.
    """
    _, var_S = gbm_moments(s, sigma, t, T)
    return s + ((1.0 - 2.0 * q) / 2.0) * gamma * var_S


def appendix_reservation_bid(
    s: float,
    q: float,
    t: float,
    gamma: float,
    sigma: float,
    T: float,
) -> float:
    """Return the GBM mean-variance reservation bid price R^b.

    Derived from the indifference condition:
        V(x - R^b, s, q+1, t) = V(x, s, q, t)

    Solving gives:
        R^b = s + ((-1 - 2*q) / 2) * gamma * s^2 * (exp(sigma^2*(T-t)) - 1)

    As t -> T the variance vanishes and R^b -> s (consistent with main model).

    Parameters
    ----------
    s : float
        Current mid-price.
    q : float
        Current inventory.
    t : float
        Current time.
    gamma : float
        Risk-aversion coefficient.
    sigma : float
        GBM volatility.
    T : float
        Terminal horizon.

    Returns
    -------
    float
        Reservation bid price R^b.
    """
    _, var_S = gbm_moments(s, sigma, t, T)
    return s + ((-1.0 - 2.0 * q) / 2.0) * gamma * var_S


# ---------------------------------------------------------------------------
# Indifference verification
# ---------------------------------------------------------------------------

def verify_indifference_ask(
    x: float,
    s: float,
    q: float,
    t: float,
    gamma: float,
    sigma: float,
    T: float,
    tol: float = 1e-10,
) -> bool:
    """Check V(x + R^a, s, q-1, t) == V(x, s, q, t) to given tolerance.

    Parameters
    ----------
    x : float
        Cash position (arbitrary; cancels in the indifference condition).
    s : float
        Current mid-price.
    q : float
        Current inventory.
    t : float
        Current time.
    gamma : float
        Risk-aversion coefficient.
    sigma : float
        GBM volatility.
    T : float
        Terminal horizon.
    tol : float
        Absolute tolerance for the equality check.

    Returns
    -------
    bool
        True if the indifference condition holds within ``tol``.
    """
    R_a = appendix_reservation_ask(s, q, t, gamma, sigma, T)
    lhs = appendix_value(x + R_a, s, q - 1, t, gamma, sigma, T)
    rhs = appendix_value(x, s, q, t, gamma, sigma, T)
    return bool(abs(lhs - rhs) < tol)


def verify_indifference_bid(
    x: float,
    s: float,
    q: float,
    t: float,
    gamma: float,
    sigma: float,
    T: float,
    tol: float = 1e-10,
) -> bool:
    """Check V(x - R^b, s, q+1, t) == V(x, s, q, t) to given tolerance.

    Parameters
    ----------
    x : float
        Cash position (arbitrary; cancels in the indifference condition).
    s : float
        Current mid-price.
    q : float
        Current inventory.
    t : float
        Current time.
    gamma : float
        Risk-aversion coefficient.
    sigma : float
        GBM volatility.
    T : float
        Terminal horizon.
    tol : float
        Absolute tolerance for the equality check.

    Returns
    -------
    bool
        True if the indifference condition holds within ``tol``.
    """
    R_b = appendix_reservation_bid(s, q, t, gamma, sigma, T)
    lhs = appendix_value(x - R_b, s, q + 1, t, gamma, sigma, T)
    rhs = appendix_value(x, s, q, t, gamma, sigma, T)
    return bool(abs(lhs - rhs) < tol)
