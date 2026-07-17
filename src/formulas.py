"""
Closed-form formulas for the finite-horizon Avellaneda-Stoikov (2008)
market-making model under arithmetic Brownian motion with CARA utility.

Default parameters
------------------
s     = 100   (mid-price)
T     = 1     (horizon)
sigma = 2     (volatility)
A     = 140   (Poisson intensity baseline)
k     = 1.5   (order-book depth parameter)
"""

import numpy as np

# ---------------------------------------------------------------------------
# Default model parameters
# ---------------------------------------------------------------------------
DEFAULT_S: float = 100.0
DEFAULT_T: float = 1.0
DEFAULT_SIGMA: float = 2.0
DEFAULT_A: float = 140.0
DEFAULT_K: float = 1.5


# ---------------------------------------------------------------------------
# Value function (inactive / continuation value)
# ---------------------------------------------------------------------------

def inactive_value(
    x: float,
    s: float,
    q: float,
    t: float,
    gamma: float,
    sigma: float,
    T: float,
) -> float:
    """Return the CARA continuation value v(x, s, q, t).

    This is the expected CARA utility when the market maker holds q shares and
    cash x, the mid-price is s at time t, and no further trades occur before T.
    Under arithmetic Brownian motion S_T ~ N(s, sigma^2*(T-t)), the value is:

        v = E[-exp(-gamma*(x + q*S_T))]
          = -exp(-gamma*x) * exp(-gamma*q*s) * exp(0.5*gamma^2*q^2*sigma^2*(T-t))

    Parameters
    ----------
    x : float
        Cash position.
    s : float
        Current mid-price.
    q : float
        Inventory (signed share count, positive = long).
    t : float
        Current time.
    gamma : float
        Absolute risk-aversion coefficient (gamma > 0).
    sigma : float
        Price-diffusion volatility.
    T : float
        Terminal horizon.

    Returns
    -------
    float
        Continuation value v(x, s, q, t) < 0.
    """
    tau: float = T - t
    return (
        -np.exp(-gamma * x)
        * np.exp(-gamma * q * s)
        * np.exp(0.5 * gamma**2 * q**2 * sigma**2 * tau)
    )


# ---------------------------------------------------------------------------
# Reservation prices
# ---------------------------------------------------------------------------

def reservation_ask(
    s: float,
    q: float,
    t: float,
    gamma: float,
    sigma: float,
    T: float,
) -> float:
    """Return the reservation ask price r^a(s, q, t).

    Derived from the utility-indifference condition:
        v(x + r^a, s, q-1, t) = v(x, s, q, t)

    Result:
        r^a = s + ((1 - 2*q) * gamma * sigma^2 * (T-t)) / 2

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
        Price-diffusion volatility.
    T : float
        Terminal horizon.

    Returns
    -------
    float
        Reservation ask price.
    """
    tau: float = T - t
    return s + ((1.0 - 2.0 * q) * gamma * sigma**2 * tau) / 2.0


def reservation_bid(
    s: float,
    q: float,
    t: float,
    gamma: float,
    sigma: float,
    T: float,
) -> float:
    """Return the reservation bid price r^b(s, q, t).

    Derived from the utility-indifference condition:
        v(x - r^b, s, q+1, t) = v(x, s, q, t)

    Result:
        r^b = s + ((-1 - 2*q) * gamma * sigma^2 * (T-t)) / 2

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
        Price-diffusion volatility.
    T : float
        Terminal horizon.

    Returns
    -------
    float
        Reservation bid price.
    """
    tau: float = T - t
    return s + ((-1.0 - 2.0 * q) * gamma * sigma**2 * tau) / 2.0


def reservation_mid(
    s: float,
    q: float,
    t: float,
    gamma: float,
    sigma: float,
    T: float,
) -> float:
    """Return the reservation mid-price r(s, q, t) = (r^a + r^b) / 2.

    This is the certainty-equivalent mid-price accounting for inventory risk:
        r = s - q * gamma * sigma^2 * (T-t)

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
        Price-diffusion volatility.
    T : float
        Terminal horizon.

    Returns
    -------
    float
        Reservation mid-price.
    """
    tau: float = T - t
    return s - q * gamma * sigma**2 * tau


# ---------------------------------------------------------------------------
# Spread constant and optimal deltas
# ---------------------------------------------------------------------------

def c_gamma(gamma: float, k: float) -> float:
    """Return the risk-adjusted spread constant c(gamma, k).

    This term arises from optimising the posting intensity under exponential
    order-arrival rates lambda(delta) = A * exp(-k * delta).  It is the
    component of the optimal half-spread that is invariant to inventory:

        c(gamma, k) = (1/gamma) * ln(1 + gamma/k)

    Parameters
    ----------
    gamma : float
        Risk-aversion coefficient (gamma > 0).
    k : float
        Order-book depth parameter (k > 0).

    Returns
    -------
    float
        Spread constant.
    """
    return np.log(1.0 + gamma / k) / gamma


def delta_inventory_ask(
    q: float,
    t: float,
    gamma: float,
    sigma: float,
    T: float,
    k: float,
) -> float:
    """Return the optimal ask half-spread delta^a(q, t).

    Combines the inventory-adjustment component and the spread constant:
        delta^a = ((1 - 2*q) * gamma * sigma^2 * (T-t)) / 2 + c(gamma, k)

    The posted ask quote is: quote_ask = s + delta^a.

    Parameters
    ----------
    q : float
        Current inventory.
    t : float
        Current time.
    gamma : float
        Risk-aversion coefficient.
    sigma : float
        Price-diffusion volatility.
    T : float
        Terminal horizon.
    k : float
        Order-book depth parameter.

    Returns
    -------
    float
        Optimal ask half-spread.
    """
    tau: float = T - t
    return ((1.0 - 2.0 * q) * gamma * sigma**2 * tau) / 2.0 + c_gamma(gamma, k)


def delta_inventory_bid(
    q: float,
    t: float,
    gamma: float,
    sigma: float,
    T: float,
    k: float,
) -> float:
    """Return the optimal bid half-spread delta^b(q, t).

    Combines the inventory-adjustment component and the spread constant:
        delta^b = ((1 + 2*q) * gamma * sigma^2 * (T-t)) / 2 + c(gamma, k)

    The posted bid quote is: quote_bid = s - delta^b.

    Parameters
    ----------
    q : float
        Current inventory.
    t : float
        Current time.
    gamma : float
        Risk-aversion coefficient.
    sigma : float
        Price-diffusion volatility.
    T : float
        Terminal horizon.
    k : float
        Order-book depth parameter.

    Returns
    -------
    float
        Optimal bid half-spread.
    """
    tau: float = T - t
    return ((1.0 + 2.0 * q) * gamma * sigma**2 * tau) / 2.0 + c_gamma(gamma, k)


# ---------------------------------------------------------------------------
# Optimal quote prices
# ---------------------------------------------------------------------------

def quote_ask(
    s: float,
    q: float,
    t: float,
    gamma: float,
    sigma: float,
    T: float,
    k: float,
) -> float:
    """Return the optimal ask quote price.

        quote_ask = s + delta^a(q, t)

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
        Price-diffusion volatility.
    T : float
        Terminal horizon.
    k : float
        Order-book depth parameter.

    Returns
    -------
    float
        Optimal ask quote.
    """
    return s + delta_inventory_ask(q, t, gamma, sigma, T, k)


def quote_bid(
    s: float,
    q: float,
    t: float,
    gamma: float,
    sigma: float,
    T: float,
    k: float,
) -> float:
    """Return the optimal bid quote price.

        quote_bid = s - delta^b(q, t)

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
        Price-diffusion volatility.
    T : float
        Terminal horizon.
    k : float
        Order-book depth parameter.

    Returns
    -------
    float
        Optimal bid quote.
    """
    return s - delta_inventory_bid(q, t, gamma, sigma, T, k)


# ---------------------------------------------------------------------------
# Spreads
# ---------------------------------------------------------------------------

def spread_full(
    t: float,
    gamma: float,
    sigma: float,
    T: float,
    k: float,
) -> float:
    """Return the full time-dependent optimal quoted spread.

    This is the spread between the optimal ask and bid quotes:
        spread = quote_ask - quote_bid
               = delta^a + delta^b
               = gamma * sigma^2 * (T-t) + (2/gamma) * ln(1 + gamma/k)

    Note: The first term vanishes at t = T; at t = 0 the spread is maximised.

    Parameters
    ----------
    t : float
        Current time.
    gamma : float
        Risk-aversion coefficient.
    sigma : float
        Price-diffusion volatility.
    T : float
        Terminal horizon.
    k : float
        Order-book depth parameter.

    Returns
    -------
    float
        Optimal bid-ask spread.
    """
    tau: float = T - t
    return gamma * sigma**2 * tau + (2.0 / gamma) * np.log(1.0 + gamma / k)


def spread_table(gamma: float, k: float) -> float:
    """Return the constant (inventory-independent) component of the spread.

    This is the asymptotic spread as t -> T, and also the value quoted in the
    paper's illustrative table (it omits the time-dependent risk term):
        spread_table = (2/gamma) * ln(1 + gamma/k)

    Parameters
    ----------
    gamma : float
        Risk-aversion coefficient.
    k : float
        Order-book depth parameter.

    Returns
    -------
    float
        Constant spread component.
    """
    return (2.0 / gamma) * np.log(1.0 + gamma / k)


# ---------------------------------------------------------------------------
# Asymptotic expansion terms
# ---------------------------------------------------------------------------

def theta_1(s: float, t: float) -> float:  # noqa: ARG001
    """Return the zeroth-order asymptotic expansion term.

    In the asymptotic limit the leading term of the reservation mid-price
    recovers the current stock price:
        theta_1 = s

    Parameters
    ----------
    s : float
        Current mid-price.
    t : float
        Current time (unused; retained for interface uniformity).

    Returns
    -------
    float
        The stock price s.
    """
    return s


def theta_2(
    s: float,  # noqa: ARG001
    t: float,  # noqa: ARG001
    gamma: float,
    sigma: float,
    T: float,
) -> float:
    """Return the first-order asymptotic correction term.

    This captures the half-spread risk adjustment in the asymptotic expansion:
        theta_2 = 0.5 * sigma^2 * gamma * (T-t)

    Parameters
    ----------
    s : float
        Current mid-price (unused; retained for interface uniformity).
    t : float
        Current time (unused; retained for interface uniformity).
    gamma : float
        Risk-aversion coefficient.
    sigma : float
        Price-diffusion volatility.
    T : float
        Terminal horizon.

    Returns
    -------
    float
        First-order correction term.
    """
    return 0.5 * sigma**2 * gamma * (T - t)
