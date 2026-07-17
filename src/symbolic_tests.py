"""
Symbolic verification of the Avellaneda-Stoikov closed-form formulas using SymPy.

Each public verification function returns a 3-tuple:
    (residual_expression, simplified_residual, is_zero_residual: bool)

A zero residual confirms that the analytic formula is consistent with the
stated derivation.  ``run_all_symbolic_tests()`` executes every check and
prints a pass/fail summary.
"""

from __future__ import annotations

from typing import Tuple

import sympy as sp

# ---------------------------------------------------------------------------
# Shared symbolic variables (module-level, reused by all tests)
# ---------------------------------------------------------------------------
x = sp.Symbol("x", real=True)
s = sp.Symbol("s", positive=True)
q = sp.Symbol("q", real=True)
t = sp.Symbol("t", nonnegative=True)
T = sp.Symbol("T", positive=True)
gamma = sp.Symbol("gamma", positive=True)
sigma = sp.Symbol("sigma", positive=True)
k = sp.Symbol("k", positive=True)
A = sp.Symbol("A", positive=True)

# Convenient alias for the remaining time (avoids repeated T - t)
_tau = T - t  # symbolic; no positivity assumption needed for algebra


# ---------------------------------------------------------------------------
# Symbolic helper: log of the negated inactive value
#
#   log(-v(x, s, q, t)) = -gamma*x - gamma*q*s + (1/2)*gamma^2*q^2*sigma^2*tau
#
# Working in log-space makes the indifference equations linear in the unknown
# price and avoids issues with cancelling exponentials in SymPy's simplifier.
# ---------------------------------------------------------------------------

def _log_neg_inactive(
    x_v: sp.Expr,
    s_v: sp.Expr,
    q_v: sp.Expr,
    tau_v: sp.Expr,
) -> sp.Expr:
    """Return log(-v(x_v, s_v, q_v, t)) in symbolic form."""
    return (
        -gamma * x_v
        - gamma * q_v * s_v
        + sp.Rational(1, 2) * gamma**2 * q_v**2 * sigma**2 * tau_v
    )


# ---------------------------------------------------------------------------
# 1. Verify inactive_value formula via MGF of Gaussian
# ---------------------------------------------------------------------------

def verify_inactive_value() -> Tuple[sp.Expr, sp.Expr, bool]:
    """Verify v(x,s,q,t) by computing E[-exp(-gamma*(x + q*S_T))].

    Under S_T ~ N(s, sigma^2*(T-t)), the moment generating function gives:
        E[exp(a * S_T)] = exp(a * s + (1/2) * a^2 * sigma^2 * (T-t))

    With a = -gamma*q:
        E[-exp(-gamma*(x + q*S_T))]
        = -exp(-gamma*x) * exp(-gamma*q*s + (1/2)*gamma^2*q^2*sigma^2*(T-t))

    We check that this MGF-derived form equals the closed-form formula.

    Returns
    -------
    tuple
        (residual_expression, simplified_residual, is_zero_residual)
    """
    tau = _tau

    # Closed-form formula
    v_formula = (
        -sp.exp(-gamma * x)
        * sp.exp(-gamma * q * s)
        * sp.exp(sp.Rational(1, 2) * gamma**2 * q**2 * sigma**2 * tau)
    )

    # MGF derivation: E[exp(a*S_T)] with a = -gamma*q
    a = -gamma * q
    mgf = sp.exp(a * s + sp.Rational(1, 2) * a**2 * sigma**2 * tau)
    v_mgf = -sp.exp(-gamma * x) * mgf

    residual = sp.expand(v_formula - v_mgf)
    simplified = sp.simplify(residual)
    return residual, simplified, simplified == sp.Integer(0)


# ---------------------------------------------------------------------------
# 2. Verify reservation_ask via utility-indifference equation
# ---------------------------------------------------------------------------

def verify_reservation_ask() -> Tuple[sp.Expr, sp.Expr, bool]:
    """Verify r^a by solving v(x + r^a, s, q-1, t) = v(x, s, q, t).

    Working in log-space the indifference condition becomes linear.  Solving
    yields r^a = s + ((1 - 2*q) * gamma * sigma^2 * (T-t)) / 2.

    Returns
    -------
    tuple
        (residual_expression, simplified_residual, is_zero_residual)
    """
    tau = _tau
    r_a = sp.Symbol("r_a", real=True)

    lhs_log = _log_neg_inactive(x + r_a, s, q - 1, tau)
    rhs_log = _log_neg_inactive(x, s, q, tau)

    eq = sp.expand(lhs_log - rhs_log)           # linear in r_a
    solution = sp.solve(eq, r_a)[0]

    r_a_formula = s + ((1 - 2 * q) * gamma * sigma**2 * tau) / 2
    residual = sp.expand(solution - r_a_formula)
    simplified = sp.simplify(residual)
    return residual, simplified, simplified == sp.Integer(0)


# ---------------------------------------------------------------------------
# 3. Verify reservation_bid via utility-indifference equation
# ---------------------------------------------------------------------------

def verify_reservation_bid() -> Tuple[sp.Expr, sp.Expr, bool]:
    """Verify r^b by solving v(x - r^b, s, q+1, t) = v(x, s, q, t).

    The log-space indifference condition gives:
        r^b = s + ((-1 - 2*q) * gamma * sigma^2 * (T-t)) / 2

    Returns
    -------
    tuple
        (residual_expression, simplified_residual, is_zero_residual)
    """
    tau = _tau
    r_b = sp.Symbol("r_b", real=True)

    lhs_log = _log_neg_inactive(x - r_b, s, q + 1, tau)
    rhs_log = _log_neg_inactive(x, s, q, tau)

    eq = sp.expand(lhs_log - rhs_log)           # linear in r_b
    solution = sp.solve(eq, r_b)[0]

    r_b_formula = s + ((-1 - 2 * q) * gamma * sigma**2 * tau) / 2
    residual = sp.expand(solution - r_b_formula)
    simplified = sp.simplify(residual)
    return residual, simplified, simplified == sp.Integer(0)


# ---------------------------------------------------------------------------
# 4. Verify mid-price: (r^a + r^b) / 2 = s - q*gamma*sigma^2*(T-t)
# ---------------------------------------------------------------------------

def verify_mid_price() -> Tuple[sp.Expr, sp.Expr, bool]:
    """Verify that the arithmetic mean of r^a and r^b equals the reservation mid.

    Expected result:
        (r^a + r^b) / 2 = s - q * gamma * sigma^2 * (T-t)

    Returns
    -------
    tuple
        (residual_expression, simplified_residual, is_zero_residual)
    """
    tau = _tau

    r_a = s + ((1 - 2 * q) * gamma * sigma**2 * tau) / 2
    r_b = s + ((-1 - 2 * q) * gamma * sigma**2 * tau) / 2
    mid_derived = sp.Rational(1, 2) * (r_a + r_b)

    mid_formula = s - q * gamma * sigma**2 * tau
    residual = sp.expand(mid_derived - mid_formula)
    simplified = sp.simplify(residual)
    return residual, simplified, simplified == sp.Integer(0)


# ---------------------------------------------------------------------------
# 5. Verify c_gamma via first-order condition of the intensity objective
# ---------------------------------------------------------------------------

def verify_c_gamma() -> Tuple[sp.Expr, sp.Expr, bool]:
    """Verify c(gamma, k) = (1/gamma)*ln(1 + gamma/k) via the intensity FOC.

    Under exponential order-arrival rates lambda(delta) = A * exp(-k*delta),
    the market maker maximises:

        f(delta) = (A / gamma) * exp(-k*delta) * (1 - exp(-gamma*delta))

    The first-order condition f'(delta) = 0 simplifies to:
        (k + gamma) * exp(-gamma*delta) = k
    which yields delta* = (1/gamma) * ln(1 + gamma/k) = c(gamma, k).

    We verify by substituting c(gamma, k) into the FOC and showing it is zero.

    Returns
    -------
    tuple
        (foc_at_c_gamma_expression, simplified_foc, is_zero_residual)
    """
    delta = sp.Symbol("delta", positive=True)

    # Objective (A/gamma factor cancels in the FOC)
    obj = sp.exp(-k * delta) * (1 - sp.exp(-gamma * delta))
    foc = sp.diff(obj, delta)
    # foc = -k*exp(-k*delta)*(1-exp(-gamma*delta)) + gamma*exp(-(k+gamma)*delta)

    # Substitute c(gamma, k)
    c = sp.log(1 + gamma / k) / gamma
    foc_at_c = foc.subs(delta, c)

    simplified = sp.simplify(foc_at_c)
    return foc_at_c, simplified, simplified == sp.Integer(0)


# ---------------------------------------------------------------------------
# 6. Verify spread identity: delta^a + delta^b = spread_full
# ---------------------------------------------------------------------------

def verify_spread_identity() -> Tuple[sp.Expr, sp.Expr, bool]:
    """Verify that delta^a + delta^b equals the full quoted spread.

    From the optimal half-spreads:
        delta^a = ((1 - 2q)*gamma*sigma^2*(T-t)) / 2 + c(gamma,k)
        delta^b = ((1 + 2q)*gamma*sigma^2*(T-t)) / 2 + c(gamma,k)

    Their sum simplifies to:
        delta^a + delta^b = gamma*sigma^2*(T-t) + (2/gamma)*ln(1 + gamma/k)

    Returns
    -------
    tuple
        (residual_expression, simplified_residual, is_zero_residual)
    """
    tau = _tau
    c = sp.log(1 + gamma / k) / gamma

    delta_a = ((1 - 2 * q) * gamma * sigma**2 * tau) / 2 + c
    delta_b = ((1 + 2 * q) * gamma * sigma**2 * tau) / 2 + c

    spread_derived = sp.expand(delta_a + delta_b)
    spread_formula = gamma * sigma**2 * tau + (2 / gamma) * sp.log(1 + gamma / k)

    residual = sp.expand(spread_derived - spread_formula)
    simplified = sp.simplify(residual)
    return residual, simplified, simplified == sp.Integer(0)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_all_symbolic_tests() -> dict[str, bool]:
    """Run every symbolic verification and print a pass/fail summary.

    Returns
    -------
    dict
        Mapping from test name to pass/fail bool.
    """
    tests = {
        "inactive_value (MGF derivation)": verify_inactive_value,
        "reservation_ask (indifference)":   verify_reservation_ask,
        "reservation_bid (indifference)":   verify_reservation_bid,
        "mid_price ((r^a+r^b)/2)":          verify_mid_price,
        "c_gamma (intensity FOC)":           verify_c_gamma,
        "spread_identity (delta^a+delta^b)": verify_spread_identity,
    }

    results: dict[str, bool] = {}
    print("=" * 60)
    print("Avellaneda-Stoikov: Symbolic Verification Results")
    print("=" * 60)
    for name, fn in tests.items():
        expr, simplified, passed = fn()
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}]  {name}")
        if not passed:
            print(f"         simplified residual = {simplified}")
        results[name] = passed
    print("=" * 60)
    total = len(results)
    n_pass = sum(results.values())
    print(f"  {n_pass}/{total} tests passed")
    print("=" * 60)
    return results


if __name__ == "__main__":
    run_all_symbolic_tests()
