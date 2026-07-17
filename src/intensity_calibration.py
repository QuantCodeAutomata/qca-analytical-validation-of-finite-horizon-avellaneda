import numpy as np
import pandas as pd
from scipy import stats, optimize
from scipy.optimize import curve_fit
import warnings


def pareto_mle(sizes: np.ndarray, x_min: float) -> tuple[float, float]:
    """MLE for Pareto tail exponent alpha.

    Fits the Pareto survival function P(Q > q) = (x_min / q)^alpha to the
    tail of the order-size distribution using maximum likelihood estimation.
    Only observations strictly greater than x_min are used.

    Args:
        sizes: array of order sizes > x_min
        x_min: minimum threshold for tail fit

    Returns:
        (alpha_hat, alpha_se) where alpha_hat is the MLE estimate and
        alpha_se is the standard error derived from the Fisher information
        I(alpha) = n / alpha^2, giving SE = alpha_hat / sqrt(n).
    """
    x = sizes[sizes > x_min]
    n = len(x)
    if n < 1:
        raise ValueError(f"No observations above x_min={x_min}.")
    alpha_hat = n / np.sum(np.log(x / x_min))
    alpha_se = alpha_hat / np.sqrt(n)
    return float(alpha_hat), float(alpha_se)


def fit_log_impact(log_sizes: np.ndarray, impacts: np.ndarray) -> tuple[float, float, float]:
    """OLS regression: impact = a + b*ln(Q) + error.

    Fits a linear model where market impact is regressed on the log of order
    size. The slope b (denoted K in the A-S calibration) characterises how
    sensitively the mid-price moves per unit of log-volume.

    Args:
        log_sizes: 1-D array of log(order size), i.e. ln(Q).
        impacts:   1-D array of observed market impacts corresponding to each
                   order.

    Returns:
        (intercept, slope_K, r_squared) — the OLS intercept a, the slope K,
        and the coefficient of determination R².
    """
    slope, intercept, r_value, _p, _se = stats.linregress(log_sizes, impacts)
    return float(intercept), float(slope), float(r_value ** 2)


def calibrate_exponential_intensity(
    alpha: float, K: float, Lambda: float
) -> tuple[float, float]:
    """Map (alpha, K, Lambda) to exponential intensity parameters (A, k).

    Derivation:
        Log-impact model:  delta = K * ln(Q)  =>  Q_fill(delta) = exp(delta / K).
        Pareto tail:       P(Q > q) ~ (x_min / q)^alpha.
        Fill probability:  P(Q > exp(K*delta)) ~ exp(-alpha * K * delta).
        Arrival intensity: lambda(delta) = Lambda * P(fill) = Lambda * exp(-alpha*K*delta).

    Per the Avellaneda-Stoikov paper normalisation A = Lambda / alpha so that
    the depth-zero limit is well-defined, yielding:
        k = alpha * K
        A = Lambda / alpha

    Args:
        alpha:  Pareto tail exponent from order-size distribution.
        K:      Log-impact slope from OLS regression.
        Lambda: Total (unconditional) market-order arrival rate.

    Returns:
        (A, k) — the scale and decay parameters of lambda(delta) = A*exp(-k*delta).
    """
    k = alpha * K
    A = Lambda / alpha
    return float(A), float(k)


def derive_power_law_intensity(
    alpha: float, beta: float
) -> str:
    """Show that power impact implies power-law intensity.

    Under a power-law impact model  delta = C * Q^beta  (instead of log-impact),
    the fill condition at quote depth delta is Q > (delta/C)^(1/beta).
    With a Pareto tail P(Q > q) ~ q^(-alpha) this gives:

        P(fill | delta) = P(Q > (delta/C)^(1/beta))
                        ~ ((delta/C)^(1/beta))^(-alpha)
                        = C^(alpha/beta) * delta^(-alpha/beta).

    Absorbing the constant into B:
        lambda(delta) = B * delta^(-alpha/beta)

    which is a power law in delta rather than an exponential.

    Args:
        alpha: Pareto tail exponent of the order-size distribution.
        beta:  Power-law exponent of the market-impact function.

    Returns:
        Descriptive string containing the formula and computed exponent.
    """
    exponent = alpha / beta
    return (
        f"lambda(delta) = B * delta^(-{exponent:.4f}), "
        f"where the exponent alpha/beta = {alpha} / {beta} = {exponent:.4f}. "
        f"This power-law intensity arises from combining a Pareto order-size "
        f"tail (exponent alpha={alpha}) with a power-law impact model "
        f"delta ~ Q^beta (beta={beta})."
    )


def synthetic_calibration_illustration(
    alpha_values: list[float],
    K_values: list[float],
    Lambda: float,
) -> pd.DataFrame:
    """Run synthetic calibration with literature alpha and K values.

    For each (alpha, K) pair, applies calibrate_exponential_intensity to
    produce the corresponding (A, k) parameters of lambda(delta)=A*exp(-k*delta).

    Args:
        alpha_values: List of Pareto tail exponents (e.g. from empirical studies).
        K_values:     List of log-impact slopes paired with alpha_values.
        Lambda:       Total market-order arrival rate (same for all rows).

    Returns:
        DataFrame with columns: alpha, K, Lambda, A, k.
    """
    rows = []
    for alpha, K in zip(alpha_values, K_values):
        A, k = calibrate_exponential_intensity(alpha, K, Lambda)
        rows.append({"alpha": alpha, "K": K, "Lambda": Lambda, "A": A, "k": k})
    return pd.DataFrame(rows)


def validate_calibrated_params(
    A: float, k: float, delta_range: np.ndarray
) -> pd.DataFrame:
    """Compute lambda(delta) = A*exp(-k*delta) over delta_range for validation.

    Args:
        A:           Scale parameter of the exponential intensity.
        k:           Decay parameter of the exponential intensity.
        delta_range: 1-D array of quote-depth (spread) values at which to
                     evaluate the intensity.

    Returns:
        DataFrame with columns: delta, lambda.
    """
    lam = A * np.exp(-k * delta_range)
    return pd.DataFrame({"delta": delta_range, "lambda": lam})


def bootstrap_intensity_params(
    sizes: np.ndarray,
    impacts: np.ndarray,
    x_min: float,
    n_boot: int = 200,
    seed: int = 42,
) -> dict:
    """Bootstrap uncertainty for A and k estimates.

    For each bootstrap replicate the function:
      1. Resamples (size, impact) pairs with replacement.
      2. Estimates alpha via Pareto MLE on the resampled tail (sizes > x_min).
      3. Estimates K via OLS log-impact regression on the resampled pairs.
      4. Derives A = Lambda / alpha and k = alpha * K, where Lambda is proxied
         by the total number of observations (a unit-time normalisation).

    Args:
        sizes:   1-D array of observed order sizes.
        impacts: 1-D array of observed market impacts (paired with sizes).
        x_min:   Pareto tail threshold; only sizes > x_min enter the MLE.
        n_boot:  Number of bootstrap replicates.
        seed:    Random seed for reproducibility.

    Returns:
        dict with keys:
            A_mean   — bootstrap mean of A,
            A_std    — bootstrap standard deviation of A,
            k_mean   — bootstrap mean of k,
            k_std    — bootstrap standard deviation of k,
            A_ci_95  — (lower, upper) 95 % percentile interval for A,
            k_ci_95  — (lower, upper) 95 % percentile interval for k.
    """
    rng = np.random.default_rng(seed)
    n = len(sizes)
    Lambda = float(n)  # proxy: one observation = one arrival in unit time

    A_boots: list[float] = []
    k_boots: list[float] = []

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        s_b = sizes[idx]
        i_b = impacts[idx]

        tail_mask = s_b > x_min
        if tail_mask.sum() < 2:
            continue

        alpha_b, _ = pareto_mle(s_b[tail_mask], x_min)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _intercept, K_b, _r2 = fit_log_impact(np.log(s_b), i_b)

        A_b = Lambda / alpha_b
        k_b = alpha_b * K_b
        A_boots.append(A_b)
        k_boots.append(k_b)

    A_arr = np.array(A_boots)
    k_arr = np.array(k_boots)

    return {
        "A_mean": float(np.mean(A_arr)),
        "A_std": float(np.std(A_arr)),
        "k_mean": float(np.mean(k_arr)),
        "k_std": float(np.std(k_arr)),
        "A_ci_95": (float(np.percentile(A_arr, 2.5)), float(np.percentile(A_arr, 97.5))),
        "k_ci_95": (float(np.percentile(k_arr, 2.5)), float(np.percentile(k_arr, 97.5))),
    }
