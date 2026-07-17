"""Model constants for the Avellaneda-Stoikov market-making simulation (exp_2)."""

from dataclasses import dataclass, field
import numpy as np


@dataclass
class ModelParams:
    """All parameters governing the Avellaneda-Stoikov Monte Carlo simulation.

    Attributes
    ----------
    s0 : float
        Initial mid-price.
    T : float
        Trading horizon (in years or normalised time units).
    sigma : float
        Volatility of the mid-price process.
    dt : float
        Simulation time step.  N = T/dt = 200 steps.
    q0 : int
        Initial inventory level.
    x0 : float
        Initial cash balance.
    A : float
        Baseline arrival intensity of market orders.
    k : float
        Sensitivity of arrival intensity to quoted distance.
    M : int
        Number of Monte Carlo paths.
    gamma_values : tuple[float, ...]
        Risk-aversion coefficients to sweep over.
    seed_base : int
        Base random seed (each run offsets from this value).
    """

    s0: float = 100.0
    T: float = 1.0
    sigma: float = 2.0
    dt: float = 0.005
    q0: int = 0
    x0: float = 0.0
    A: float = 140.0
    k: float = 1.5
    M: int = 1000
    gamma_values: tuple = (0.1, 0.01, 0.5)
    seed_base: int = 42
