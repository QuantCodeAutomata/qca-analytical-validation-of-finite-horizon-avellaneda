import pytest
import numpy as np
import sys
sys.path.insert(0, '/workspace/project')

from src.appendix_model import (
    gbm_moments, appendix_value, appendix_reservation_ask,
    appendix_reservation_bid, verify_indifference_ask, verify_indifference_bid
)

S0 = 100.0
T = 1.0
SIGMA = 0.2
GAMMA = 0.1
X0 = 0.0
T_NOW = 0.5


class TestGBMMoments:
    def test_mean_is_s(self):
        mean, var = gbm_moments(S0, SIGMA, T_NOW, T)
        assert abs(mean - S0) < 1e-10

    def test_variance_positive(self):
        mean, var = gbm_moments(S0, SIGMA, T_NOW, T)
        assert var > 0

    def test_variance_at_maturity(self):
        mean, var = gbm_moments(S0, SIGMA, T, T)
        assert abs(var) < 1e-10

    def test_variance_formula(self):
        mean, var = gbm_moments(S0, SIGMA, T_NOW, T)
        expected_var = S0**2 * (np.exp(SIGMA**2 * (T - T_NOW)) - 1)
        assert abs(var - expected_var) < 1e-6


class TestAppendixValue:
    def test_at_maturity_q_zero(self):
        v = appendix_value(X0, S0, 0, T, GAMMA, SIGMA, T)
        assert abs(v - X0) < 1e-10

    def test_at_maturity_with_inventory(self):
        q = 2
        v = appendix_value(X0, S0, q, T, GAMMA, SIGMA, T)
        assert abs(v - (X0 + q * S0)) < 1e-10


class TestAppendixReservationPrices:
    def test_ask_greater_bid(self):
        q = 2
        ra = appendix_reservation_ask(S0, q, T_NOW, GAMMA, SIGMA, T)
        rb = appendix_reservation_bid(S0, q, T_NOW, GAMMA, SIGMA, T)
        assert ra > rb

    def test_convergence_at_maturity(self):
        for q in range(-3, 4):
            ra = appendix_reservation_ask(S0, q, T, GAMMA, SIGMA, T)
            rb = appendix_reservation_bid(S0, q, T, GAMMA, SIGMA, T)
            assert abs(ra - S0) < 1e-8
            assert abs(rb - S0) < 1e-8

    def test_indifference_ask(self):
        q = 2
        assert verify_indifference_ask(X0, S0, q, T_NOW, GAMMA, SIGMA, T)

    def test_indifference_bid(self):
        q = 2
        assert verify_indifference_bid(X0, S0, q, T_NOW, GAMMA, SIGMA, T)

    def test_inventory_skew_direction(self):
        ra_pos = appendix_reservation_ask(S0, 3, T_NOW, GAMMA, SIGMA, T)
        ra_neg = appendix_reservation_ask(S0, -3, T_NOW, GAMMA, SIGMA, T)
        assert ra_pos < ra_neg
