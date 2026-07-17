import pytest
import numpy as np
import sys
sys.path.insert(0, '/workspace/project')

from src.formulas import (
    inactive_value, reservation_ask, reservation_bid, reservation_mid,
    c_gamma, delta_inventory_ask, delta_inventory_bid,
    quote_ask, quote_bid, spread_full, spread_table, theta_1, theta_2
)

# Default test parameters
S0 = 100.0
T = 1.0
SIGMA = 2.0
GAMMA = 0.1
K = 1.5
A = 140.0
X0 = 0.0
Q = 2
T_NOW = 0.5


class TestInactiveValue:
    def test_negative(self):
        v = inactive_value(X0, S0, Q, T_NOW, GAMMA, SIGMA, T)
        assert v < 0  # always negative

    def test_log_linear_in_x(self):
        v1 = inactive_value(X0, S0, Q, T_NOW, GAMMA, SIGMA, T)
        v2 = inactive_value(X0 + 1, S0, Q, T_NOW, GAMMA, SIGMA, T)
        assert abs(np.log(-v1) - np.log(-v2) - GAMMA) < 1e-10

    def test_terminal_boundary(self):
        v_term = inactive_value(X0, S0, Q, T, GAMMA, SIGMA, T)
        expected = -np.exp(-GAMMA * (X0 + Q * S0))
        assert abs(v_term - expected) < 1e-10

    def test_zero_inventory_simplifies(self):
        v = inactive_value(X0, S0, 0, T_NOW, GAMMA, SIGMA, T)
        expected = -np.exp(-GAMMA * X0)
        assert abs(v - expected) < 1e-10


class TestReservationPrices:
    def test_ask_greater_than_bid(self):
        ra = reservation_ask(S0, Q, T_NOW, GAMMA, SIGMA, T)
        rb = reservation_bid(S0, Q, T_NOW, GAMMA, SIGMA, T)
        assert ra > rb

    def test_mid_equals_formula(self):
        ra = reservation_ask(S0, Q, T_NOW, GAMMA, SIGMA, T)
        rb = reservation_bid(S0, Q, T_NOW, GAMMA, SIGMA, T)
        r_mid = (ra + rb) / 2
        r_expected = reservation_mid(S0, Q, T_NOW, GAMMA, SIGMA, T)
        assert abs(r_mid - r_expected) < 1e-10

    def test_mid_formula(self):
        r = reservation_mid(S0, Q, T_NOW, GAMMA, SIGMA, T)
        expected = S0 - Q * GAMMA * SIGMA**2 * (T - T_NOW)
        assert abs(r - expected) < 1e-10

    def test_converge_to_s_at_maturity(self):
        ra = reservation_ask(S0, Q, T, GAMMA, SIGMA, T)
        rb = reservation_bid(S0, Q, T, GAMMA, SIGMA, T)
        assert abs(ra - S0) < 1e-10
        assert abs(rb - S0) < 1e-10

    def test_indifference_ask(self):
        ra = reservation_ask(S0, Q, T_NOW, GAMMA, SIGMA, T)
        v_after = inactive_value(X0 + ra, S0, Q - 1, T_NOW, GAMMA, SIGMA, T)
        v_before = inactive_value(X0, S0, Q, T_NOW, GAMMA, SIGMA, T)
        assert abs(v_after - v_before) < 1e-8

    def test_indifference_bid(self):
        rb = reservation_bid(S0, Q, T_NOW, GAMMA, SIGMA, T)
        v_after = inactive_value(X0 - rb, S0, Q + 1, T_NOW, GAMMA, SIGMA, T)
        v_before = inactive_value(X0, S0, Q, T_NOW, GAMMA, SIGMA, T)
        assert abs(v_after - v_before) < 1e-8

    def test_inventory_skew_direction(self):
        # Positive inventory -> lower ask (want to sell)
        ra_pos = reservation_ask(S0, 3, T_NOW, GAMMA, SIGMA, T)
        ra_neg = reservation_ask(S0, -3, T_NOW, GAMMA, SIGMA, T)
        assert ra_pos < ra_neg


class TestCGamma:
    def test_known_values(self):
        # gamma=0.1, k=1.5 -> (1/0.1)*ln(1+0.1/1.5) = 10*ln(1+1/15)
        expected_01 = (1 / 0.1) * np.log(1 + 0.1 / 1.5)
        assert abs(c_gamma(0.1, 1.5) - expected_01) < 1e-10

    def test_positive(self):
        assert c_gamma(0.1, 1.5) > 0
        assert c_gamma(0.01, 1.5) > 0
        assert c_gamma(0.5, 1.5) > 0

    def test_spread_table_values(self):
        # spread_table = 2*c_gamma
        # gamma=0.1 -> ~1.29, gamma=0.01 -> ~1.33, gamma=0.5 -> ~1.15
        assert abs(spread_table(0.1, 1.5) - 1.29) < 0.01
        assert abs(spread_table(0.01, 1.5) - 1.33) < 0.01
        assert abs(spread_table(0.5, 1.5) - 1.15) < 0.01


class TestSpread:
    def test_full_vs_table_at_maturity(self):
        # At t=T, spread_full = 0 + spread_table
        sf = spread_full(T, GAMMA, SIGMA, T, K)
        st = spread_table(GAMMA, K)
        assert abs(sf - st) < 1e-10

    def test_full_spread_at_t0(self):
        sf = spread_full(0, GAMMA, SIGMA, T, K)
        st = spread_table(GAMMA, K)
        assert sf > st  # full spread is larger at t=0

    def test_spread_identity(self):
        # delta_a + delta_b = spread_full
        da = delta_inventory_ask(Q, T_NOW, GAMMA, SIGMA, T, K)
        db = delta_inventory_bid(Q, T_NOW, GAMMA, SIGMA, T, K)
        sf = spread_full(T_NOW, GAMMA, SIGMA, T, K)
        assert abs(da + db - sf) < 1e-10


class TestAsymptotics:
    def test_theta1(self):
        assert theta_1(S0, T_NOW) == S0

    def test_theta2(self):
        expected = 0.5 * SIGMA**2 * GAMMA * (T - T_NOW)
        assert abs(theta_2(S0, T_NOW, GAMMA, SIGMA, T) - expected) < 1e-10


class TestEdgeCases:
    def test_zero_gamma_limit(self):
        # As gamma -> 0, inventory correction should vanish
        g_small = 1e-6
        r = reservation_mid(S0, 5, T_NOW, g_small, SIGMA, T)
        assert abs(r - S0) < 1e-3

    def test_zero_time_remaining(self):
        # At t=T, all reservation prices = s
        for q in range(-3, 4):
            ra = reservation_ask(S0, q, T, GAMMA, SIGMA, T)
            rb = reservation_bid(S0, q, T, GAMMA, SIGMA, T)
            assert abs(ra - S0) < 1e-10
            assert abs(rb - S0) < 1e-10

    def test_symmetric_at_q_zero(self):
        # At q=0, ask and bid should be symmetric around s
        ra = reservation_ask(S0, 0, T_NOW, GAMMA, SIGMA, T)
        rb = reservation_bid(S0, 0, T_NOW, GAMMA, SIGMA, T)
        assert abs(ra - S0 - (S0 - rb)) < 1e-10
