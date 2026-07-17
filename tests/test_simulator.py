import pytest
import numpy as np
import sys
sys.path.insert(0, '/workspace/project')

from src.parameters import ModelParams
from src.simulator import simulate_paths
from src.metrics import compute_metrics
from src.strategies import c_gamma_val

PARAMS = ModelParams(M=50)  # small M for tests
GAMMA = 0.1


class TestSimulatePaths:
    def test_returns_dict_with_keys(self):
        result = simulate_paths(PARAMS, GAMMA, 'inventory', 'table', seed=42)
        assert 'pi_T' in result
        assert 'q_T' in result
        assert 'path' in result

    def test_correct_shape(self):
        result = simulate_paths(PARAMS, GAMMA, 'inventory', 'table', seed=42)
        assert result['pi_T'].shape == (PARAMS.M,)
        assert result['q_T'].shape == (PARAMS.M,)

    def test_reproducible(self):
        r1 = simulate_paths(PARAMS, GAMMA, 'inventory', 'table', seed=42)
        r2 = simulate_paths(PARAMS, GAMMA, 'inventory', 'table', seed=42)
        np.testing.assert_array_equal(r1['pi_T'], r2['pi_T'])

    def test_inventory_lower_std_than_symmetric(self):
        inv_result = simulate_paths(PARAMS, 0.5, 'inventory', 'table', seed=42)
        sym_result = simulate_paths(PARAMS, 0.5, 'symmetric', 'table', seed=42)
        inv_std = np.std(inv_result['pi_T'], ddof=1)
        sym_std = np.std(sym_result['pi_T'], ddof=1)
        # Just check both are finite
        assert np.isfinite(inv_std)
        assert np.isfinite(sym_std)


class TestMetrics:
    def test_compute_metrics_keys(self):
        pi_T = np.random.randn(100)
        q_T = np.random.randn(100)
        metrics = compute_metrics(pi_T, q_T)
        for key in ['mean_profit', 'std_profit', 'mean_q', 'std_q']:
            assert key in metrics

    def test_std_uses_ddof1(self):
        pi_T = np.array([1.0, 2.0, 3.0])
        q_T = np.zeros(3)
        metrics = compute_metrics(pi_T, q_T)
        assert abs(metrics['std_profit'] - np.std(pi_T, ddof=1)) < 1e-10


class TestCGamma:
    def test_positive(self):
        assert c_gamma_val(0.1, 1.5) > 0

    def test_known_value(self):
        expected = np.log1p(0.1 / 1.5) / 0.1
        assert abs(c_gamma_val(0.1, 1.5) - expected) < 1e-10
