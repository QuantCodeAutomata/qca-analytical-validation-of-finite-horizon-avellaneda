import pytest
import numpy as np
import sys
sys.path.insert(0, '/workspace/project')

from src.intensity_calibration import (
    pareto_mle, calibrate_exponential_intensity,
    synthetic_calibration_illustration, validate_calibrated_params
)


class TestParetoMLE:
    def test_recovers_alpha(self):
        np.random.seed(42)
        alpha_true = 1.5
        x_min = 1.0
        # Generate Pareto samples
        u = np.random.uniform(size=1000)
        samples = x_min / u ** (1 / alpha_true)
        alpha_hat, _ = pareto_mle(samples, x_min)
        assert abs(alpha_hat - alpha_true) < 0.1

    def test_positive_alpha(self):
        np.random.seed(0)
        samples = np.random.pareto(1.5, 100) + 1
        alpha_hat, _ = pareto_mle(samples, 1.0)
        assert alpha_hat > 0


class TestCalibrateExponentialIntensity:
    def test_output_shape(self):
        A, k = calibrate_exponential_intensity(1.5, 1.0, 140.0)
        assert isinstance(A, float)
        assert isinstance(k, float)

    def test_k_equals_alpha_K(self):
        alpha, K, Lambda = 1.5, 1.0, 210.0
        A, k = calibrate_exponential_intensity(alpha, K, Lambda)
        assert abs(k - alpha * K) < 1e-10

    def test_A_equals_Lambda_over_alpha(self):
        alpha, K, Lambda = 1.5, 1.0, 210.0
        A, k = calibrate_exponential_intensity(alpha, K, Lambda)
        assert abs(A - Lambda / alpha) < 1e-10

    def test_recovers_paper_params(self):
        # If alpha=1.53, K such that k=1.5
        alpha = 1.53
        K = 1.5 / alpha
        Lambda = 140.0 * alpha  # A*alpha
        A, k = calibrate_exponential_intensity(alpha, K, Lambda)
        assert abs(A - 140.0) < 0.5
        assert abs(k - 1.5) < 1e-10


class TestSyntheticIllustration:
    def test_returns_dataframe(self):
        import pandas as pd
        result = synthetic_calibration_illustration([1.5, 1.4], [1.0, 1.07], 200.0)
        assert isinstance(result, pd.DataFrame)

    def test_has_required_columns(self):
        result = synthetic_calibration_illustration([1.5], [1.0], 200.0)
        for col in ['alpha', 'K', 'Lambda', 'A', 'k']:
            assert col in result.columns


class TestValidateCalibrated:
    def test_returns_dataframe(self):
        import pandas as pd
        df = validate_calibrated_params(140.0, 1.5, np.linspace(0, 3, 20))
        assert isinstance(df, pd.DataFrame)

    def test_lambda_decreasing(self):
        df = validate_calibrated_params(140.0, 1.5, np.linspace(0, 5, 50))
        lambdas = df['lambda'].values
        assert all(lambdas[i] >= lambdas[i + 1] for i in range(len(lambdas) - 1))

    def test_lambda_positive(self):
        df = validate_calibrated_params(140.0, 1.5, np.linspace(0, 5, 50))
        assert (df['lambda'] > 0).all()
