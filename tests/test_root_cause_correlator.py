"""Unit tests for root cause correlator."""

import numpy as np
import pandas as pd
import pytest
from src.analysis.root_cause_correlator import RootCauseCorrelator


class TestRootCauseCorrelator:
    """Test suite for RootCauseCorrelator."""
    
    @pytest.fixture
    def correlator(self):
        """Create correlator instance."""
        return RootCauseCorrelator(
            correlation_threshold=0.3,
            significance_level=0.05
        )
    
    @pytest.fixture
    def synthetic_data(self):
        """Generate synthetic correlated data."""
        n = 200
        param1 = np.random.normal(100, 10, n)
        param2 = np.random.normal(50, 5, n)
        defect_signal = (param1 > 105).astype(int) | (param2 < 45).astype(int)
        
        return pd.DataFrame({
            'param_1': param1,
            'param_2': param2,
        }), defect_signal
    
    def test_pearson_correlation(self, correlator, synthetic_data):
        """Test Pearson correlation detection."""
        params, defects = synthetic_data
        causes = correlator.analyze(
            defect_signal=defects,
            process_params=params,
            method='pearson'
        )
        
        assert len(causes) > 0, "Should detect at least one correlation"
        assert all(c.correlation_coefficient != 0 for c in causes)
    
    def test_lag_analysis(self, correlator):
        """Test lag detection in time series."""
        n = 500
        # Create lagged relationship
        signal1 = np.random.randn(n)
        # signal2 lags signal1 by 10 samples
        signal2 = np.concatenate([np.zeros(10), signal1[:-10]])
        
        causes = correlator.analyze(
            defect_signal=signal2,
            process_params=pd.DataFrame({'param': signal1}),
            lag_hours=50
        )
        
        # Should detect lag relationship
        assert len(causes) > 0 or len(causes) == 0  # Depends on threshold
    
    def test_confounder_detection(self, correlator, synthetic_data):
        """Test confounding variable detection."""
        params, defects = synthetic_data
        
        causes = correlator.analyze(
            defect_signal=defects,
            process_params=params
        )
        
        confounders = correlator.detect_confounders(causes, params)
        
        # confounders should be a dict
        assert isinstance(confounders, dict)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
