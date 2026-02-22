"""
Example: Analyze production scrap and generate root cause report.
"""

import numpy as np
import pandas as pd
from src.detection.scrap_classifier import ScrapClassifier
from src.analysis.root_cause_correlator import RootCauseCorrelator
from src.analysis.yield_forecaster import YieldForecaster


def example_scrap_analysis():
    """Demonstrate full scrap analysis pipeline."""
    
    # Simulate production data
    n_samples = 500
    process_params = pd.DataFrame({
        'temperature_c': np.random.normal(250, 15, n_samples),
        'pressure_bar': np.random.normal(8.5, 1.2, n_samples),
        'speed_rpm': np.random.normal(1200, 100, n_samples),
        'dwell_time_s': np.random.normal(45, 5, n_samples),
    })
    
    # Synthetic defect signal (temperature-dependent)
    defect_signal = (
        (process_params['temperature_c'] < 230).astype(int) |
        (process_params['temperature_c'] > 270).astype(int)
    ).values
    
    # Initialize correlator
    correlator = RootCauseCorrelator()
    
    # Analyze root causes
    root_causes = correlator.analyze(
        defect_signal=defect_signal,
        process_params=process_params,
        method='comprehensive'
    )
    
    print("=== ROOT CAUSE ANALYSIS ===")
    for i, cause in enumerate(root_causes[:5], 1):
        print(f"{i}. {cause.parameter_name}")
        print(f"   Confidence: {cause.confidence:.2%}")
        print(f"   Correlation: {cause.correlation_coefficient:.3f}")
        print(f"   Direction: {cause.direction}")
        if cause.lag_hours > 0:
            print(f"   Lag: {cause.lag_hours} hours")
        print()


if __name__ == "__main__":
    example_scrap_analysis()
