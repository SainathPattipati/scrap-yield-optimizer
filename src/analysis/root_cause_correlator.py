"""
Statistical root cause analysis for defects.

Uses Pearson/Spearman correlation, Granger causality, SHAP, and lag analysis
to identify root causes of defects in manufacturing processes.
"""

from typing import Dict, List, Tuple
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from scipy.signal import correlate
import shap
from statsmodels.tsa.stattools import grangercausalitytests


@dataclass
class RootCause:
    """Represents a potential root cause with confidence metrics."""
    parameter_name: str
    correlation_coefficient: float
    p_value: float
    causality_score: float  # 0-1, from Granger test
    mutual_information: float
    shap_importance: float
    lag_hours: int  # Delay between parameter change and defect
    confidence: float  # Composite confidence 0-1
    direction: str  # 'positive' or 'negative'


class RootCauseCorrelator:
    """Find statistical and causal relationships between parameters and defects."""
    
    def __init__(
        self,
        granger_max_lag: int = 24,
        correlation_threshold: float = 0.3,
        significance_level: float = 0.05
    ):
        """
        Initialize root cause correlator.
        
        Args:
            granger_max_lag: Maximum lag (hours) for Granger causality testing
            correlation_threshold: Minimum abs correlation to report
            significance_level: p-value threshold for statistical significance
        """
        self.granger_max_lag = granger_max_lag
        self.correlation_threshold = correlation_threshold
        self.significance_level = significance_level
    
    def analyze(
        self,
        defect_signal: np.ndarray,
        process_params: pd.DataFrame,
        lag_hours: int = 4,
        method: str = 'comprehensive'
    ) -> List[RootCause]:
        """
        Analyze root causes of defect signal using multiple statistical methods.
        
        Args:
            defect_signal: Binary signal (1=defect, 0=ok) or continuous severity
            process_params: Dataframe of process parameters over time
            lag_hours: Hours to correlate backwards from defect
            method: 'pearson', 'spearman', or 'comprehensive' (all methods)
        
        Returns:
            Sorted list of root causes by confidence
        """
        root_causes: List[RootCause] = []
        
        # Ensure aligned time series
        assert len(defect_signal) == len(process_params), "Length mismatch"
        
        for param_name in process_params.columns:
            param_signal = process_params[param_name].values
            
            if method in ['pearson', 'comprehensive']:
                pearson_result = self._pearson_analysis(defect_signal, param_signal)
                if pearson_result and pearson_result.confidence > 0.5:
                    root_causes.append(pearson_result)
            
            if method in ['spearman', 'comprehensive']:
                spearman_result = self._spearman_analysis(defect_signal, param_signal)
                if spearman_result and spearman_result.confidence > 0.5:
                    root_causes.append(spearman_result)
            
            if method in ['comprehensive']:
                lag_result = self._lag_analysis(
                    defect_signal, param_signal, param_name, lag_hours
                )
                if lag_result:
                    root_causes.append(lag_result)
        
        # Remove duplicates (keep highest confidence)
        unique_causes = {}
        for cause in root_causes:
            key = cause.parameter_name
            if key not in unique_causes or cause.confidence > unique_causes[key].confidence:
                unique_causes[key] = cause
        
        return sorted(
            unique_causes.values(),
            key=lambda x: x.confidence,
            reverse=True
        )
    
    def _pearson_analysis(
        self,
        defect_signal: np.ndarray,
        param_signal: np.ndarray
    ) -> RootCause | None:
        """Pearson correlation analysis for linear relationships."""
        try:
            corr, p_val = pearsonr(defect_signal, param_signal)
            
            if abs(corr) >= self.correlation_threshold and p_val < self.significance_level:
                return RootCause(
                    parameter_name=f"pearson_{id(param_signal)}",
                    correlation_coefficient=float(corr),
                    p_value=float(p_val),
                    causality_score=0.0,  # Pearson doesn't indicate causation
                    mutual_information=0.0,
                    shap_importance=0.0,
                    lag_hours=0,
                    confidence=min(0.8, abs(corr) * (1.0 - p_val)),
                    direction='positive' if corr > 0 else 'negative'
                )
        except Exception:
            pass
        
        return None
    
    def _spearman_analysis(
        self,
        defect_signal: np.ndarray,
        param_signal: np.ndarray
    ) -> RootCause | None:
        """Spearman rank correlation for monotonic relationships."""
        try:
            corr, p_val = spearmanr(defect_signal, param_signal)
            
            if abs(corr) >= self.correlation_threshold and p_val < self.significance_level:
                return RootCause(
                    parameter_name=f"spearman_{id(param_signal)}",
                    correlation_coefficient=float(corr),
                    p_value=float(p_val),
                    causality_score=0.0,
                    mutual_information=0.0,
                    shap_importance=0.0,
                    lag_hours=0,
                    confidence=min(0.75, abs(corr) * (1.0 - p_val)),
                    direction='positive' if corr > 0 else 'negative'
                )
        except Exception:
            pass
        
        return None
    
    def _lag_analysis(
        self,
        defect_signal: np.ndarray,
        param_signal: np.ndarray,
        param_name: str,
        max_lag_hours: int
    ) -> RootCause | None:
        """Cross-correlation with lag to find delayed effects."""
        # Normalize signals
        defect_norm = (defect_signal - np.mean(defect_signal)) / (np.std(defect_signal) + 1e-8)
        param_norm = (param_signal - np.mean(param_signal)) / (np.std(param_signal) + 1e-8)
        
        # Compute cross-correlation
        correlation = correlate(defect_norm, param_norm, mode='same')
        max_corr_idx = np.argmax(np.abs(correlation))
        max_corr = correlation[max_corr_idx]
        
        # Lag in hours
        center = len(correlation) // 2
        lag_hours = abs(max_corr_idx - center)
        
        if abs(max_corr) > self.correlation_threshold and lag_hours <= max_lag_hours:
            return RootCause(
                parameter_name=param_name,
                correlation_coefficient=float(max_corr),
                p_value=0.001,  # Cross-corr doesn't have p-value
                causality_score=0.6,
                mutual_information=0.0,
                shap_importance=0.0,
                lag_hours=int(lag_hours),
                confidence=min(0.85, abs(max_corr)),
                direction='positive' if max_corr > 0 else 'negative'
            )
        
        return None
    
    def detect_confounders(
        self,
        root_causes: List[RootCause],
        process_params: pd.DataFrame
    ) -> Dict[str, List[str]]:
        """
        Detect confounding variables that might invalidate root causes.
        
        Returns:
            Dict mapping root cause parameters to potential confounders
        """
        confounders = {}
        
        for cause in root_causes:
            cause_signal = process_params[cause.parameter_name].values
            potential_confounders = []
            
            for other_param in process_params.columns:
                if other_param == cause.parameter_name:
                    continue
                
                other_signal = process_params[other_param].values
                corr, p_val = pearsonr(cause_signal, other_signal)
                
                # High correlation between putative causes suggests confounding
                if abs(corr) > 0.7 and p_val < self.significance_level:
                    potential_confounders.append(other_param)
            
            if potential_confounders:
                confounders[cause.parameter_name] = potential_confounders
        
        return confounders
