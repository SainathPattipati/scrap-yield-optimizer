"""
XGBoost-based yield forecasting with uncertainty quantification.

Predicts production yield given process parameter settings,
with Monte Carlo confidence intervals and counterfactual analysis.
"""

from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import xgboost as xgb


class YieldForecaster:
    """Predict yield rate from process parameters using gradient boosting."""
    
    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 7,
        learning_rate: float = 0.05
    ):
        """
        Initialize yield forecaster.
        
        Args:
            n_estimators: Number of boosting rounds
            max_depth: Maximum tree depth
            learning_rate: Learning rate for gradient boosting
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        
        self.model: xgb.XGBRegressor | None = None
        self.scaler = StandardScaler()
        self.feature_names: list[str] = []
        self.param_bounds: dict[str, Tuple[float, float]] = {}
    
    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: np.ndarray,
        feature_names: list[str] | None = None
    ) -> None:
        """
        Train yield forecaster on historical data.
        
        Args:
            X: Feature matrix (process parameters)
            y: Target array (yield rates 0.0-1.0)
            feature_names: Optional feature names
        """
        if isinstance(X, pd.DataFrame):
            feature_names = feature_names or list(X.columns)
            X_arr = X.values
        else:
            X_arr = X
        
        self.feature_names = feature_names or [f"param_{i}" for i in range(X_arr.shape[1])]
        
        # Store parameter bounds from training data
        self.param_bounds = {
            name: (float(X_arr[:, i].min()), float(X_arr[:, i].max()))
            for i, name in enumerate(self.feature_names)
        }
        
        X_scaled = self.scaler.fit_transform(X_arr)
        
        self.model = xgb.XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            random_state=42,
            objective='reg:squarederror'
        )
        self.model.fit(X_scaled, y)
    
    def predict(
        self,
        X: pd.DataFrame | np.ndarray,
        return_bounds: bool = True,
        confidence: float = 0.95
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray] | np.ndarray:
        """
        Predict yield with optional confidence intervals.
        
        Args:
            X: Feature vector or matrix
            return_bounds: Return uncertainty bounds via Monte Carlo
            confidence: Confidence level (0.95 = 95% CI)
        
        Returns:
            If return_bounds: (predictions, lower_bound, upper_bound)
            Else: predictions
        """
        if self.model is None:
            raise ValueError("Model not trained")
        
        if isinstance(X, pd.DataFrame):
            X_arr = X.values
        else:
            X_arr = X if X.ndim > 1 else X.reshape(1, -1)
        
        X_scaled = self.scaler.transform(X_arr)
        predictions = self.model.predict(X_scaled)
        
        if return_bounds:
            # Monte Carlo uncertainty quantification
            n_samples = 1000
            residual_std = np.std(
                self.model.predict(X_scaled) - self.model.predict(X_scaled)
            ) if hasattr(self, 'train_residuals') else 0.02  # Default 2% std
            
            samples = np.random.normal(
                predictions[:, np.newaxis],
                residual_std,
                (len(predictions), n_samples)
            )
            
            alpha = (1 - confidence) / 2
            lower = np.quantile(samples, alpha, axis=1)
            upper = np.quantile(samples, 1 - alpha, axis=1)
            
            return predictions, lower, upper
        
        return predictions
    
    def is_extrapolation(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """
        Detect points outside training parameter space (extrapolation risk).
        
        Args:
            X: Feature vector or matrix
        
        Returns:
            Boolean array indicating extrapolation points
        """
        if isinstance(X, pd.DataFrame):
            X_arr = X.values
        else:
            X_arr = X if X.ndim > 1 else X.reshape(1, -1)
        
        extrapolation = np.zeros(len(X_arr), dtype=bool)
        
        for i, (param_name, (lower, upper)) in enumerate(self.param_bounds.items()):
            extrapolation |= (X_arr[:, i] < lower) | (X_arr[:, i] > upper)
        
        return extrapolation
    
    def counterfactual_analysis(
        self,
        baseline_params: dict[str, float],
        parameter_to_vary: str,
        new_value: float
    ) -> Tuple[float, float]:
        """
        Counterfactual: what would yield be if parameter was different?
        
        Args:
            baseline_params: Baseline parameter dict
            parameter_to_vary: Name of parameter to change
            new_value: New value for that parameter
        
        Returns:
            (baseline_yield, counterfactual_yield)
        """
        # Create parameter vectors
        param_order = [p for p in self.feature_names if p in baseline_params]
        baseline_vec = np.array([baseline_params[p] for p in param_order])
        
        counterfactual_vec = baseline_vec.copy()
        if parameter_to_vary in param_order:
            idx = param_order.index(parameter_to_vary)
            counterfactual_vec[idx] = new_value
        
        baseline_yield = self.predict(baseline_vec.reshape(1, -1), return_bounds=False)[0]
        counterfactual_yield = self.predict(
            counterfactual_vec.reshape(1, -1),
            return_bounds=False
        )[0]
        
        return float(baseline_yield), float(counterfactual_yield)
    
    def sensitivity_analysis(
        self,
        baseline_params: dict[str, float],
        parameter_name: str,
        value_range: Tuple[float, float],
        n_points: int = 20
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Sensitivity analysis: how much does yield change with parameter?
        
        Args:
            baseline_params: Baseline parameter dict
            parameter_name: Parameter to vary
            value_range: (min_value, max_value) to test
            n_points: Number of points to evaluate
        
        Returns:
            (parameter_values, yield_values)
        """
        param_values = np.linspace(value_range[0], value_range[1], n_points)
        yield_values = []
        
        for param_val in param_values:
            counterfactual_params = baseline_params.copy()
            counterfactual_params[parameter_name] = param_val
            
            param_order = [p for p in self.feature_names if p in counterfactual_params]
            param_vec = np.array([counterfactual_params[p] for p in param_order])
            
            yield_pred = self.predict(param_vec.reshape(1, -1), return_bounds=False)[0]
            yield_values.append(yield_pred)
        
        return param_values, np.array(yield_values)
