"""
Multi-label scrap and defect classification system.

Classifies defects across dimensional, surface, structural, and functional categories
with confidence weighting and detection methodology attribution.
"""

from typing import Dict, List, Tuple
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.multioutput import MultiOutputClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import pickle


@dataclass
class DefectLabel:
    """Represents a single defect classification."""
    category: str  # 'dimensional', 'surface', 'structural', 'functional'
    defect_type: str  # e.g., 'undersized', 'scratch'
    confidence: float  # 0.0-1.0
    detection_method: str  # 'vision', 'cmm', 'manual'
    severity_score: float  # 0.0-1.0 impact on function


class ScrapClassifier:
    """Multi-label defect classification with confidence weighting."""
    
    DEFECT_TAXONOMY = {
        'dimensional': [
            'undersized', 'oversized', 'out_of_round', 'runout',
            'thickness_variation', 'length_error'
        ],
        'surface': [
            'scratches', 'porosity', 'sink_marks', 'surface_finish',
            'discoloration', 'contamination'
        ],
        'structural': [
            'voids', 'inclusions', 'delamination', 'cracks',
            'cold_weld', 'incomplete_fill'
        ],
        'functional': [
            'leaks', 'electrical_continuity', 'pressure_hold',
            'binding', 'assembly_fit'
        ]
    }
    
    def __init__(
        self,
        model_path: str | None = None,
        confidence_threshold: float = 0.65
    ):
        """
        Initialize scrap classifier.
        
        Args:
            model_path: Path to pre-trained model pickle
            confidence_threshold: Minimum confidence to include prediction
        """
        self.confidence_threshold = confidence_threshold
        self.scaler = StandardScaler()
        self.model: MultiOutputClassifier | None = None
        self.feature_names: List[str] = []
        
        if model_path:
            self.load_model(model_path)
    
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.DataFrame,
        feature_names: List[str] | None = None
    ) -> None:
        """
        Train multi-label classifier on historical defect data.
        
        Args:
            X: Feature matrix (process parameters, inspection measurements)
            y: Multi-label target matrix (one column per defect type)
            feature_names: Optional list of feature names for interpretability
        """
        if feature_names is None:
            feature_names = list(X.columns) if hasattr(X, 'columns') else [
                f"feature_{i}" for i in range(X.shape[1])
            ]
        
        X_scaled = self.scaler.fit_transform(X)
        self.feature_names = feature_names
        
        # Multi-label: each defect type is independent binary classification
        base_classifier = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_split=10,
            random_state=42,
            n_jobs=-1
        )
        self.model = MultiOutputClassifier(base_classifier)
        self.model.fit(X_scaled, y)
    
    def predict(
        self,
        X: pd.DataFrame | np.ndarray,
        return_probabilities: bool = True
    ) -> List[DefectLabel]:
        """
        Predict defects in new parts with confidence scores.
        
        Args:
            X: Feature vector or dataframe
            return_probabilities: Return confidence scores vs binary predictions
        
        Returns:
            List of DefectLabel objects sorted by severity
        """
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        X_scaled = self.scaler.transform(X.reshape(1, -1) if X.ndim == 1 else X)
        
        defects: List[DefectLabel] = []
        
        # Get probability estimates from each sub-classifier
        for idx, estimator in enumerate(self.model.estimators_):
            proba = estimator.predict_proba(X_scaled)[0, 1]
            
            if proba >= self.confidence_threshold:
                # Map index to defect type
                defect_type = self._index_to_defect(idx)
                category = self._get_category(defect_type)
                
                severity = self._compute_severity(defect_type, proba)
                
                defect = DefectLabel(
                    category=category,
                    defect_type=defect_type,
                    confidence=float(proba),
                    detection_method="ml_classifier",
                    severity_score=severity
                )
                defects.append(defect)
        
        # Sort by severity descending
        return sorted(defects, key=lambda d: d.severity_score, reverse=True)
    
    def predict_batch(
        self,
        X: pd.DataFrame | np.ndarray
    ) -> List[List[DefectLabel]]:
        """
        Classify multiple parts.
        
        Args:
            X: Feature matrix (N, F)
        
        Returns:
            List of defect lists, one per part
        """
        results = []
        for i in range(len(X)):
            row = X.iloc[i] if isinstance(X, pd.DataFrame) else X[i]
            results.append(self.predict(row))
        return results
    
    def _index_to_defect(self, idx: int) -> str:
        """Map classifier index to defect type."""
        counter = 0
        for category, defect_types in self.DEFECT_TAXONOMY.items():
            for defect_type in defect_types:
                if counter == idx:
                    return defect_type
                counter += 1
        return "unknown"
    
    def _get_category(self, defect_type: str) -> str:
        """Get category for defect type."""
        for category, defect_types in self.DEFECT_TAXONOMY.items():
            if defect_type in defect_types:
                return category
        return "unknown"
    
    def _compute_severity(self, defect_type: str, confidence: float) -> float:
        """
        Compute functional severity score.
        
        Functional defects have higher base severity than dimensional.
        """
        base_severity = {
            'dimensional': 0.3,
            'surface': 0.4,
            'structural': 0.7,
            'functional': 0.95
        }
        
        category = self._get_category(defect_type)
        return base_severity.get(category, 0.5) * confidence
    
    def save_model(self, path: str) -> None:
        """Save trained model to disk."""
        with open(path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'scaler': self.scaler,
                'feature_names': self.feature_names
            }, f)
    
    def load_model(self, path: str) -> None:
        """Load pre-trained model from disk."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.scaler = data['scaler']
            self.feature_names = data['feature_names']
