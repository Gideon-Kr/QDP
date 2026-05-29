#<%REGION File header%>
#=============================================================================
# File      : model_factory.py
# Author    : Gideon Kruseman (info@gkruseman.nl) [lead-developer]
# Version   : 1.0
# Date      : 5/19/2026 1:37:25 PM
# Changed   :
# Changed by:
# Remarks   :
"""
#! <%GTREE 0 base documentation%>
#! <%GTREE 0.1 purpose%>
Factory for creating and configuring models.
This part of the Qualitative Data Analysis Project. This was initiated through the CGIAR Gender and Social Inclusion Accelerator Platform funded project "Gendered Dreams and Realities""
#! <%GTREE 0.2 requirements%>
<any python libraries that are used>
<or other requirements>

#! <%GTREE 0.3 datainput%>
#! <%GTREE 0.3.1 <sub division of input>%>
<brief description including formats>


#! <%GTREE 0.4 outpout%>
<brief description including formats>

#! <%GTREE 0.5 code structure%>

"""
#=============================================================================
#<%/REGION File header%>
#! <%GTREE 1 initialization%>
#! <%GTREE 1.1 import libraries%>
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import numpy as np
from typing import Dict, Any, Optional, List, Union, Tuple
import json
from pathlib import Path

# <%GTREE 1.2 Setup Python path%>
import sys
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

#! <%GTREE 1.3 import local components%>
from src.models.classical_ml.logistic_regression import LogisticRegressionModel


#! <%GTREE 1.4 set-up logging%>
import logging
logger = logging.getLogger(__name__)


#! <%GTREE 2 classes%>
class ClassicalMLModel:
    """Wrapper class to provide consistent interface for classical ML models."""

    def __init__(self, model):
        self.model = model

    def train(self, X, y):
        """Train the model (alias for fit)."""
        self.model.fit(X, y)
        return self

    def predict(self, X):
        """Make predictions."""
        return self.model.predict(X)

    def predict_proba(self, X):
        """Predict probabilities."""
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        elif hasattr(self.model, 'decision_function'):
            return self.model.decision_function(X)
        else:
            raise AttributeError("Model has no predict_proba or decision_function method")

    def save(self, path: Path):
        """Save the model to disk."""
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path / 'model.joblib')
        with open(path / 'model_config.json', 'w') as f:
            json.dump({
                'type': type(self.model).__name__,
                'params': self.model.get_params()
            }, f, indent=2)

    @classmethod
    def load(cls, path: Path):
        """Load a model from disk."""
        model = joblib.load(path / 'model.joblib')
        return cls(model)

    def __getattr__(self, name):
        """Delegate other attributes to the underlying model."""
        return getattr(self.model, name)

class ModelFactory:
    """Factory for creating classical ML models."""

    @staticmethod
    def load_configs(config_path: Optional[str] = None) -> Dict[str, Any]:
        """Load model configurations from file."""
        if config_path is None:
            config_path = Path(__file__).parent.parent.parent / 'config' / 'model_configs.json'

        try:
            with open(config_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            logger.warning(f"Config file not found at {config_path}, using defaults")
            return {}

    @staticmethod
    def create_model(model_type: str, config: Optional[Dict[str, Any]] = None) -> ClassicalMLModel:
        """Create a model based on type and configuration."""
        if config is None:
            config = {}

        # Filter out None values
        config = {k: v for k, v in config.items() if v is not None}

        if model_type == 'logistic_regression':
            # Default config for multi-label classification
            default_config = {
                'C': 1.0,
                'solver': 'lbfgs',
                'max_iter': 2000,
                'class_weight': 'balanced',
                'random_state': 42
            }
            default_config.update(config)
            base_model = LogisticRegression(**default_config)
            return ClassicalMLModel(MultiOutputClassifier(base_model))

        elif model_type == 'random_forest':
            default_config = {
                'n_estimators': 100,
                'class_weight': 'balanced',
                'random_state': 42,
                'n_jobs': -1
            }
            default_config.update(config)
            base_model = RandomForestClassifier(**default_config)
            return ClassicalMLModel(MultiOutputClassifier(base_model))

        elif model_type == 'xgboost':
            default_config = {
                'n_estimators': 100,
                'max_depth': 6,
                'learning_rate': 0.1,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'random_state': 42,
                'n_jobs': -1
            }
            default_config.update(config)
            base_model = XGBClassifier(**default_config)
            return ClassicalMLModel(MultiOutputClassifier(base_model))

        elif model_type == 'lightgbm':
            default_config = {
                'n_estimators': 100,
                'max_depth': -1,
                'learning_rate': 0.1,
                'num_leaves': 31,
                'random_state': 42,
                'n_jobs': -1
            }
            default_config.update(config)
            base_model = LGBMClassifier(**default_config)
            return ClassicalMLModel(MultiOutputClassifier(base_model))

        elif model_type == 'svm':
            default_config = {
                'C': 1.0,
                'kernel': 'linear',
                'class_weight': 'balanced',
                'random_state': 42
            }
            default_config.update(config)
            base_model = SVC(**default_config)
            return ClassicalMLModel(MultiOutputClassifier(base_model))

        elif model_type == 'catboost':
            default_config = {
                'iterations': 100,
                'depth': 6,
                'learning_rate': 0.1,
                'random_state': 42,
                'verbose': 0,
                'thread_count': -1
            }
            default_config.update(config)
            base_model = CatBoostClassifier(**default_config)
            return ClassicalMLModel(MultiOutputClassifier(base_model))

        elif model_type == 'voting':
            estimators = []
            for name, (model_type, params) in config['estimators']:
                model = ModelFactory.create_model(model_type, params)
                estimators.append((name, model.model))

            default_config = {
                'voting': 'soft'
            }
            if 'voting' in config:
                default_config['voting'] = config['voting']

            base_model = VotingClassifier(estimators=estimators, **default_config)
            return ClassicalMLModel(base_model)

        else:
            raise ValueError(f"Unknown model type: {model_type}")


#============================   End Of File   ================================