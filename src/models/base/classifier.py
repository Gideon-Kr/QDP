#<%REGION File header%>
#=============================================================================
# File      : classifier.py
# Author    : Gideon Kruseman (info@gkruseman.nl) [lead-developer]
# Version   : 1.0
# Date      : 5/19/2026 1:37:25 PM
# Changed   :
# Changed by:
# Remarks   :
"""
#! <%GTREE 0 base documentation%>
#! <%GTREE 0.1 purpose%>
Base classifier class for classification models.
<mention any overarching p;roject of which it is part>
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
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, Union
import pandas as pd
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import f1_score, classification_report
from joblib import dump, load
import json

# <%GTREE 1.2 Setup Python path%>
from pathlib import Path
import sys
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

#! <%GTREE 1.3 import local components%>
from src.models.base.model import BaseModel

#! <%GTREE 1.4 set-up logging%>
import logging
logger = logging.getLogger(__name__)


#! <%GTREE 2 classes%>
class BaseClassifier(BaseModel):
    """
    Abstract base class for classification models.

    Provides:
    - Multi-label classification support
    - Standardized evaluation metrics
    - Label encoding/decoding
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.mlb = None  # MultiLabelBinarizer for multi-label classification
        self.classes_ = None

    def train(self, X, y, **kwargs):
        """Train the classifier."""
        # Handle multi-label classification
        if isinstance(y, pd.Series):
            y = y.values

        # Check if we have multi-label data
        if isinstance(y[0], (list, tuple, np.ndarray)):
            self.mlb = MultiLabelBinarizer()
            y_encoded = self.mlb.fit_transform(y)
            self.classes_ = self.mlb.classes_
        else:
            y_encoded = y
            self.classes_ = np.unique(y)

        # Train the model
        self._train(X, y_encoded, **kwargs)
        self._trained = True
        return self

    @abstractmethod
    def _train(self, X, y, **kwargs):
        """Internal training method to be implemented by subclasses."""
        pass

    def predict(self, X, **kwargs):
        """Generate predictions."""
        if not self._trained:
            raise RuntimeError("Model not trained. Call train() first.")

        y_pred = self._predict(X, **kwargs)

        # Decode multi-label predictions if needed
        if self.mlb is not None:
            return self.mlb.inverse_transform(y_pred)
        return y_pred

    @abstractmethod
    def _predict(self, X, **kwargs):
        """Internal prediction method to be implemented by subclasses."""
        pass

    def evaluate(self, X, y, **kwargs):
        """Evaluate model performance."""
        if not self._trained:
            raise RuntimeError("Model not trained. Call train() first.")

        # Handle multi-label classification
        if isinstance(y, pd.Series):
            y = y.values

        if isinstance(y[0], (list, tuple, np.ndarray)):
            y_encoded = self.mlb.transform(y)
        else:
            y_encoded = y

        y_pred = self._predict(X, **kwargs)

        # Calculate metrics
        metrics = {
            'micro_f1': f1_score(y_encoded, y_pred, average='micro', zero_division=0),
            'macro_f1': f1_score(y_encoded, y_pred, average='macro', zero_division=0),
            'weighted_f1': f1_score(y_encoded, y_pred, average='weighted', zero_division=0)
        }

        # Per-class F1 for multi-label
        if self.mlb is not None:
            per_class_f1 = {}
            for i, class_name in enumerate(self.mlb.classes_):
                per_class_f1[class_name] = f1_score(
                    y_encoded[:, i],
                    y_pred[:, i],
                    average='binary',
                    zero_division=0
                )
            metrics['per_class_f1'] = per_class_f1

        return metrics

    def save(self, path: Path):
        """Save the model and its components to disk."""
        path.mkdir(parents=True, exist_ok=True)

        # Save the model
        dump(self, path / 'model.joblib')

        # Save MultiLabelBinarizer if it exists
        if self.mlb is not None:
            dump(self.mlb, path / 'mlb.joblib')

        # Save classes
        if self.classes_ is not None:
            np.save(path / 'classes.npy', self.classes_)

        # Save configuration
        config = {
            'model_type': self.__class__.__name__,
            'kwargs': self.kwargs,
            'trained': self._trained
        }
        with open(path / 'config.json', 'w') as f:
            json.dump(config, f, indent=2)

        logger.info(f"Saved model to {path}")

    @classmethod
    def load(cls, path: Path):
        """Load a model from disk."""
        # Load model
        model = load(path / 'model.joblib')

        # Load MultiLabelBinarizer if it exists
        mlb_path = path / 'mlb.joblib'
        if mlb_path.exists():
            model.mlb = load(mlb_path)

        # Load classes if they exist
        classes_path = path / 'classes.npy'
        if classes_path.exists():
            model.classes_ = np.load(classes_path, allow_pickle=True)

        logger.info(f"Loaded model from {path}")
        return model

#============================   End Of File   ================================