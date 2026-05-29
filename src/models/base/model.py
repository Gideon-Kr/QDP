#<%REGION File header%>
#=============================================================================
# File      : model.py
# Author    : Gideon Kruseman (info@gkruseman.nl)
# Version   : 1.0
# Date      : 5/19/2026 1:37:25 PM
# Changed   : 5/19/2026 1:37:32 PM
# Changed by: Gideon Kruseman (info@gkruseman.nl)
# Remarks   :
"""

"""
#=============================================================================
#<%/REGION File header%>
#! <%GTREE 1 initialization%>
#! <%GTREE 1.1 import libraries%>
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, Union
import pandas as pd
import numpy as np
import json
from joblib import dump, load
# <%GTREE 1.2 Setup Python path%>
from pathlib import Path
import sys
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

#! <%GTREE 1.3 import local components%>


#! <%GTREE 1.4 set-up logging%>
import logging
logger = logging.getLogger(__name__)


#! <%GTREE 2 classes%>
class BaseModel(ABC):
    """
    Abstract base class for all models.

    Provides:
    - Standardized interface for all models
    - Serialization methods
    - Basic training and prediction methods
    """

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self._trained = False

    @abstractmethod
    def train(self, X, y, **kwargs):
        """Train the model."""
        pass

    @abstractmethod
    def predict(self, X, **kwargs):
        """Generate predictions."""
        pass

    @abstractmethod
    def evaluate(self, X, y, **kwargs):
        """Evaluate model performance."""
        pass

    def save(self, path: Path):
        """Save the model to disk."""
        path.mkdir(parents=True, exist_ok=True)
        dump(self, path / 'model.joblib')
        logger.info(f"Saved model to {path}")

    @classmethod
    def load(cls, path: Path):
        """Load a model from disk."""
        model = load(path / 'model.joblib')
        logger.info(f"Loaded model from {path}")
        return model

    @property
    def is_trained(self) -> bool:
        """Check if the model has been trained."""
        return self._trained

#============================   End Of File   ================================