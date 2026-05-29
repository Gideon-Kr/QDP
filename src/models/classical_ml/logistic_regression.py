#<%REGION File header%>
#=============================================================================
# File      : logistic_regression.py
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
import json
from typing import Dict, Any, Optional, List, Union
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import Pipeline

# <%GTREE 1.2 Setup Python path%>
from pathlib import Path
import sys

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

#! <%GTREE 1.3 import local components%>
from src.models.base.classifier import BaseClassifier

#! <%GTREE 1.4 set-up logging%>
import logging
logger = logging.getLogger(__name__)

#! <%GTREE 2 classes%>
class LogisticRegressionModel(BaseClassifier):
    """
    Configurable Logistic Regression model.

    This model allows testing different:
    - Solvers ('lbfgs', 'liblinear', 'newton-cg', 'sag', 'saga')
    - Penalty types ('l1', 'l2', 'elasticnet', 'none')
    - Class weights ('balanced', None, or custom dict)
    - Regularization strengths (C values)
    - Max iterations
    """

    def __init__(self,
                 solver: str = 'lbfgs',
                 penalty: str = 'l2',
                 C: float = 1.0,
                 class_weight: Optional[Union[str, Dict]] = 'balanced',
                 max_iter: int = 1000,
                 multi_class: str = 'ovr',
                 random_state: Optional[int] = None,
                 **kwargs):
        """
        Initialize the logistic regression model.

        Args:
            solver: Algorithm to use in the optimization problem
            penalty: Used to specify the norm used in the penalization
            C: Inverse of regularization strength
            class_weight: Weights associated with classes
            max_iter: Maximum number of iterations for the solver to converge
            multi_class: Strategy for multi-class classification
            random_state: Seed for random number generation
            **kwargs: Additional arguments for LogisticRegression
        """
        super().__init__(**kwargs)
        self.solver = solver
        self.penalty = penalty
        self.C = C
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.multi_class = multi_class
        self.random_state = random_state
        self.model = None

        # Store configuration for saving/loading
        self.config = {
            'solver': solver,
            'penalty': penalty,
            'C': C,
            'class_weight': class_weight,
            'max_iter': max_iter,
            'multi_class': multi_class,
            'random_state': random_state
        }

    def _train(self, X, y, **kwargs):
        """Internal training method."""
        # Create the logistic regression model
        lr = LogisticRegression(
            solver=self.solver,
            penalty=self.penalty,
            C=self.C,
            class_weight=self.class_weight,
            max_iter=self.max_iter,
            multi_class=self.multi_class,
            random_state=self.random_state,
            **kwargs
        )

        # For multi-label classification, wrap in MultiOutputClassifier
        if self.mlb is not None:
            self.model = MultiOutputClassifier(lr, n_jobs=-1)
        else:
            self.model = lr

        # Train the model
        self.model.fit(X, y)

    def _predict(self, X, **kwargs):
        """Internal prediction method."""
        return self.model.predict(X)

    def get_params(self) -> Dict[str, Any]:
        """Get the model parameters."""
        return {
            'solver': self.solver,
            'penalty': self.penalty,
            'C': self.C,
            'class_weight': self.class_weight,
            'max_iter': self.max_iter,
            'multi_class': self.multi_class,
            'random_state': self.random_state
        }

    def set_params(self, **params):
        """Set model parameters."""
        for param, value in params.items():
            if hasattr(self, param):
                setattr(self, param, value)
                self.config[param] = value
            else:
                raise ValueError(f"Unknown parameter: {param}")

        # Update the model if already trained
        if self._trained:
            self.model.set_params(**params)

    def __repr__(self):
        return (f"LogisticRegressionModel(solver={self.solver}, penalty={self.penalty}, "
                f"C={self.C}, class_weight={self.class_weight}, max_iter={self.max_iter})")

#============================   End Of File   ================================