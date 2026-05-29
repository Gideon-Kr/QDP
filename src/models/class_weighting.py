#<%REGION File header%>
#=============================================================================
# File      : class_weighting.py
# Author    : Gideon Kruseman (info@gkruseman.nl) [lead-developer]
# Version   : 1.0
# Date      : 5/25/2026 1:37:25 PM
# Changed   :
# Changed by:
# Remarks   :
"""
#! <%GTREE 0 base documentation%>
#! <%GTREE 0.1 purpose%>
<brief description of the purpose of the code file>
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
from typing import Dict, Any, Optional
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline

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
class ClassWeightManager:
    """Manager for different class weighting and balancing strategies."""

    @staticmethod
    def get_class_weights(y: np.ndarray, strategy: str = 'balanced') -> Dict[int, float]:
        """Get class weights for imbalanced datasets."""
        if strategy == 'balanced':
            return compute_class_weight('balanced', classes=np.unique(y), y=y)
        elif strategy == 'balanced_subsample':
            return compute_class_weight('balanced_subsample', classes=np.unique(y), y=y)
        elif strategy is None:
            return None
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

    @staticmethod
    def get_sample_weights(y: np.ndarray, strategy: str = 'balanced') -> np.ndarray:
        """Get sample weights for imbalanced datasets."""
        class_weights = ClassWeightManager.get_class_weights(y, strategy)
        if class_weights is None:
            return np.ones(len(y))
        return np.array([class_weights[i] for i in y])

    @staticmethod
    def create_sampler(strategy: str = 'smote'):
        """Create a sampler for imbalanced datasets."""
        if strategy == 'smote':
            return SMOTE(random_state=42)
        elif strategy == 'undersample':
            return RandomUnderSampler(random_state=42)
        elif strategy == 'none':
            return None
        else:
            raise ValueError(f"Unknown sampler: {strategy}")

    @staticmethod
    def get_weighting_strategies():
        """Get all available weighting strategies."""
        return {
            'none': None,
            'balanced': 'balanced',
            'balanced_subsample': 'balanced_subsample',
            'smote': 'smote',
            'undersample': 'undersample'
        }

    @staticmethod
    def create_weighted_model(model, weighting_strategy: str, y: np.ndarray):
        """Create a model with the specified weighting strategy."""
        if weighting_strategy == 'none':
            return model
        elif weighting_strategy in ['balanced', 'balanced_subsample']:
            class_weights = ClassWeightManager.get_class_weights(y, weighting_strategy)
            if hasattr(model, 'class_weight'):
                model.set_params(class_weight=class_weights)
            return model
        elif weighting_strategy in ['smote', 'undersample']:
            sampler = ClassWeightManager.create_sampler(weighting_strategy)
            return ImbPipeline([
                ('sampler', sampler),
                ('model', model)
            ])
        else:
            raise ValueError(f"Unknown weighting strategy: {weighting_strategy}")
            
#============================   End Of File   ================================