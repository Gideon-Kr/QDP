#<%REGION File header%>
#=============================================================================
# File      : base_features.py
# Author    : Gideon Kruseman (info@gkruseman.nl) [lead-developer]
# Version   : 1.0
# Date      : 5/19/2026 1:37:25 PM
# Changed   :
# Changed by:
# Remarks   :
"""
#! <%GTREE 0 base documentation%>
#! <%GTREE 0.1 purpose%>
unified base class for all feature engineers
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
from typing import List, Optional, Union, Dict, Any
import pandas as pd
import numpy as np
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
class BaseFeatureEngineer(ABC):
    """
    Abstract base class for ALL feature engineers (text and metadata).
    """

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.fitted = False

    @abstractmethod
    def fit(self, X: pd.DataFrame, y=None):
        """Fit the feature engineer to the data."""
        pass

    @abstractmethod
    def transform(self, X: pd.DataFrame) -> Union[np.ndarray, pd.DataFrame]:
        """Transform the data into features."""
        pass

    def fit_transform(self, X: pd.DataFrame, y=None):
        """Fit and transform the data."""
        self.fit(X, y)
        return self.transform(X)

    @abstractmethod
    def get_feature_names(self) -> List[str]:
        """Get the names of the features."""
        pass

    def save(self, path: Path):
        """Save the feature engineer to disk."""
        path.mkdir(parents=True, exist_ok=True)
        dump(self, path / 'feature_engineer.joblib')
        import json
        with open(path / 'config.json', 'w') as f:
            json.dump(self.kwargs, f, indent=2)
        logger.info(f"Saved feature engineer to {path}")

    @classmethod
    def load(cls, path: Path):
        """Load a feature engineer from disk."""
        feature_engineer = load(path / 'feature_engineer.joblib')
        logger.info(f"Loaded feature engineer from {path}")
        return feature_engineer

#============================   End Of File   ================================