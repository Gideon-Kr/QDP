#<%REGION File header%>
#=============================================================================
# File      : base.py
# Author    : Gideon Kruseman (info@gkruseman.nl) [lead-developer]
# Version   : 1.0
# Date      : 5/19/2026 1:37:25 PM
# Changed   :
# Changed by:
# Remarks   :
"""
#! <%GTREE 0 base documentation%>
#! <%GTREE 0.1 purpose%>

Base class for all metadata feature engineers.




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
from typing import List, Optional, Union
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
class BaseMetadataFeatureEngineer(ABC):
    """
    Abstract base class for all metadata feature engineers.

    Provides:
    - Common functionality for metadata feature processing
    - Standardized interface for metadata features
    """

    def __init__(self, metadata_fields: List[str], **kwargs):
        """
        Initialize the metadata feature engineer.

        Args:
            metadata_fields: List of column names containing metadata
            **kwargs: Additional arguments for specific feature engineers
        """
        self.metadata_fields = metadata_fields
        self.kwargs = kwargs
        self._fitted = False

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
        return self.fit(X, y).transform(X)

    def _validate_metadata_fields(self, X: pd.DataFrame):
        """Validate that all metadata fields exist in the data."""
        missing_fields = [f for f in self.metadata_fields if f not in X.columns]
        if missing_fields:
            raise ValueError(f"Missing metadata fields: {missing_fields}")

    def save(self, path: Path):
        """Save the feature engineer to disk."""
        path.mkdir(parents=True, exist_ok=True)
        dump(self, path / 'feature_engineer.joblib')
        logger.info(f"Saved feature engineer to {path}")

    @classmethod
    def load(cls, path: Path):
        """Load a feature engineer from disk."""
        feature_engineer = load(path / 'feature_engineer.joblib')
        logger.info(f"Loaded feature engineer from {path}")
        return feature_engineer

    def __repr__(self):
        return f"{self.__class__.__name__}(metadata_fields={self.metadata_fields})"

#============================   End Of File   ================================