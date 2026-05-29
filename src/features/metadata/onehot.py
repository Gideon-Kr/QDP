#<%REGION File header%>
#=============================================================================
# File      : onehot.py
# Author    : Gideon Kruseman (info@gkruseman.nl) [lead-developer]
# Version   : 1.0
# Date      : 5/19/2026 1:37:25 PM
# Changed   :
# Changed by:
# Remarks   :
"""
#! <%GTREE 0 base documentation%>
#! <%GTREE 0.1 purpose%>
One-hot encoding metadata feature engineer.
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
from sklearn.preprocessing import OneHotEncoder
from typing import List, Optional
import pandas as pd
import numpy as np

# <%GTREE 1.2 Setup Python path%>
from pathlib import Path
import sys
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

#! <%GTREE 1.3 import local components%>
from src.features.base_feature import BaseFeatureEngineer


#! <%GTREE 1.4 set-up logging%>
import logging
logger = logging.getLogger(__name__)


#! <%GTREE 2 classes%>
class OneHotFeatureEngineer(BaseFeatureEngineer):
    """One-hot encoding feature engineer for categorical metadata."""

    def __init__(
        self,
        metadata_fields: List[str],
        drop: str = None
    ):
        super().__init__(
            metadata_fields=metadata_fields,
            drop=drop
        )
        self.metadata_fields = metadata_fields
        self.encoder = None

    def fit(self, data: pd.DataFrame) -> 'OneHotFeatureEngineer':
        """Fit the one-hot encoder to the metadata."""
        self.encoder = OneHotEncoder(
            drop=self.kwargs['drop'],
            sparse_output=False
        )
        self.encoder.fit(data[self.metadata_fields])
        self.fitted = True
        return self

    def transform(self, data: pd.DataFrame) -> np.ndarray:
        """Transform metadata into one-hot encoded features."""
        if not self.fitted:
            raise RuntimeError("Feature engineer not fitted. Call fit() first.")
        return self.encoder.transform(data[self.metadata_fields])

    def get_feature_names(self) -> List[str]:
        """Get the feature names."""
        if not self.fitted:
            raise RuntimeError("Feature engineer not fitted. Call fit() first.")
        return [f"onehot_{name}" for name in self.encoder.get_feature_names_out()]


#============================   End Of File   ================================