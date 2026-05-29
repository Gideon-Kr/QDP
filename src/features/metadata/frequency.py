#<%REGION File header%>
#=============================================================================
# File      : frequency.py
# Author    : Gideon Kruseman (info@gkruseman.nl) [lead-developer]
# Version   : 1.0
# Date      : 5/25/2026 1:37:25 PM
# Changed   :
# Changed by:
# Remarks   :
"""
#! <%GTREE 0 base documentation%>
#! <%GTREE 0.1 purpose%>
Frequency encoding feature engineer for categorical metadata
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
class FrequencyFeatureEngineer(BaseFeatureEngineer):
    """Frequency encoding feature engineer for categorical metadata."""

    def __init__(
        self,
        metadata_fields: List[str]
    ):
        super().__init__(metadata_fields=metadata_fields)
        self.metadata_fields = metadata_fields
        self.frequencies = {}

    def fit(self, data: pd.DataFrame) -> 'FrequencyFeatureEngineer':
        """Calculate frequencies for each categorical field."""
        for field in self.metadata_fields:
            self.frequencies[field] = data[field].value_counts(normalize=True).to_dict()
        self.fitted = True
        return self

    def transform(self, data: pd.DataFrame) -> np.ndarray:
        """Transform metadata into frequency-encoded features."""
        if not self.fitted:
            raise RuntimeError("Feature engineer not fitted. Call fit() first.")

        features = []
        for field in self.metadata_fields:
            features.append(data[field].map(self.frequencies[field]).values.reshape(-1, 1))
        return np.hstack(features)

    def get_feature_names(self) -> List[str]:
        """Get the feature names."""
        if not self.fitted:
            raise RuntimeError("Feature engineer not fitted. Call fit() first.")
        return [f"freq_{field}" for field in self.metadata_fields]




#============================   End Of File   ================================