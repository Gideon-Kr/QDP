#<%REGION File header%>
#=============================================================================
# File      : target_encoding.py
# Author    : Gideon Kruseman (info@gkruseman.nl) [lead-developer]
# Version   : 1.0
# Date      : 5/19/2026 1:37:25 PM
# Changed   :
# Changed by:
# Remarks   :
"""
#! <%GTREE 0 base documentation%>
#! <%GTREE 0.1 purpose%>
Target encoding metadata feature engineer.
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
from sklearn.preprocessing import TargetEncoder, LabelEncoder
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
class TargetFeatureEngineer(BaseFeatureEngineer):
    """Target encoding feature engineer for categorical metadata."""

    def __init__(
        self,
        metadata_fields: List[str],
        target_field: str,
        smoothing: float = 1.0
    ):
        super().__init__(
            metadata_fields=metadata_fields,
            target_field=target_field,
            smoothing=smoothing
        )
        self.metadata_fields = metadata_fields
        self.target_field = target_field
        self.smoothing = smoothing
        self.encoders = {}
        self.target_means = {}

    def fit(self, data: pd.DataFrame) -> 'TargetFeatureEngineer':
        """Fit target encoding to the metadata."""
        # Encode target
        le = LabelEncoder()
        y_encoded = le.fit_transform(data[self.target_field])

        for field in self.metadata_fields:
            # Calculate target means for each category
            means = data.groupby(field)[self.target_field].mean().to_dict()

            # Smoothing: blend with global mean
            global_mean = y_encoded.mean()
            smoothed_means = {
                k: (v * len(data[data[field] == k]) + global_mean * self.smoothing) /
                   (len(data[data[field] == k]) + self.smoothing)
                for k, v in means.items()
            }
            self.target_means[field] = smoothed_means

            # Create encoder for unseen categories
            self.encoders[field] = {k: i for i, k in enumerate(means.keys())}

        self.fitted = True
        return self

    def transform(self, data: pd.DataFrame) -> np.ndarray:
        """Transform metadata into target-encoded features."""
        if not self.fitted:
            raise RuntimeError("Feature engineer not fitted. Call fit() first.")

        features = []
        for field in self.metadata_fields:
            # Map categories to their target means
            encoded = data[field].map(self.target_means[field]).fillna(
                data[self.target_field].mean()
            ).values.reshape(-1, 1)
            features.append(encoded)
        return np.hstack(features)

    def get_feature_names(self) -> List[str]:
        """Get the feature names."""
        if not self.fitted:
            raise RuntimeError("Feature engineer not fitted. Call fit() first.")
        return [f"target_{field}" for field in self.metadata_fields]





#============================   End Of File   ================================