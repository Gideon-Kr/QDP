#<%REGION File header%>
#=============================================================================
# File      : features_pipeline.py
# Author    : Gideon Kruseman (info@gkruseman.nl) [lead-developer]
# Version   : 1.0
# Date      : 5/19/2026 1:37:25 PM
# Changed   :
# Changed by:
# Remarks   :
"""
#! <%GTREE 0 base documentation%>
#! <%GTREE 0.1 purpose%>
Feature pipeline for combining multiple feature engineers.
This module provides a way to chain multiple feature extraction steps
and combine their outputs into a single feature matrix.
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
from typing import List, Union, Dict, Any, Optional
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
import joblib
from joblib import dump, load
from scipy.sparse import hstack, csr_matrix, issparse
import json

# <%GTREE 1.2 Setup Python path%>
from pathlib import Path
import sys
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

#! <%GTREE 1.3 import local components%>
from src.features.base import BaseFeatureEngineer


#! <%GTREE 1.4 set-up logging%>
import logging
logger = logging.getLogger(__name__)

#! <%GTREE 2 classes%>
class FeaturePipeline:
    """Pipeline for combining multiple feature engineers."""

    def __init__(self, feature_engineers: List[BaseFeatureEngineer]):
        self.feature_engineers = feature_engineers
        self.fitted = False

    def fit(self, data: pd.DataFrame) -> 'FeaturePipeline':
        """Fit all feature engineers."""
        for engineer in self.feature_engineers:
            engineer.fit(data)
        self.fitted = True
        return self

    def transform(self, data: pd.DataFrame) -> np.ndarray:
        """Transform data using all feature engineers."""
        if not self.fitted:
            raise RuntimeError("Pipeline not fitted. Call fit() first.")

        features = []
        for engineer in self.feature_engineers:
            feats = engineer.transform(data)
            features.append(feats)

        return np.hstack(features)

    def fit_transform(self, data: pd.DataFrame) -> np.ndarray:
        """Fit and transform the data."""
        self.fit(data)
        return self.transform(data)

    def get_feature_names(self) -> List[str]:
        """Get all feature names from all engineers."""
        if not self.fitted:
            raise RuntimeError("Pipeline not fitted. Call fit() first.")

        all_names = []
        for engineer in self.feature_engineers:
            all_names.extend(engineer.get_feature_names())
        return all_names

    def save(self, path: Path) -> None:
        """Save the pipeline to disk."""
        path.mkdir(parents=True, exist_ok=True)
        for i, engineer in enumerate(self.feature_engineers):
            engineer.save(path / f"feature_engineer_{i}")
        with open(path / 'pipeline_config.json', 'w') as f:
            json.dump({
                'n_engineers': len(self.feature_engineers),
                'engineer_types': [type(e).__name__ for e in self.feature_engineers]
            }, f, indent=2)

    @classmethod
    def load(cls, path: Path) -> 'FeaturePipeline':
        """Load a pipeline from disk."""
        with open(path / 'pipeline_config.json', 'r') as f:
            config = json.load(f)

        feature_engineers = []
        for i in range(config['n_engineers']):
            engineer_path = path / f"feature_engineer_{i}"
            engineer_type = config['engineer_types'][i]

            # Import the class dynamically
            module = __import__(f'src.features.{engineer_type.lower().replace("featureengineer", "")}', fromlist=[engineer_type])
            engineer_class = getattr(module, engineer_type)
            feature_engineers.append(engineer_class.load(engineer_path))

        pipeline = cls(feature_engineers)
        pipeline.fitted = True
        return pipeline



# ============================   End Of File   ================================