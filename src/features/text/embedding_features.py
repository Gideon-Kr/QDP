#<%REGION File header%>
#=============================================================================
# File      : embedding_features.py
# Author    : Gideon Kruseman (info@gkruseman.nl) [lead-developer]
# Version   : 1.0
# Date      : 5/25/2026 1:37:25 PM
# Changed   :
# Changed by:
# Remarks   :
"""
#! <%GTREE 0 base documentation%>
#! <%GTREE 0.1 purpose%>
sentence embedding feature engineer for text fields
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
from sentence_transformers import SentenceTransformer
from typing import List
import pandas as pd
import numpy as np
import torch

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
class EmbeddingFeatureEngineer(BaseFeatureEngineer):
    """Sentence embedding feature engineer for text fields."""

    def __init__(
        self,
        text_fields: List[str],
        model_name: str = 'all-MiniLM-L6-v2',
        pooling: str = 'mean',
        normalize: bool = True
    ):
        super().__init__(
            text_fields=text_fields,
            model_name=model_name,
            pooling=pooling,
            normalize=normalize
        )
        self.text_fields = text_fields
        self.model = None

    def fit(self, data: pd.DataFrame) -> 'EmbeddingFeatureEngineer':
        """Load the sentence transformer model."""
        self.model = SentenceTransformer(self.kwargs['model_name'])
        self.fitted = True
        return self

    def transform(self, data: pd.DataFrame) -> np.ndarray:
        """Transform text data into embeddings."""
        if not self.fitted:
            raise RuntimeError("Feature engineer not fitted. Call fit() first.")

        # Combine all text fields
        texts = data[self.text_fields].apply(
            lambda row: ' '.join(row.values.astype(str)), axis=1
        ).tolist()

        embeddings = self.model.encode(
            texts,
            pooling=self.kwargs['pooling'],
            normalize_embeddings=self.kwargs['normalize']
        )
        return embeddings

    def get_feature_names(self) -> List[str]:
        """Get the feature names."""
        if not self.fitted:
            raise RuntimeError("Feature engineer not fitted. Call fit() first.")
        dim = self.model.get_sentence_embedding_dimension()
        return [f"embedding_{i}" for i in range(dim)]

#============================   End Of File   ================================