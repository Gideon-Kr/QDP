#<%REGION File header%>
#=============================================================================
# File      : <name>.py
# Author    : Gideon Kruseman (info@gkruseman.nl) [lead-developer]
# Version   : 1.0
# Date      : 5/19/2026 1:37:25 PM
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
from sklearn.feature_extraction.text import TfidfVectorizer
from typing import List, Optional, Union
import pandas as pd
import numpy as np
import re

# <%GTREE 1.2 Setup Python path%>
from pathlib import Path
import sys
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

#! <%GTREE 1.3 import local components%>
from src.features.text.base import BaseTextFeatureEngineer

#! <%GTREE 1.4 set-up logging%>
import logging
logger = logging.getLogger(__name__)


#! <%GTREE 2 classes%>
class TfidfFeatureEngineer(BaseTextFeatureEngineer):
    """TF-IDF feature engineer for text fields."""

    def __init__(
        self,
        text_fields: List[str],
        max_features: int = 5000,
        stop_words: Union[str, List[str], None] = 'english',
        analyzer: str = 'word',
        ngram_range: tuple = (1, 2),
        token_pattern: str = r'(?u)\b\w+\b',
        min_df: int = 5,
        max_df: float = 0.8
    ):
        super().__init__(
            text_fields=text_fields,
            max_features=max_features,
            stop_words=stop_words,
            analyzer=analyzer,
            ngram_range=ngram_range,
            token_pattern=token_pattern,
            min_df=min_df,
            max_df=max_df
        )
        self.text_fields = text_fields
        self.vectorizer = None

    def fit(self, data: pd.DataFrame) -> 'TfidfFeatureEngineer':
        """Fit the TF-IDF vectorizer to the text data."""
        # Combine all text fields
        texts = data[self.text_fields].apply(
            lambda row: ' '.join(row.values.astype(str)), axis=1
        )

        self.vectorizer = TfidfVectorizer(
            max_features=self.kwargs['max_features'],
            stop_words=self.kwargs['stop_words'],
            analyzer=self.kwargs['analyzer'],
            ngram_range=self.kwargs['ngram_range'],
            token_pattern=self.kwargs['token_pattern'],
            min_df=self.kwargs['min_df'],
            max_df=self.kwargs['max_df']
        )
        self.vectorizer.fit(texts)
        self.fitted = True
        return self

    def transform(self, data: pd.DataFrame) -> np.ndarray:
        """Transform text data into TF-IDF features."""
        if not self.fitted:
            raise RuntimeError("Feature engineer not fitted. Call fit() first.")

        texts = data[self.text_fields].apply(
            lambda row: ' '.join(row.values.astype(str)), axis=1
        )
        return self.vectorizer.transform(texts).toarray()

    def get_feature_names(self) -> List[str]:
        """Get the feature names."""
        if not self.fitted:
            raise RuntimeError("Feature engineer not fitted. Call fit() first.")
        return [f"tfidf_{name}" for name in self.vectorizer.get_feature_names_out()]

#============================   End Of File   ================================