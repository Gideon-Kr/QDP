#<%REGION File header%>
#=============================================================================
# File      : word_ngram.py
# Author    : Gideon Kruseman (info@gkruseman.nl) [lead-developer]
# Version   : 1.0
# Date      : 5/19/2026 1:37:25 PM
# Changed   :
# Changed by:
# Remarks   :
"""
#! <%GTREE 0 base documentation%>
#! <%GTREE 0.1 purpose%>
Word n-gram text feature engineer.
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
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.pipeline import Pipeline
from typing import List, Optional, Tuple
import pandas as pd
import numpy as np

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
class WordNgramFeatureEngineer(BaseTextFeatureEngineer):
    """
    Word n-gram features with TF-IDF.
    """

    def __init__(
        self,
        text_fields: List[str],
        ngram_range: tuple = (1, 2),
        max_features: int = 5000,
        stop_words: str = 'english',
        clean_text: bool = True,
        **kwargs
    ):
        super().__init__(text_fields=text_fields, clean_text=clean_text, **kwargs)
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.stop_words = stop_words
        self.vectorizer = None

    def fit(self, X: pd.DataFrame, y=None):
        """Fit the word n-gram vectorizer."""
        texts = self._combine_text(X)
        self.vectorizer = CountVectorizer(
            ngram_range=self.ngram_range,
            max_features=self.max_features,
            stop_words=self.stop_words
        )
        self.vectorizer.fit(texts)
        self._fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform text data into word n-gram features."""
        if not self._fitted:
            raise RuntimeError("Feature engineer not fitted. Call fit() first.")

        texts = self._combine_text(X)
        return self.vectorizer.transform(texts).toarray()

    def get_feature_names(self) -> List[str]:
        """Get the feature names."""
        if not self._fitted:
            raise RuntimeError("Feature engineer not fitted. Call fit() first.")
        return [f"word_ngram_{name}" for name in self.vectorizer.get_feature_names_out()]

#============================   End Of File   ================================