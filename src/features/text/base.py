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
#Base class for all text feature engineers.
#<mention any overarching p;roject of which it is part>
#! <%GTREE 0.2 requirements%>
#<any python libraries that are used>
#<or other requirements>

#! <%GTREE 0.3 datainput%>
#! <%GTREE 0.3.1 <sub division of input>%>
#<brief description including formats>
#

#! <%GTREE 0.4 outpout%>
#<brief description including formats>
#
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
import re
from joblib import dump, load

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
#! <%GTREE 2.1 base text feature engineer%>
class BaseTextFeatureEngineer(BaseFeatureEngineer):
    """
    Abstract base class for all text feature engineers.
    Extends BaseFeatureEngineer with text-specific functionality.
    """

    def __init__(self, text_fields: List[str], clean_text: bool = True, **kwargs):
        """
        Initialize the text feature engineer.

        Args:
            text_fields: List of column names containing text to process
            clean_text: Whether to clean the text before processing
            **kwargs: Additional arguments for specific feature engineers
        """
        super().__init__(**kwargs)
        self.text_fields = text_fields
        self.clean_text = clean_text

    def _combine_text(self, X: pd.DataFrame) -> pd.Series:
        """Combine multiple text fields into a single text string."""
        if not isinstance(X, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame")

        missing_fields = [f for f in self.text_fields if f not in X.columns]
        if missing_fields:
            raise ValueError(f"Missing text fields: {missing_fields}")

        combined = X[self.text_fields].apply(
            lambda row: ' '.join([str(x) if pd.notna(x) else '' for x in row]),
            axis=1
        )

        if self.clean_text:
            combined = combined.apply(self._clean_text)

        return combined

    def _clean_text(self, text: str) -> str:
        """Clean text by removing special characters and normalizing."""
        if not isinstance(text, str):
            text = str(text) if pd.notna(text) else ''

        text = re.sub(r'[^\w\s]', '', text)
        text = ' '.join(text.split()).lower().strip()
        return text if text else 'EMPTY_TEXT'

    def save(self, path: Path):
        """Save the feature engineer to disk."""
        super().save(path)

    @classmethod
    def load(cls, path: Path):
        """Load a feature engineer from disk."""
        return super().load(path)
        
#============================   End Of File   ================================