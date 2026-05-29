#<%REGION File header%>
#=============================================================================
# File      : data_splitter.py
# Author    : Gideon Kruseman (info@gkruseman.nl) [lead-developer]
# Version   : 1.0
# Date      : 5/25/2026 1:37:25 PM
# Changed   :
# Changed by:
# Remarks   :
"""
#! <%GTREE 0 base documentation%>
#! <%GTREE 0.1 purpose%>
class for doifferent data splitting strategies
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
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit, GroupShuffleSplit
from typing import Tuple, Optional
import pandas as pd
import numpy as np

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
class DataSplitter:
    """Class for different data splitting strategies."""

    @staticmethod
    def stratified_split(
        X: pd.DataFrame,
        y: np.ndarray,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
        """Stratified train-test split."""
        return train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )

    @staticmethod
    def unstratified_split(
        X: pd.DataFrame,
        y: np.ndarray,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
        """Regular train-test split (unstratified)."""
        return train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state
        )

    @staticmethod
    def group_split(
        X: pd.DataFrame,
        y: np.ndarray,
        groups: np.ndarray,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
        """Group-based train-test split."""
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, val_idx = next(gss.split(X, y, groups=groups))
        return X.iloc[train_idx], X.iloc[val_idx], y[train_idx], y[val_idx]

    @staticmethod
    def get_split_strategies():
        """Get all available split strategies."""
        return {
            'stratified': DataSplitter.stratified_split,
            'unstratified': DataSplitter.unstratified_split,
            'group': DataSplitter.group_split
        }
#============================   End Of File   ================================