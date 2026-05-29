#<%REGION File header%>
#=============================================================================
# File      : base.py
# Author    : Gideon Kruseman (info@gkruseman.nl) [lead-developer]
# Version   : 1.0
# Date      : 5/25/2026 1:37:25 PM
# Changed   :
# Changed by:
# Remarks   :
"""
#! <%GTREE 0 base documentation%>
#! <%GTREE 0.1 purpose%>
base class for all feature engineers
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
from typing import List, Dict, Any, Union, Optional
import pandas as pd
import numpy as np
import re
import joblib
import json
# <%GTREE 1.2 Setup Python path%>
from pathlib import Path
import sys
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

#! <%GTREE 1.3 import local components%>
"""
Base classes for feature engineers.
For backward compatibility, we import from the new unified base.
"""
from src.features.base_feature import BaseFeatureEngineer

# For backward compatibility with existing code
BaseTextFeatureEngineer = BaseFeatureEngineer


#! <%GTREE 1.4 set-up logging%>
import logging
logger = logging.getLogger(__name__)


#! <%GTREE 2 classes%>
__all__ = ['BaseFeatureEngineer', 'BaseTextFeatureEngineer']

#============================   End Of File   ================================