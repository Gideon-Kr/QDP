#<%REGION File header%>
#=============================================================================
# File      : test_dataloader.py
# Author    : Gideon Kruseman (info@gkruseman.nl)
# Version   : 1.0
# Date      : 5/19/2026 1:37:25 PM
# Changed   : 5/19/2026 1:37:32 PM
# Changed by: Gideon Kruseman (info@gkruseman.nl)
# Remarks   :
"""

"""
#=============================================================================
#<%/REGION File header%>
#! <%GTREE 1 initialization%>
#! <%GTREE 1.1 import libraries%>
from pathlib import Path
import json
import sys

#! <%GTREE 1.2 Setup Python path%>
# Get the absolute path to the project root
project_root = Path(__file__).resolve().parent.parent  # scripts/ -> QualDataProject/
sys.path.insert(0, str(project_root))  # Add to beginning of path

from src.data_processing.data_loader import DataLoader

#! <%GTREE 2 test%>
# Load config
with open('config/config.json', 'r') as f:
    config = json.load(f)

# Test DataLoader
data_loader = DataLoader(config, strict_matching=False)

# Test loading data
try:
    df = data_loader.load_training_data()
    print("? Data loaded successfully!")
    print(f"Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print("\nFirst row:")
    print(df.iloc[0])
except Exception as e:
    print(f"? Error loading data: {e}")
    import traceback
    traceback.print_exc()
#============================   End Of File   ================================