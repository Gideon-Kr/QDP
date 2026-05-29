#<%REGION File header%>
#=============================================================================
# File      : extract_subset.py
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
import json
import random
from pathlib import Path

#! <%GTREE 2 methods%>
def extract_subset(input_path: Path, output_path: Path, num_samples: int = 20):
    """Extract a random subset of samples."""
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Shuffle and take subset
    random.seed(42)  # For reproducibility
    random.shuffle(data['training_data'])
    subset = data['training_data'][:num_samples]

    # Save subset
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump({'training_data': subset}, f, indent=2)

    print(f"Extracted {len(subset)} samples to {output_path}")

#! <%GTREE 3 main%>
if __name__ == "__main__":
    input_path = Path('C:/Users/info/OneDrive/Documents/GENNOVATE/P_2026_02/analyse_CSV_Els_2/intermediate_results3/final_training_data.json')
    output_path = Path('data/final/training/final_training_data_alpha_0_0_1_test.json')
    extract_subset(input_path, output_path, num_samples=100)

#============================   End Of File   ================================