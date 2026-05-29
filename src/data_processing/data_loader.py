#<%REGION File header%>
#=============================================================================
# File      : data_loader.py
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
import warnings
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional
import pandas as pd
from dataclasses import dataclass

#! <%GTREE 1.2 set-up logging logger%>
import logging

# Just get the logger for this module
logger = logging.getLogger(__name__)

#! <%GTREE 2 classes%>
@dataclass
class DataConfig:
    metadata_fields: List[str]
    traceability_fields: List[str]
    classifiers: Dict[str, List[str]]
    strict_matching: bool = False

class DataLoader:
    def __init__(self, config: Dict[str, Any], strict_matching: bool = False):
        """
        Initialize with full configuration.

        Args:
            config: Dictionary containing all configuration paths
            strict_matching: If True, require exact matches for classifiers
        """
        self.config = config
        self.strict_matching = strict_matching
        self._load_metadata_config()
        self._load_classifiers()
        self.data_config.strict_matching = strict_matching
        self.mismatches = []  # Initialize mismatches list

    def _load_metadata_config(self) -> None:
        """Load metadata fields configuration."""
        metadata_path = Path(self.config["classification_workflow"]["metadata_fields_used_path"])
        with open(metadata_path, 'r') as f:
            metadata_config = json.load(f)
        self.data_config = DataConfig(
            metadata_fields=metadata_config["metadata_fields_used"],
            traceability_fields=metadata_config.get("traceability_fields", []),
            classifiers={},
            strict_matching=self.strict_matching
        )

    def _load_classifiers(self) -> None:
        """Load classifiers for each indicator."""
        classifiers_path = Path(self.config["classification_workflow"]["classifiers_path"])
        with open(classifiers_path, 'r') as f:
            classifiers = json.load(f)
        self.data_config.classifiers = classifiers

    def load_training_data(self) -> pd.DataFrame:
        """
        Load and preprocess training data from nested JSON format.
        This is the method that was missing in your error.
        """
        data_path = Path(self.config["classification_workflow"]["final_training_data_path"])
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Convert to DataFrame
        df = pd.DataFrame(data['training_data'])

        # === DATA CLEANING ===
        # Remove rows with empty indicator or classification
        df = df[df['indicator_description'].str.strip() != '']
        df = df[df['classification_description'].str.strip() != '']

        # Extract metadata fields
        if 'metadata' in df.columns:
            metadata_df = pd.json_normalize(df['metadata'])
            df = pd.concat([df.drop('metadata', axis=1), metadata_df], axis=1)

        # Extract quality_control_metadata fields
        if 'quality_control_metadata' in df.columns:
            qc_df = pd.json_normalize(df['quality_control_metadata'])
            for field in self.data_config.traceability_fields:
                if field in qc_df.columns:
                    df[field] = qc_df[field]
            df = df.drop('quality_control_metadata', axis=1)

        # Ensure all required metadata fields exist
        for field in self.data_config.metadata_fields:
            if field not in df.columns:
                raise ValueError(f"Required metadata field '{field}' not found in data")

        # Create label combinations
        df['broad_concept_indicator'] = df.apply(
            lambda row: f"{row['broad_concept_description']}~{row['indicator_description']}",
            axis=1
        )

        # Track mismatches
        self.mismatches = []

        df['indicator_classifier'] = df.apply(
            lambda row: self._get_indicator_classifier(row),
            axis=1
        )

        # Report mismatches if any
        if self.mismatches:
            self._report_mismatches()

        return df

    def _get_indicator_classifier(self, row) -> str:
        """
        Create indicator~classifier combination using the classifiers config.
        Handles both exact and partial matches.
        """
        indicator = row['indicator_description']
        classification = row['classification_description']

        # Check if this indicator exists in our classifiers config
        if indicator not in self.data_config.classifiers:
            error_msg = (
                f"Indicator '{indicator}' not found in classifiers config. "
                f"Available indicators: {list(self.data_config.classifiers.keys())}"
            )
            if self.data_config.strict_matching:
                raise ValueError(error_msg)
            else:
                self.mismatches.append({
                    'type': 'missing_indicator',
                    'indicator': indicator,
                    'classification': classification,
                    'message': error_msg
                })
                return f"{indicator}~{classification}"

        # Get valid classifiers for this indicator
        valid_classifiers = self.data_config.classifiers[indicator]

        # Try exact match first
        if classification in valid_classifiers:
            return f"{indicator}~{classification}"

        # Try partial matching (if not in strict mode)
        if not self.data_config.strict_matching:
            # Find classifiers that contain the classification string
            matches = [c for c in valid_classifiers if classification in c]

            if len(matches) == 1:
                matched_classifier = matches[0]
                self.mismatches.append({
                    'type': 'partial_match',
                    'indicator': indicator,
                    'original_classification': classification,
                    'matched_classifier': matched_classifier,
                    'message': f"Used partial match: '{classification}' -> '{matched_classifier}'"
                })
                return f"{indicator}~{matched_classifier}"
            elif len(matches) > 1:
                self.mismatches.append({
                    'type': 'ambiguous_match',
                    'indicator': indicator,
                    'original_classification': classification,
                    'possible_matches': matches,
                    'message': f"Ambiguous match for '{classification}': {matches}"
                })
                warnings.warn(
                    f"Ambiguous match for '{classification}' in indicator '{indicator}'. "
                    f"Using first match: '{matches[0]}'. All matches: {matches}",
                    UserWarning
                )
                return f"{indicator}~{matches[0]}"
            else:
                # No matches found
                error_msg = (
                    f"Classification '{classification}' not found in classifiers for indicator '{indicator}'. "
                    f"Valid classifiers: {valid_classifiers}"
                )
                self.mismatches.append({
                    'type': 'no_match',
                    'indicator': indicator,
                    'classification': classification,
                    'valid_classifiers': valid_classifiers,
                    'message': error_msg
                })
                if self.data_config.strict_matching:
                    raise ValueError(error_msg)
                else:
                    warnings.warn(
                        f"No match found for '{classification}' in indicator '{indicator}'. "
                        f"Using original classification. Valid options: {valid_classifiers}",
                        UserWarning
                    )
                    return f"{indicator}~{classification}"

        # If we get here, we're in strict mode and no match was found
        error_msg = (
            f"Classification '{classification}' not found in classifiers for indicator '{indicator}'. "
            f"Valid classifiers: {valid_classifiers}"
        )
        raise ValueError(error_msg)

    def _report_mismatches(self) -> None:
        """Report all mismatches found during data loading."""
        if not self.mismatches:
            return

        print("\n" + "="*80)
        print("??  CLASSIFICATION MISMATCHES DETECTED")
        print("="*80)

        for i, mismatch in enumerate(self.mismatches, 1):
            print(f"\n{i}. {mismatch['type'].upper().replace('_', ' ')}")
            print(f"   Indicator: {mismatch['indicator']}")
            print(f"   Classification: {mismatch.get('original_classification', mismatch.get('classification'))}")

            if mismatch['type'] == 'partial_match':
                print(f"   ? Matched to: {mismatch['matched_classifier']}")
            elif mismatch['type'] == 'ambiguous_match':
                print(f"   ? Possible matches: {mismatch['possible_matches']}")
            elif mismatch['type'] == 'no_match':
                print(f"   ? Valid classifiers: {mismatch['valid_classifiers']}")

            print(f"   Message: {mismatch['message']}")

        print("\n" + "="*80)
        print("??  END OF MISMATCH REPORT")
        print("="*80 + "\n")

        # Save to file
        output_dir = Path('outputs') / 'validation'
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / 'classification_mismatches.json', 'w') as f:
            json.dump(self.mismatches, f, indent=2)

    def get_classifiers_for_indicator(self, indicator: str) -> List[str]:
        """Get list of valid classifiers for a given indicator."""
        if indicator not in self.data_config.classifiers:
            raise ValueError(f"Indicator '{indicator}' not found in classifiers config")
        return self.data_config.classifiers[indicator]

#============================   End Of File   ================================