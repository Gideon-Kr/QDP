#<%REGION File header%>
#=============================================================================
# File      : test_feature_combinations.py
# Author    : Gideon Kruseman (info@gkruseman.nl) [lead-developer]
# Version   : 1.0
# Date      : 5/19/2026 1:37:25 PM
# Changed   :
# Changed by:
# Remarks   :
"""
#! <%GTREE 0 base documentation%>
#! <%GTREE 0.1 purpose%>
Script to test different feature combinations with the logistic regression model.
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
import json
from pathlib import Path
from typing import Dict, List, Any
import pandas as pd
from datetime import datetime

# <%GTREE 1.2 Setup Python path%>
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

#! <%GTREE 1.3 import local components%>
from src.data_processing.data_loader import DataLoader
from src.models.classical_ml.logistic_regression import LogisticRegressionModel


#! <%GTREE 1.4 set-up logging%>
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)
# Add coloring to logging setup
import colorlog

handler = colorlog.StreamHandler()
handler.setFormatter(colorlog.ColoredFormatter(
    '%(log_color)s%(asctime)s - %(levelname)s - %(message)s',
    log_colors={
        'DEBUG':    'cyan',
        'INFO':     'green',
        'WARNING':  'yellow',
        'ERROR':    'red',
        'CRITICAL': 'red,bg_white',
    }
))
logging.getLogger().addHandler(handler)

logger = logging.getLogger(__name__)


#! <%GTREE 2 methods%>
def load_config() -> Dict[str, Any]:
    """Load the main configuration file."""
    config_path = project_root / 'config' / 'config.json'
    with open(config_path, 'r') as f:
        return json.load(f)

def test_feature_combination(
    train_data: pd.DataFrame,
    val_data: pd.DataFrame,
    label_col: str,
    metadata_fields: List[str],
    feature_config: Dict[str, Any],
    run_name: str
) -> Dict[str, Any]:
    """
    Test a specific feature combination.

    Args:
        train_data: Training data
        val_data: Validation data
        label_col: Name of the label column
        metadata_fields: List of metadata field names
        feature_config: Configuration for feature engineers
        run_name: Name for this experiment

    Returns:
        Dictionary of evaluation metrics
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"Testing feature combination: {run_name}")
    logger.info(f"Feature config: {feature_config}")
    logger.info(f"{'='*60}")

    # Create and train model
    model = LogisticRegressionModel(
        use_context=True,
        metadata_fields=metadata_fields
    )

    model.train(
        train_data=train_data,
        label_col=label_col,
        metadata_fields=metadata_fields,
        feature_config=feature_config
    )

    # Evaluate
    metrics = model.evaluate(val_data, label_col)

    # Add run information to metrics
    metrics['run_name'] = run_name
    metrics['feature_config'] = feature_config
    metrics['timestamp'] = datetime.now().isoformat()

    return metrics

def main():
    try:
        # Load configuration and data
        config = load_config()
        data_loader = DataLoader(config)

        # Load and prepare data
        df = data_loader.load_training_data()

        # Remove rows with empty labels
        df = df[df['broad_concept_indicator'].notna()]

        # Split data (stratified)
        from sklearn.model_selection import train_test_split
        train_df, val_df = train_test_split(
            df,
            test_size=0.2,
            random_state=42,
            stratify=df['broad_concept_indicator']
        )

        # Metadata fields
        metadata_fields = ['context_type', 'country', 'gender']

        # Define feature combinations to test
        feature_combinations = [
            {
                'name': 'tfidf_only',
                'config': {
                    'text': {'tfidf': True, 'char_ngram': False, 'word_ngram': False},
                    'metadata': {'onehot': False}
                }
            },
            {
                'name': 'tfidf_metadata',
                'config': {
                    'text': {'tfidf': True, 'char_ngram': False, 'word_ngram': False},
                    'metadata': {'onehot': True}
                }
            },
            {
                'name': 'char_ngram_only',
                'config': {
                    'text': {'tfidf': False, 'char_ngram': True, 'word_ngram': False},
                    'metadata': {'onehot': False}
                }
            },
            {
                'name': 'char_ngram_metadata',
                'config': {
                    'text': {'tfidf': False, 'char_ngram': True, 'word_ngram': False},
                    'metadata': {'onehot': True}
                }
            },
            {
                'name': 'all_features',
                'config': {
                    'text': {'tfidf': True, 'char_ngram': True, 'word_ngram': False},
                    'metadata': {'onehot': True}
                }
            },
            {
                'name': 'tfidf_word_ngram_metadata',
                'config': {
                    'text': {'tfidf': True, 'char_ngram': False, 'word_ngram': True},
                    'metadata': {'onehot': True}
                }
            }
        ]

        # Run experiments
        results = []
        for combination in feature_combinations:
            try:
                metrics = test_feature_combination(
                    train_data=train_df,
                    val_data=val_df,
                    label_col='broad_concept_indicator',
                    metadata_fields=metadata_fields,
                    feature_config=combination['config'],
                    run_name=combination['name']
                )
                results.append(metrics)
                logger.info(f"Results for {combination['name']}: {metrics}")
            except Exception as e:
                logger.error(f"Error testing {combination['name']}: {e}")
                import traceback
                traceback.print_exc()
                results.append({
                    'run_name': combination['name'],
                    'error': str(e),
                    'timestamp': datetime.now().isoformat()
                })

        # Save results
        output_dir = project_root / 'outputs' / 'experiments' / 'feature_combinations'
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save as JSON
        with open(output_dir / 'results.json', 'w') as f:
            json.dump(results, f, indent=2)

        # Save as CSV for easier analysis
        results_df = pd.DataFrame(results)
        results_df.to_csv(output_dir / 'results.csv', index=False)

        logger.info(f"\n? All experiments completed!")
        logger.info(f"Results saved to: {output_dir}")

        # Print summary
        print("\n" + "="*60)
        print("EXPERIMENT SUMMARY")
        print("="*60)
        for result in results:
            if 'error' in result:
                print(f"{result['run_name']}: ERROR - {result['error']}")
            else:
                print(f"{result['run_name']}:")
                print(f"  Micro F1: {result['micro_f1']:.4f}")
                print(f"  Macro F1: {result['macro_f1']:.4f}")
                print(f"  Weighted F1: {result['weighted_f1']:.4f}")

    except Exception as e:
        logger.error(f"Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()

#============================   End Of File   ================================