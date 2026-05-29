#=============================================================================
# File      : train_step1.py
# Author    : Gideon Kruseman (info@gkruseman.nl)
# Version   : 1.1
# Date      : 5/20/2026
# Remarks   : Streamlined version with consolidated validation and debugging
#=============================================================================

# <%GTREE 1 initialization%>
# <%GTREE 1.1 import libraries%>
import json
import sys
from pathlib import Path
from typing import Dict, Any, List
import pandas as pd
from datetime import datetime

# <%GTREE 1.2 Setup Python path%>
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

# <%GTREE 1.3 import components%>
# Now import from src
from src.data_processing.data_loader import DataLoader
from src.models.classical_ml.model_factory import ModelFactory
from src.features.feature_pipeline import FeaturePipeline
from src.features.text.tfidf_features import TfidfFeatureEngineer
from src.features.text.char_ngram import CharNgramFeatureEngineer
from src.features.metadata.onehot import OneHotFeatureEngineer

# <%GTREE 1.4 logging>
import logging
# Import and configure logging
from config.logging import setup_logging
setup_logging(log_file='outputs/logs/train_step1.log')
logger = logging.getLogger(__name__)

# <%GTREE 1.5 load configuration%>
def load_config(config_path: Path = None) -> Dict[str, Any]:
    """Load the main configuration file."""
    if config_path is None:
        config_path = project_root / 'config' / 'config.json'

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found at: {config_path}")

    with open(config_path, 'r') as f:
        config = json.load(f)

    return config


# <%GTREE 2 key methods%>

# <%GTREE 2.1 create feauture pipeline%>
def create_feature_pipeline(metadata_fields: List[str]) -> FeaturePipeline:
    """
    Create a feature pipeline with the best performing configuration.

    Args:
        metadata_fields: List of metadata field names

    Returns:
        Configured FeaturePipeline
    """
    feature_engineers = [
        TfidfFeatureEngineer(
            text_fields=['text_fragment', 'context_text'],
            max_features=5000,
            stop_words='english',
            lowercase=True
        ),
        CharNgramFeatureEngineer(
            text_fields=['text_fragment'],
            ngram_range=(3, 6),
            max_features=5000
        ),
        OneHotFeatureEngineer(
            metadata_fields=metadata_fields,
            drop=None  # Keep all categories
        )
    ]

    return FeaturePipeline(feature_engineers)

# <%GTREE 2.2 train and evaluate model%>
def train_and_evaluate_model(
    train_data: pd.DataFrame,
    val_data: pd.DataFrame,
    label_col: str,
    metadata_fields: List[str],
    model_config: Dict[str, Any],
    run_name: str,
    output_dir: Path
) -> Dict[str, Any]:
    """
    Train and evaluate a model with the given configuration.

    Args:
        train_data: Training data
        val_data: Validation data
        label_col: Name of the label column
        metadata_fields: List of metadata field names
        model_config: Model configuration
        run_name: Name for this run
        output_dir: Directory to save outputs

    Returns:
        Dictionary of evaluation metrics
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"Training model with config: {run_name}")
    logger.info(f"Model config: {model_config}")
    logger.info(f"{'='*60}")

    # Create feature pipeline
    feature_pipeline = create_feature_pipeline(metadata_fields)

    # Prepare data
    X_train = feature_pipeline.fit_transform(train_data)
    y_train = train_data[label_col].apply(lambda x: [x] if pd.notna(x) and x else []).values

    X_val = feature_pipeline.transform(val_data)
    y_val = val_data[label_col].apply(lambda x: [x] if pd.notna(x) and x else []).values

    # Create model
    model = ModelFactory.create_model(
        model_type='logistic_regression',
        config=model_config
    )

    # Train
    model.train(X_train, y_train)

    # Evaluate
    metrics = model.evaluate(X_val, y_val)

    # Add run information
    metrics['run_name'] = run_name
    metrics['model_config'] = model_config
    metrics['timestamp'] = datetime.now().isoformat()

    # Save model
    model_dir = output_dir / 'models' / run_name
    model.save(model_dir)

    # Save feature pipeline
    feature_pipeline.save(model_dir / 'feature_pipeline')

    # Save metrics
    with open(model_dir / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"\u2705 Completed run: {run_name}")
    logger.info(f"Metrics: {metrics}")

    return metrics

# <%GTREE 2.3 main method%>
def main():
    try:
        # Load main config
        config = load_config()
        run_name = config["run_name"]

        # Create output directory
        if config.get("output_dir"):
            output_dir = Path(config["output_dir"]) / run_name
        else:
            output_dir = project_root / 'outputs' / 'classification' / run_name

        # After creating output_dir, add:
        if not output_dir.parent.exists():
            raise FileNotFoundError(f"Parent directory does not exist: {output_dir.parent}")
        if not os.access(output_dir.parent, os.W_OK):
            raise PermissionError(f"No write permission for directory: {output_dir.parent}")

        output_dir.mkdir(parents=True, exist_ok=True)

        # After creating output_dir, add validation:
        if not output_dir.is_absolute():
            output_dir = project_root / output_dir

        logger.info(f"Output directory: {output_dir}")
        logger.info(f"Absolute path: {output_dir.resolve()}")

        # Normalize the path (resolves .., ., etc.)
        output_dir = output_dir.resolve()

        # Initialize data loader
        data_loader = DataLoader(config)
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
        metadata_fields = data_loader.data_config.metadata_fields
        logger.info(f"Using metadata fields: {metadata_fields}")

        # Load model configurations
        model_configs = ModelFactory.load_configs()['logistic_regression']

        # Run experiments with different model configurations
        results = []
        for config_name, model_config in model_configs.items():
            try:
                # Create a unique run name for this configuration
                experiment_run_name = f"{run_name}_{config_name}"

                # Create output directory for this experiment
                experiment_dir = output_dir / 'experiments' / config_name
                experiment_dir.mkdir(parents=True, exist_ok=True)

                # Train and evaluate
                metrics = train_and_evaluate_model(
                    train_data=train_df,
                    val_data=val_df,
                    label_col='broad_concept_indicator',
                    metadata_fields=metadata_fields,
                    model_config=model_config,
                    run_name=experiment_run_name,
                    output_dir=experiment_dir
                )
                results.append(metrics)
            except Exception as e:
                logger.error(f"Error with config {config_name}: {e}")
                import traceback
                traceback.print_exc()
                results.append({
                    'run_name': f"{run_name}_{config_name}",
                    'model_config': model_config,
                    'error': str(e),
                    'timestamp': datetime.now().isoformat()
                })

        # Save all results
        results_dir = output_dir / 'results'
        results_dir.mkdir(parents=True, exist_ok=True)

        # Save as JSON
        with open(results_dir / 'all_results.json', 'w') as f:
            json.dump(results, f, indent=2)

        # Save as CSV for easier analysis
        results_df = pd.DataFrame(results)
        results_df.to_csv(results_dir / 'all_results.csv', index=False)

        # Print summary
        logger.info("\n" + "="*60)
        logger.info("EXPERIMENT SUMMARY")
        logger.info("="*60)
        for result in results:
            if 'error' in result:
                logger.info(f"{result['run_name']} ({result['model_config'].get('solver', 'unknown')}): ERROR")
            else:
                logger.info(f"{result['run_name']} ({result['model_config'].get('solver', 'unknown')}):")
                logger.info(f"  Micro F1: {result['micro_f1']:.4f}")
                logger.info(f"  Macro F1: {result['macro_f1']:.4f}")
                logger.info(f"  Weighted F1: {result['weighted_f1']:.4f}")
                logger.info(f"  Config: {result['model_config']}")

        logger.info(f"\n\u2705 All experiments completed!")
        logger.info(f"Results saved to: {results_dir}")

    except Exception as e:
        logger.error(f"? Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

# <%GTREE 4 main%>
if __name__ == "__main__":
    main()

#============================   End Of File   ================================