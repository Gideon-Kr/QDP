#<%REGION File header%>
#=============================================================================
# File      : test_step1_models.py
# Author    : Gideon Kruseman (info@gkruseman.nl) [lead-developer]
# Version   : 1.0
# Date      : 5/19/2026 1:37:25 PM
# Changed   :
# Changed by:
# Remarks   :
"""
#! <%GTREE 0 base documentation%>
#! <%GTREE 0.1 purpose%>
Test script for Step 1: Broad Concept ~ Indicator classification
Tests three model types (LR, RF, DistilBERT) in different configurations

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
import sys
from pathlib import Path
from typing import Dict, List, Any
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score
import torch
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import f1_score, classification_report
from tqdm import tqdm

# <%GTREE 1.2 Setup Python path%>
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

#! <%GTREE 1.3 import local components%>
#! <%GTREE 1.3.1 import data loading%>
# Import data loading
from src.data_processing.data_loader import DataLoader

#! <%GTREE 1.3.2 import features pipeline%>
# Import feature pipeline
from src.features.feature_pipeline import FeaturePipeline
from src.features.text.tfidf_features import TfidfFeatureEngineer
from src.features.text.char_ngram import CharNgramFeatureEngineer
from src.features.metadata.onehot import OneHotFeatureEngineer

#! <%GTREE 1.3.3 import models%>
# Import models
from src.models.classical_ml.model_factory import ModelFactory
from src.models.neural.distilbert import DistilBertModel


#! <%GTREE 1.4 set-up logging%>
import logging
# Configure logging
from config.logging import setup_logging
setup_logging(log_file='outputs/logs/test_step1_models.log')
logger = logging.getLogger(__name__)

# <%GTREE 1.5 Check for GPU%>
logger.info(f"PyTorch version: {torch.__version__}")          # e.g., 2.2.0+cu121
logger.info(f"CUDA available: {torch.cuda.is_available()}")   # Should be True
logger.info(f"CUDA version: {torch.version.cuda}")           # Should be 12.1
logger.info(f"GPU: {torch.cuda.get_device_name(0)}")         # Should be RTX 4070

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"Using device: {device}")

x = torch.rand(5, 3).cuda()
logger.info(f"tensor on gpu: {x}")  # Should show a tensor on GPU




#! <%GTREE 2 methods%>
#! <%GTREE 2.1 load data%>
def load_data() -> pd.DataFrame:
    """Load and prepare data for Step 1."""
    try:
        # Load config
        config_path = project_root / 'config' / 'config.json'
        with open(config_path, 'r') as f:
            config = json.load(f)

        # Load data
        data_loader = DataLoader(config)
        df = data_loader.load_training_data()

        # Remove rows with empty labels
        df = df[df['broad_concept_indicator'].notna()]

        logger.info(f"Loaded {len(df)} samples with {df['broad_concept_indicator'].nunique()} unique labels")
        return df
    except Exception as e:
        logger.error(f"Failed to load data: {e}")
        raise

#! <%GTREE 2.2 create features%>
def create_feature_pipeline(metadata_fields: List[str]) -> FeaturePipeline:
    """Create a feature pipeline for Step 1."""
    feature_engineers = [
        TfidfFeatureEngineer(
            text_fields=['text_fragment', 'context_text'],
            max_features=5000,
            #stop_words='english',
            analyzer='char_wb',  # Character-level n-grams
            ngram_range=(3, 6)    # Match old model's range
        ),
        CharNgramFeatureEngineer(
            text_fields=['text_fragment'],
            ngram_range=(3, 6),
            max_features=3000
        ),
        OneHotFeatureEngineer(
            metadata_fields=metadata_fields,
            drop=None
        )
    ]
    return FeaturePipeline(feature_engineers)

#! <%GTREE 2.3 evaluate model%>
# In tests/test_step1_models.py, replace your evaluate_model function with this:
def evaluate_model(model, X_val, y_val, model_name: str, config: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate a model and return metrics."""
    try:
        y_pred = model.predict(X_val)

        # Ensure y_val and y_pred are numpy arrays
        y_true = np.array(y_val)
        y_pred = np.array(y_pred)

        # For multi-label classification, ensure we have the right shape
        if len(y_true.shape) == 1:
            y_true = y_true.reshape(-1, 1)
        if len(y_pred.shape) == 1:
            y_pred = y_pred.reshape(-1, 1)

        # Calculate metrics
        metrics = {
            'model': model_name,
            'config': config,
            'micro_f1': float(f1_score(y_true, y_pred, average='micro', zero_division=0)),  # Convert to float
            'macro_f1': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),  # Convert to float
            'weighted_f1': float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),  # Convert to float
            'classification_report': classification_report(y_true, y_pred, zero_division=0),
            'timestamp': datetime.now().isoformat()
        }

        return metrics
    except Exception as e:
        logger.error(f"Failed to evaluate model {model_name}: {e}")
        import traceback
        traceback.print_exc()
        return {
            'model': model_name,
            'config': config,
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }

#! <%GTREE 2.4 test logistic regression configs%>
def test_logistic_regression_configs(train_data: pd.DataFrame, val_data: pd.DataFrame,
                                   metadata_fields: List[str], output_dir: Path):
    """Test Logistic Regression with different configurations."""
    logger.info("\n" + "="*60)
    logger.info("TESTING LOGISTIC REGRESSION CONFIGURATIONS")
    logger.info("="*60)

    # Create feature pipeline
    feature_pipeline = create_feature_pipeline(metadata_fields)
    X_train = feature_pipeline.fit_transform(train_data)
    X_val = feature_pipeline.transform(val_data)

    # Prepare labels - FIXED VERSION
    mlb = MultiLabelBinarizer()
    y_train = mlb.fit_transform(train_data['broad_concept_indicator'].apply(
        lambda x: [x] if pd.notna(x) and x else []
    ))
    y_val = mlb.transform(val_data['broad_concept_indicator'].apply(
        lambda x: [x] if pd.notna(x) and x else []
    ))

    # Load LR configurations
    lr_configs = ModelFactory.load_configs().get('logistic_regression', {
        'default': {'C': 1.0, 'solver': 'lbfgs', 'max_iter': 1000},
        'strong_regularization': {'C': 0.1, 'solver': 'lbfgs', 'max_iter': 1000},
        'weak_regularization': {'C': 10.0, 'solver': 'lbfgs', 'max_iter': 1000},
        'liblinear': {'solver': 'liblinear', 'max_iter': 1000},
        'saga': {'solver': 'saga', 'max_iter': 1000},
        'no_class_weight': {'class_weight': None, 'solver': 'lbfgs', 'max_iter': 1000},
        'multinomial': {'solver': 'lbfgs', 'max_iter': 1000}
    })

    # Test each configuration
    lr_results = []
    lr_output_dir = output_dir / 'lr_configs'
    lr_output_dir.mkdir(parents=True, exist_ok=True)

    for config_name, config in lr_configs.items():
        try:
            logger.info(f"\nTesting LR config: {config_name}")

            # Create and train model
            model = ModelFactory.create_model('logistic_regression', config=config)
            model.train(X_train, y_train)

            # Evaluate
            y_pred = model.predict(X_val)
            metrics = evaluate_model(model, X_val, y_val, f"LR_{config_name}", config)
            lr_results.append(metrics)

            # Save model and metrics
            model_dir = lr_output_dir / config_name
            model.save(model_dir)
            with open(model_dir / 'metrics.json', 'w') as f:
                json.dump(metrics, f, indent=2)

            micro_f1 = metrics.get('micro_f1', 'N/A')
            macro_f1 = metrics.get('macro_f1', 'N/A')
            if isinstance(micro_f1, (int, float)) and isinstance(macro_f1, (int, float)):
                logger.info(f"LR {config_name} - Micro F1: {micro_f1:.4f}, Macro F1: {macro_f1:.4f}")
            else:
                logger.info(f"LR {config_name} - Micro F1: {micro_f1}, Macro F1: {macro_f1}")

        except Exception as e:
            logger.error(f"Failed to test LR config {config_name}: {e}")
            import traceback
            traceback.print_exc()
            lr_results.append({
                'model': f"LR_{config_name}",
                'config': config,
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            })

    # Save all LR results
    with open(lr_output_dir / 'all_results.json', 'w') as f:
        json.dump(lr_results, f, indent=2)

    return lr_results

#! <%GTREE 2.5 test random forest configs%>
def test_random_forest_configs(train_data: pd.DataFrame, val_data: pd.DataFrame,
                              metadata_fields: List[str], output_dir: Path):
    """Test Random Forest with different configurations."""
    logger.info("\n" + "="*60)
    logger.info("TESTING RANDOM FOREST CONFIGURATIONS")
    logger.info("="*60)

    # Create feature pipeline
    feature_pipeline = create_feature_pipeline(metadata_fields)
    X_train = feature_pipeline.fit_transform(train_data)
    X_val = feature_pipeline.transform(val_data)

    # Prepare labels - FIXED VERSION
    mlb = MultiLabelBinarizer()
    y_train = mlb.fit_transform(train_data['broad_concept_indicator'].apply(
        lambda x: [x] if pd.notna(x) and x else []
    ))
    y_val = mlb.transform(val_data['broad_concept_indicator'].apply(
        lambda x: [x] if pd.notna(x) and x else []
    ))

    # Define RF configurations
    rf_configs = {
        'default': {
            'n_estimators': 100,
            'class_weight': 'balanced',
            'max_depth': None,
            'random_state': 42,
            'n_jobs': -1
        },
        'balanced': {
            'n_estimators': 200,
            'class_weight': 'balanced_subsample',
            'max_depth': 10,
            'random_state': 42,
            'n_jobs': -1
        },
        'deep': {
            'n_estimators': 200,
            'class_weight': 'balanced',
            'max_depth': 20,
            'min_samples_leaf': 2,
            'random_state': 42,
            'n_jobs': -1
        }
    }

    # Test each configuration
    rf_results = []
    rf_output_dir = output_dir / 'rf_configs'
    rf_output_dir.mkdir(parents=True, exist_ok=True)

    for config_name, config in rf_configs.items():
        try:
            logger.info(f"\nTesting RF config: {config_name}")

            # Create and train model
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.multioutput import MultiOutputClassifier

            base_rf = RandomForestClassifier(**config)
            model = MultiOutputClassifier(base_rf)

            # Train (note: this is a simple version - you might want to wrap it in a class)
            model.fit(X_train, y_train)

            # Evaluate
            y_pred = model.predict(X_val)
            metrics = {
                'model': f"RF_{config_name}",
                'config': config,
                'micro_f1': f1_score(y_val, y_pred, average='micro', zero_division=0),
                'macro_f1': f1_score(y_val, y_pred, average='macro', zero_division=0),
                'weighted_f1': f1_score(y_val, y_pred, average='weighted', zero_division=0),
                'classification_report': classification_report(y_val, y_pred, zero_division=0),
                'timestamp': datetime.now().isoformat()
            }
            rf_results.append(metrics)

            # Save model and metrics
            import joblib
            model_dir = rf_output_dir / config_name
            model_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, model_dir / 'model.joblib')
            with open(model_dir / 'metrics.json', 'w') as f:
                json.dump(metrics, f, indent=2)

            logger.info(f"RF {config_name} - Micro F1: {metrics['micro_f1']:.4f}, "
                       f"Macro F1: {metrics['macro_f1']:.4f}")

        except Exception as e:
            logger.error(f"Failed to test RF config {config_name}: {e}")
            rf_results.append({
                'model': f"RF_{config_name}",
                'config': config,
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            })

    # Save all RF results
    with open(rf_output_dir / 'all_results.json', 'w') as f:
        json.dump(rf_results, f, indent=2)

    return rf_results

#! <%GTREE 2.6 test distilbert configs%>
def test_distilbert_configs(train_data: pd.DataFrame, val_data: pd.DataFrame,
                           metadata_fields: List[str], output_dir: Path):
    """Test DistilBERT with different configurations."""
    logger.info("\n" + "="*60)
    logger.info("TESTING DISTILBERT CONFIGURATIONS")
    logger.info("="*60)

    # Define DistilBERT configurations
    distilbert_configs = {
        'default': {
            'model_name': 'distilbert-base-uncased',
            'max_length': 128,
            'batch_size': 16,
            'learning_rate': 2e-5,
            'epochs': 3,
            'warmup_steps': 100
        },
        'small_batch': {
            'model_name': 'distilbert-base-uncased',
            'max_length': 128,
            'batch_size': 8,
            'learning_rate': 2e-5,
            'epochs': 3,
            'warmup_steps': 100
        }
    }

    # Test each configuration
    distilbert_results = []
    distilbert_output_dir = output_dir / 'distilbert_configs'
    distilbert_output_dir.mkdir(parents=True, exist_ok=True)

    for config_name, config in distilbert_configs.items():
        try:
            logger.info(f"\nTesting DistilBERT config: {config_name}")

            # Create and train model
            model = DistilBertModel(
                text_field='text_fragment',
                context_field='context_text',
                metadata_fields=metadata_fields,
                label_field='broad_concept_indicator',
                **config
            )

            # Train
            model.train(train_data)

            # Evaluate
            metrics = model.evaluate(val_data)
            metrics.update({
                'model': f"DistilBERT_{config_name}",
                'config': config,
                'timestamp': datetime.now().isoformat()
            })
            distilbert_results.append(metrics)

            # Save model and metrics
            model_dir = distilbert_output_dir / config_name
            model.save(model_dir)
            with open(model_dir / 'metrics.json', 'w') as f:
                json.dump(metrics, f, indent=2)

            logger.info(f"DistilBERT {config_name} - Micro F1: {metrics.get('micro_f1', 0):.4f}, "
                       f"Macro F1: {metrics.get('macro_f1', 0):.4f}")

        except Exception as e:
            logger.error(f"Failed to test DistilBERT config {config_name}: {e}")
            distilbert_results.append({
                'model': f"DistilBERT_{config_name}",
                'config': config,
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            })

    # Save all DistilBERT results
    with open(distilbert_output_dir / 'all_results.json', 'w') as f:
        json.dump(distilbert_results, f, indent=2)

    return distilbert_results

#! <%GTREE 2.7 main metgod%>
def main():
    try:
        # Load data
        df = load_data()

        # Split data
        train_df, val_df = train_test_split(
            df,
            test_size=0.2,
            random_state=42,
            stratify=df['broad_concept_indicator']
        )

        # Get metadata fields
        config_path = project_root / 'config' / 'config.json'
        with open(config_path, 'r') as f:
            config = json.load(f)

        data_loader = DataLoader(config)
        metadata_fields = data_loader.data_config.metadata_fields

        # Create output directory
        output_dir = project_root / 'outputs' / 'step1_results' / datetime.now().strftime('%Y%m%d_%H%M%S')
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save configuration
        with open(output_dir / 'config.json', 'w') as f:
            json.dump({
                'train_size': len(train_df),
                'val_size': len(val_df),
                'metadata_fields': metadata_fields,
                'timestamp': datetime.now().isoformat()
            }, f, indent=2)

        # Test all model types
        lr_results = test_logistic_regression_configs(train_df, val_df, metadata_fields, output_dir)
        rf_results = test_random_forest_configs(train_df, val_df, metadata_fields, output_dir)
        distilbert_results = test_distilbert_configs(train_df, val_df, metadata_fields, output_dir)

        # Save all results together
        all_results = {
            'logistic_regression': lr_results,
            'random_forest': rf_results,
            'distilbert': distilbert_results,
            'timestamp': datetime.now().isoformat()
        }
        with open(output_dir / 'all_model_results.json', 'w') as f:
            json.dump(all_results, f, indent=2)

        # Print summary
        logger.info("\n" + "="*60)
        logger.info("STEP 1 MODEL COMPARISON SUMMARY")
        logger.info("="*60)

        for model_type, results in all_results.items():
            if model_type in ['logistic_regression', 'random_forest', 'distilbert']:
                logger.info(f"\n{model_type.upper()}:")
                for result in results:
                    if 'error' not in result:
                        logger.info(f"  {result['model']}: Micro F1 = {result.get('micro_f1', 0):.4f}, "
                                   f"Macro F1 = {result.get('macro_f1', 0):.4f}")
                    else:
                        logger.info(f"  {result['model']}: ERROR - {result['error']}")

        logger.info("\n[OK] All Step 1 model tests completed successfully!")

    except Exception as e:
        logger.error(f"Fatal error in Step 1 testing: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

#! <%GTREE 3 execute main test%>
if __name__ == "__main__":
    main()
#============================   End Of File   ================================