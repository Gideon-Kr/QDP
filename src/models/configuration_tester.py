#<%REGION File header%>
#=============================================================================
# File      : configuration_tester.py
# Author    : Gideon Kruseman (info@gkruseman.nl) [lead-developer]
# Version   : 1.0
# Date      : 5/25/2026 1:37:25 PM
# Changed   :
# Changed by:
# Remarks   :
"""
#! <%GTREE 0 base documentation%>
#! <%GTREE 0.1 purpose%>
Class for systematically testing feature + model configurations.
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
from typing import List, Dict, Any, Optional, Tuple, Union
import pandas as pd
import numpy as np
import json
from datetime import datetime
from sklearn.metrics import f1_score, classification_report
from sklearn.preprocessing import MultiLabelBinarizer
import matplotlib.pyplot as plt
import seaborn as sns


# <%GTREE 1.2 Setup Python path%>
from pathlib import Path
import sys
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

#! <%GTREE 1.3 import local components%>
from src.features.feature_pipeline import FeaturePipeline
from src.models.classical_ml.model_factory import ModelFactory
from src.models.neural.distilbert import DistilBertModel
from src.data_processing.data_splitter import DataSplitter
from src.models.class_weighting import ClassWeightManager

#! <%GTREE 1.4 set-up logging%>
import logging
logger = logging.getLogger(__name__)


#! <%GTREE 2 classes%>
class ConfigurationTester:
    """Class for systematically testing feature + model configurations."""

    def __init__(
        self,
        data: pd.DataFrame,
        metadata_fields: List[str],
        output_dir: Union[str, Path] = 'outputs/configuration_comparison',
        label_field: str = 'broad_concept_indicator'
    ):
        self.data = data
        self.metadata_fields = metadata_fields
        self.label_field = label_field
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results = []
        self.mlb = MultiLabelBinarizer()

        # Initialize metrics tracking
        self.metrics_history = []

    def prepare_data(
        self,
        split_strategy: str = 'stratified',
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
        """Prepare data with the specified splitting strategy."""
        # Prepare labels
        y = self.mlb.fit_transform(
            self.data[self.label_field].apply(
                lambda x: [x] if pd.notna(x) and x else []
            )
        )

        # Split data
        splitter = DataSplitter.get_split_strategies()[split_strategy]
        if split_strategy == 'group':
            # For group splitting, we need groups
            groups = self.data['source']  # or another grouping column
            X_train, X_val, y_train, y_val = splitter(
                self.data, y, test_size=test_size, random_state=random_state, groups=groups
            )
        else:
            X_train, X_val, y_train, y_val = splitter(
                self.data, y, test_size=test_size, random_state=random_state
            )

        return X_train, X_val, y_train, y_val

    def test_configuration(
        self,
        feature_config: Dict[str, Any],
        model_config: Dict[str, Any],
        split_strategy: str = 'stratified',
        weighting_strategy: str = 'balanced',
        save_models: bool = False
    ) -> Dict[str, Any]:
        """Test a specific feature + model configuration."""
        try:
            # Prepare data
            X_train, X_val, y_train, y_val = self.prepare_data(split_strategy=split_strategy)

            # Create feature pipeline
            feature_engineers = feature_config['text'] + feature_config['metadata']
            feature_pipeline = FeaturePipeline(feature_engineers)

            # Transform data
            X_train_feats = feature_pipeline.fit_transform(X_train)
            X_val_feats = feature_pipeline.transform(X_val)

            # Track feature count
            n_features = X_train_feats.shape[1]

            # Create model
            model_type = model_config['model_type']
            model_params = model_config.get('params', {})

            if model_type in ['logistic_regression', 'random_forest']:
                # Apply class weighting
                model = ModelFactory.create_model(
                    model_type,
                    config=model_params
                )
                if weighting_strategy != 'none':
                    model = ClassWeightManager.create_weighted_model(
                        model.model, weighting_strategy, y_train
                    )
            elif model_type == 'distilbert':
                # For DistilBERT, weighting is handled differently
                model = DistilBertModel(
                    text_field='text_fragment',
                    context_field='context_text',
                    metadata_fields=self.metadata_fields,
                    label_field=self.label_field,
                    **model_params
                )
            else:
                raise ValueError(f"Unknown model type: {model_type}")

            # Train model
            if model_type == 'distilbert':
                model.train(X_train)
                y_pred = model.predict(X_val)
            else:
                model.train(X_train_feats, y_train)
                y_pred = model.predict(X_val_feats)

            # Calculate metrics
            metrics = {
                'feature_config': feature_config['name'],
                'model_config': model_config['name'],
                'model_type': model_type,
                'split_strategy': split_strategy,
                'weighting_strategy': weighting_strategy,
                'n_features': n_features,
                'micro_f1': float(f1_score(y_val, y_pred, average='micro', zero_division=0)),
                'macro_f1': float(f1_score(y_val, y_pred, average='macro', zero_division=0)),
                'weighted_f1': float(f1_score(y_val, y_pred, average='weighted', zero_division=0)),
                'classification_report': classification_report(y_val, y_pred, zero_division=0),
                'timestamp': datetime.now().isoformat(),
                'error': None
            }

            # Save model if requested
            if save_models:
                model_dir = self.output_dir / f"{feature_config['name']}_{model_config['name']}_{split_strategy}_{weighting_strategy}"
                model_dir.mkdir(parents=True, exist_ok=True)
                model.save(model_dir)
                feature_pipeline.save(model_dir / 'feature_pipeline')
                metrics['model_dir'] = str(model_dir)

            # Save metrics
            self.metrics_history.append(metrics)
            logger.info(
                f"? {feature_config['name']}_{model_config['name']} - "
                f"Micro F1: {metrics['micro_f1']:.4f}, "
                f"Macro F1: {metrics['macro_f1']:.4f}, "
                f"Features: {n_features}"
            )

            return metrics

        except Exception as e:
            logger.error(f"? Failed: {feature_config['name']}_{model_config['name']} - {str(e)}")
            return {
                'feature_config': feature_config['name'],
                'model_config': model_config['name'],
                'model_type': model_type,
                'split_strategy': split_strategy,
                'weighting_strategy': weighting_strategy,
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }

    def run_all_tests(
        self,
        feature_configs: Dict[str, Dict[str, Any]],
        model_configs: Dict[str, Dict[str, Any]],
        split_strategies: List[str] = ['stratified', 'unstratified'],
        weighting_strategies: List[str] = ['none', 'balanced'],
        save_models: bool = False
    ) -> List[Dict[str, Any]]:
        """Run all combinations of configurations."""
        self.results = []
        total_tests = (len(feature_configs) * len(model_configs) *
                      len(split_strategies) * len(weighting_strategies))
        current_test = 0

        for feature_name, feature_config in feature_configs.items():
            feature_config['name'] = feature_name
            for model_name, model_config in model_configs.items():
                model_config['name'] = model_name
                for split_strategy in split_strategies:
                    for weighting_strategy in weighting_strategies:
                        current_test += 1
                        logger.info(
                            f"[{current_test}/{total_tests}] Testing: "
                            f"{feature_name}_{model_name} - "
                            f"Split: {split_strategy}, "
                            f"Weighting: {weighting_strategy}"
                        )

                        result = self.test_configuration(
                            feature_config, model_config,
                            split_strategy=split_strategy,
                            weighting_strategy=weighting_strategy,
                            save_models=save_models
                        )
                        self.results.append(result)

                        # Save partial results
                        with open(self.output_dir / 'partial_results.json', 'w') as f:
                            json.dump(self.results, f, indent=2)

        # Save final results
        with open(self.output_dir / 'all_results.json', 'w') as f:
            json.dump(self.results, f, indent=2)

        # Generate visualizations
        self.generate_visualizations()

        return self.results

    def generate_visualizations(self):
        """Generate comparison visualizations."""
        # Filter successful runs
        successful = [r for r in self.results if r.get('micro_f1') is not None]

        if not successful:
            logger.warning("No successful results to visualize")
            return

        # 1. Feature vs Model Heatmap
        self._plot_heatmap(successful, 'feature_config', 'model_config', 'micro_f1')

        # 2. Split Strategy Comparison
        self._plot_split_comparison(successful)

        # 3. Weighting Strategy Comparison
        self._plot_weighting_comparison(successful)

        # 4. Feature Count vs Performance
        self._plot_feature_count_vs_performance(successful)

        # 5. Model Type Comparison
        self._plot_model_type_comparison(successful)

    def _plot_heatmap(self, data, x_col, y_col, value_col):
        """Plot a heatmap of configurations."""
        pivot = pd.DataFrame(data).pivot_table(
            index=y_col,
            columns=x_col,
            values=value_col
        )

        plt.figure(figsize=(12, 8))
        sns.heatmap(pivot, annot=True, fmt=".3f", cmap="YlGnBu", cbar_kws={'label': value_col})
        plt.title(f"{value_col.replace('_', ' ').title()} by Configuration")
        plt.tight_layout()
        plt.savefig(self.output_dir / f"{value_col}_heatmap.png", dpi=300)
        plt.close()

    def _plot_split_comparison(self, data):
        """Plot comparison of split strategies."""
        df = pd.DataFrame(data)
        plt.figure(figsize=(10, 6))
        sns.boxplot(
            data=df,
            x='split_strategy',
            y='micro_f1',
            hue='model_type'
        )
        plt.title("Micro F1 by Split Strategy and Model Type")
        plt.ylim(0, 1)
        plt.tight_layout()
        plt.savefig(self.output_dir / 'split_strategy_comparison.png', dpi=300)
        plt.close()

    def _plot_weighting_comparison(self, data):
        """Plot comparison of weighting strategies."""
        df = pd.DataFrame(data)
        plt.figure(figsize=(10, 6))
        sns.boxplot(
            data=df,
            x='weighting_strategy',
            y='micro_f1',
            hue='model_type'
        )
        plt.title("Micro F1 by Weighting Strategy and Model Type")
        plt.ylim(0, 1)
        plt.tight_layout()
        plt.savefig(self.output_dir / 'weighting_strategy_comparison.png', dpi=300)
        plt.close()

    def _plot_feature_count_vs_performance(self, data):
        """Plot feature count vs performance."""
        df = pd.DataFrame(data)
        plt.figure(figsize=(10, 6))
        sns.scatterplot(
            data=df,
            x='n_features',
            y='micro_f1',
            hue='model_type',
            style='feature_config',
            size='macro_f1',
            sizes=(20, 200)
        )
        plt.title("Feature Count vs Micro F1 Score")
        plt.xlabel("Number of Features")
        plt.ylabel("Micro F1 Score")
        plt.tight_layout()
        plt.savefig(self.output_dir / 'feature_count_vs_performance.png', dpi=300)
        plt.close()

    def _plot_model_type_comparison(self, data):
        """Plot comparison of model types."""
        df = pd.DataFrame(data)
        plt.figure(figsize=(10, 6))
        sns.boxplot(
            data=df,
            x='model_type',
            y='micro_f1'
        )
        plt.title("Micro F1 by Model Type")
        plt.ylim(0, 1)
        plt.tight_layout()
        plt.savefig(self.output_dir / 'model_type_comparison.png', dpi=300)
        plt.close()

    def get_best_configurations(self, n: int = 5) -> List[Dict[str, Any]]:
        """Get the top N configurations by micro F1 score."""
        successful = [r for r in self.results if r.get('micro_f1') is not None]
        return sorted(successful, key=lambda x: x['micro_f1'], reverse=True)[:n]

    def get_feature_impact(self) -> pd.DataFrame:
        """Analyze the impact of different feature configurations."""
        df = pd.DataFrame(self.results)
        successful = df[df['micro_f1'].notna()]
        return successful.groupby('feature_config').agg({
            'micro_f1': ['mean', 'std', 'min', 'max'],
            'macro_f1': ['mean', 'std', 'min', 'max'],
            'n_features': 'mean'
        }).round(4)
        
#============================   End Of File   ================================