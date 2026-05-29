#<%REGION File header%>
#=============================================================================
# File      : reporter.py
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
from pathlib import Path
from typing import Dict, Any, Optional
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


#! <%GTREE 2 classes%>
class ComparisonReporter:
    """Generates comparison reports for model evaluation."""

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.reports = {}

    def add_report(self, model_name: str, metrics: Dict[str, Any]) -> None:
        """Add a model's metrics to the comparison."""
        self.reports[model_name] = metrics

    def generate_comparison_report(self) -> Dict[str, Any]:
        """Generate a consolidated comparison report."""
        comparison = {}

        for model_name, metrics in self.reports.items():
            comparison[model_name] = {
                'micro_f1': metrics['micro_f1'],
                'macro_f1': metrics['macro_f1'],
                'weighted_f1': metrics['weighted_f1'],
                'per_class_f1': metrics.get('per_class_f1', {})
            }

        return comparison

    def save_report(self, filename: str = 'comparison_report.json') -> None:
        """Save the comparison report to a JSON file."""
        report = self.generate_comparison_report()
        with open(self.output_dir / filename, 'w') as f:
            json.dump(report, f, indent=4)

    def generate_plots(self) -> None:
        """Generate comparison plots."""
        report = self.generate_comparison_report()

        # Micro F1 comparison
        micro_f1_data = {
            model: metrics['micro_f1']
            for model, metrics in report.items()
        }
        self._plot_metric_comparison(micro_f1_data, 'Micro F1 Score')

        # Macro F1 comparison
        macro_f1_data = {
            model: metrics['macro_f1']
            for model, metrics in report.items()
        }
        self._plot_metric_comparison(macro_f1_data, 'Macro F1 Score')

        # Per-class F1 heatmap (for first model)
        first_model = next(iter(report.values()))
        if 'per_class_f1' in first_model and first_model['per_class_f1']:
            self._plot_per_class_f1(report)

    def _plot_metric_comparison(self, data: Dict[str, float], title: str) -> None:
        """Plot a bar chart comparing a single metric across models."""
        plt.figure(figsize=(10, 6))
        sns.barplot(x=list(data.keys()), y=list(data.values()))
        plt.title(title)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(self.output_dir / f'{title.replace(" ", "_")}.png')
        plt.close()

    def _plot_per_class_f1(self, report: Dict[str, Any]) -> None:
        """Plot a heatmap of per-class F1 scores."""
        # Get all class names (from first model)
        first_model = next(iter(report.values()))
        class_names = list(first_model['per_class_f1'].keys())

        # Create a DataFrame for the heatmap
        df = pd.DataFrame({
            model: metrics['per_class_f1']
            for model, metrics in report.items()
        }).reindex(class_names)

        plt.figure(figsize=(12, 8))
        sns.heatmap(df, annot=True, fmt=".2f", cmap="YlGnBu")
        plt.title('Per-Class F1 Scores')
        plt.tight_layout()
        plt.savefig(self.output_dir / 'per_class_f1_heatmap.png')
        plt.close()

#============================   End Of File   ================================