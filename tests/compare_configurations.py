#<%REGION File header%>
#=============================================================================
# File      : <name>.py
# Author    : Gideon Kruseman (info@gkruseman.nl) [lead-developer]
# Version   : 1.0
# Date      : 5/19/2026 1:37:25 PM
# Changed   :
# Changed by:
# Remarks   :
"""
#! <%GTREE 0 base documentation%>
#! <%GTREE 0.1 purpose%>
<brief description of the purpose of the code file>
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
import pandas as pd
import numpy as np
import json
from datetime import datetime
import torch

# <%GTREE 1.2 Setup Python path%>
from pathlib import Path
import sys
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

#! <%GTREE 1.3 import local components%>
from src.data_processing.data_loader import DataLoader
from src.models.model_configurations import get_feature_configurations, get_model_configurations
from src.models.configuration_tester import ConfigurationTester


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
#! <%GTREE 2.1 main method%>
def main():
    try:
        # Load data
        config_path = project_root / 'config' / 'config.json'
        with open(config_path, 'r') as f:
            config = json.load(f)

        data_loader = DataLoader(config)
        df = data_loader.load_training_data()
        df = df[df['broad_concept_indicator'].notna()]

        # Get metadata fields
        metadata_fields = config['data_config']['metadata_fields']

        # Create output directory
        output_dir = project_root / 'outputs' / 'configuration_comparison' / datetime.now().strftime('%Y%m%d_%H%M%S')
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save configuration
        with open(output_dir / 'config.json', 'w') as f:
            json.dump({
                'n_samples': len(df),
                'n_classes': df['broad_concept_indicator'].nunique(),
                'metadata_fields': metadata_fields,
                'timestamp': datetime.now().isoformat()
            }, f, indent=2)

        # Get configurations
        feature_configs = get_feature_configurations()
        model_configs = get_model_configurations()

        # Define split and weighting strategies
        split_strategies = ['stratified', 'unstratified']
        weighting_strategies = ['none', 'balanced']

        # Run tests
        tester = ConfigurationTester(
            data=df,
            metadata_fields=metadata_fields,
            output_dir=output_dir
        )

        logger.info("Starting configuration comparison...")
        results = tester.run_all_tests(
            feature_configs=feature_configs,
            model_configs=model_configs,
            split_strategies=split_strategies,
            weighting_strategies=weighting_strategies,
            save_models=True  # Save all models for later analysis
        )

        # Save results
        with open(output_dir / 'all_results.json', 'w') as f:
            json.dump(results, f, indent=2)

        # Get best configurations
        best_configs = tester.get_best_configurations(n=10)
        with open(output_dir / 'best_configurations.json', 'w') as f:
            json.dump(best_configs, f, indent=2)

        # Get feature impact analysis
        feature_impact = tester.get_feature_impact()
        feature_impact.to_csv(output_dir / 'feature_impact.csv')

        logger.info("Configuration comparison completed successfully!")
        logger.info(f"Results saved to: {output_dir}")
        logger.info(f"Best configuration: {best_configs[0]['feature_config']}_{best_configs[0]['model_config']} "
                    f"with Micro F1: {best_configs[0]['micro_f1']:.4f}")

        return output_dir

    except Exception as e:
        logger.error(f"Fatal error in configuration comparison: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()

#============================   End Of File   ================================