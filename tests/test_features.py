# tests/test_features.py
import pandas as pd
from pathlib import Path
import sys
import io

# Fix Windows console encoding FIRST
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

# Import feature engineers
from src.features.text.tfidf_features import TfidfFeatureEngineer
from src.features.text.char_ngram import CharNgramFeatureEngineer
from src.features.metadata.onehot import OneHotFeatureEngineer
from src.features.feature_pipeline import FeaturePipeline

#set-up logging
import logging
from config.logging import setup_logging
setup_logging(log_file='outputs/logs/train_step2.log')
logger = logging.getLogger(__name__)

# Create sample data
data = pd.DataFrame({
    'text_fragment': ['This is a test', 'Another example', 'More text here'],
    'context_text': ['Context 1', 'Context 2', 'Context 3'],
    'category': ['A', 'B', 'A'],
    'value': [1, 2, 3]
})

# Test individual feature engineers
logger.info("Testing TF-IDF Feature Engineer...")
tfidf_fe = TfidfFeatureEngineer(text_fields=['text_fragment'], max_features=10)
X_tfidf = tfidf_fe.fit_transform(data)
logger.info(f"TF-IDF features shape: {X_tfidf.shape}")
logger.info(f"TF-IDF feature names: {tfidf_fe.get_feature_names()}")

logger.info("\nTesting Character N-gram Feature Engineer...")
char_fe = CharNgramFeatureEngineer(text_fields=['text_fragment'], ngram_range=(2,3), max_features=10)
X_char = char_fe.fit_transform(data)
logger.info(f"Char n-gram features shape: {X_char.shape}")
logger.info(f"Char n-gram feature names: {char_fe.get_feature_names()}")

logger.info("\nTesting One-Hot Feature Engineer...")
onehot_fe = OneHotFeatureEngineer(metadata_fields=['category'])
X_onehot = onehot_fe.fit_transform(data)
logger.info(f"One-hot features shape: {X_onehot.shape}")
logger.info(f"One-hot feature names: {onehot_fe.get_feature_names()}")

# Test feature pipeline
logger.info("\nTesting Feature Pipeline...")
pipeline = FeaturePipeline([tfidf_fe, char_fe, onehot_fe])
X_combined = pipeline.fit_transform(data)
logger.info(f"Combined features shape: {X_combined.shape}")
logger.info(f"Total features: {X_combined.shape[1]}")

# Print all feature names with indices
logger.info("\nAll feature names:")
for i, name in enumerate(pipeline.get_feature_names()):
    logger.info(f"  {i:2d}: {name}")

# Check for duplicate feature names
feature_names = pipeline.get_feature_names()
if len(feature_names) != len(set(feature_names)):
    duplicates = [name for name in set(feature_names) if feature_names.count(name) > 1]
    logger.warning(f"Duplicate feature names found: {duplicates}")
else:
    logger.info("[OK] All feature names are unique")

logger.info("\n[OK] All tests completed successfully!")