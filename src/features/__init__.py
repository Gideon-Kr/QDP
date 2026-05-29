"""
Feature engineering modules.
"""
# Import base classes
from .base import BaseFeatureEngineer, BaseTextFeatureEngineer

# Text feature engineers (imported here for convenience)
from .text.tfidf_features import TfidfFeatureEngineer
from .text.char_ngram import CharNgramFeatureEngineer
try:
    from .text.word_ngram import WordNgramFeatureEngineer
except ImportError:
    WordNgramFeatureEngineer = None

# Metadata feature engineers
from .metadata.onehot import OneHotFeatureEngineer
from .metadata.frequency import FrequencyFeatureEngineer
from .metadata.target_encoding import TargetFeatureEngineer

__all__ = [
    'BaseFeatureEngineer', 'BaseTextFeatureEngineer',
    'TfidfFeatureEngineer', 'CharNgramFeatureEngineer', 'WordNgramFeatureEngineer',
    'OneHotFeatureEngineer', 'FrequencyFeatureEngineer', 'TargetFeatureEngineer'
]
