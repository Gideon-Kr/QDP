"""
Text feature engineering modules.
"""
# Import the base class from the text module
from .base import BaseTextFeatureEngineer

# Import specific feature engineers

from .word_ngram import WordNgramFeatureEngineer
from .tfidf_features import TfidfFeatureEngineer
from .char_ngram import CharNgramFeatureEngineer
from .embedding_features import EmbeddingFeatureEngineer


__all__ = ['BaseTextFeatureEngineer', 'TfidfFeatureEngineer', 'CharNgramFeatureEngineer', 'WordNgramFeatureEngineer']

