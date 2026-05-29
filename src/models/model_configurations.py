#<%REGION File header%>
#=============================================================================
# File      : model_configurations.py
# Author    : Gideon Kruseman (info@gkruseman.nl) [lead-developer]
# Version   : 1.0
# Date      : 5/25/2026 22:37:25 PM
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
from typing import Dict, Any, List
import numpy as np

# <%GTREE 1.2 Setup Python path%>
from pathlib import Path
import sys
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

#! <%GTREE 1.3 import local components%>


#! <%GTREE 1.4 set-up logging%>
import logging
logger = logging.getLogger(__name__)


#! <%GTREE 2 methods%>
def get_feature_configurations() -> Dict[str, Dict[str, Any]]:
    """Get all feature configurations to test."""
    from ..features.text.tfidf_features import TfidfFeatureEngineer
    from ..features.text.char_ngram import CharNgramFeatureEngineer
    from ..features.text.embedding_features import EmbeddingFeatureEngineer
    from ..features.metadata.onehot import OneHotFeatureEngineer
    from ..features.metadata.frequency import FrequencyFeatureEngineer
    from ..features.metadata.target_encoding import TargetFeatureEngineer

    return {
        # Baseline: Word-level TF-IDF only
        'baseline': {
            'text': [
                TfidfFeatureEngineer(
                    text_fields=['text_fragment', 'context_text'],
                    max_features=5000,
                    stop_words='english',
                    analyzer='word',
                    ngram_range=(1, 2)
                )
            ],
            'metadata': [
                OneHotFeatureEngineer(metadata_fields=['category', 'source'])
            ]
        },

        # Character n-grams only
        'char_ngrams': {
            'text': [
                TfidfFeatureEngineer(
                    text_fields=['text_fragment', 'context_text'],
                    max_features=5000,
                    analyzer='char_wb',
                    ngram_range=(3, 6)
                )
            ],
            'metadata': [
                OneHotFeatureEngineer(metadata_fields=['category', 'source'])
            ]
        },

        # Word + Character n-grams
        'word_char': {
            'text': [
                TfidfFeatureEngineer(
                    text_fields=['text_fragment', 'context_text'],
                    max_features=5000,
                    stop_words='english',
                    analyzer='word',
                    ngram_range=(1, 2)
                ),
                CharNgramFeatureEngineer(
                    text_fields=['text_fragment'],
                    ngram_range=(3, 6),
                    max_features=3000
                )
            ],
            'metadata': [
                OneHotFeatureEngineer(metadata_fields=['category', 'source'])
            ]
        },

        # With sentence embeddings
        'embeddings': {
            'text': [
                TfidfFeatureEngineer(
                    text_fields=['text_fragment', 'context_text'],
                    max_features=5000,
                    stop_words='english'
                ),
                EmbeddingFeatureEngineer(
                    text_fields=['text_fragment'],
                    model_name='all-MiniLM-L6-v2',
                    pooling='mean'
                )
            ],
            'metadata': [
                OneHotFeatureEngineer(metadata_fields=['category', 'source'])
            ]
        },

        # All text features
        'all_text': {
            'text': [
                TfidfFeatureEngineer(
                    text_fields=['text_fragment', 'context_text'],
                    max_features=5000,
                    stop_words='english',
                    analyzer='word',
                    ngram_range=(1, 2)
                ),
                CharNgramFeatureEngineer(
                    text_fields=['text_fragment'],
                    ngram_range=(3, 6),
                    max_features=3000
                ),
                EmbeddingFeatureEngineer(
                    text_fields=['text_fragment'],
                    model_name='all-MiniLM-L6-v2',
                    pooling='mean'
                )
            ],
            'metadata': [
                OneHotFeatureEngineer(metadata_fields=['category', 'source'])
            ]
        },

        # All features + advanced metadata
        'all_features': {
            'text': [
                TfidfFeatureEngineer(
                    text_fields=['text_fragment', 'context_text'],
                    max_features=5000,
                    stop_words='english',
                    analyzer='word',
                    ngram_range=(1, 2)
                ),
                CharNgramFeatureEngineer(
                    text_fields=['text_fragment'],
                    ngram_range=(3, 6),
                    max_features=3000
                )
            ],
            'metadata': [
                OneHotFeatureEngineer(metadata_fields=['category', 'source']),
                FrequencyFeatureEngineer(metadata_fields=['category']),
                TargetFeatureEngineer(
                    metadata_fields=['category'],
                    target_field='broad_concept_indicator'
                )
            ]
        },

        # Lightweight for fast testing
        'lightweight': {
            'text': [
                TfidfFeatureEngineer(
                    text_fields=['text_fragment'],
                    max_features=2000,
                    stop_words='english'
                )
            ],
            'metadata': [
                OneHotFeatureEngineer(metadata_fields=['category'])
            ]
        }
    }

def get_model_configurations() -> Dict[str, Dict[str, Any]]:
    """Get all model configurations to test."""
    return {
        # Logistic Regression configurations
        'logistic_regression': {
            'default': {
                'model_type': 'logistic_regression',
                'params': {
                    'C': 1.0,
                    'solver': 'lbfgs',
                    'max_iter': 2000,
                    'random_state': 42
                }
            },
            'strong_reg': {
                'model_type': 'logistic_regression',
                'params': {
                    'C': 0.1,
                    'solver': 'lbfgs',
                    'max_iter': 2000,
                    'random_state': 42
                }
            },
            'weak_reg': {
                'model_type': 'logistic_regression',
                'params': {
                    'C': 10.0,
                    'solver': 'lbfgs',
                    'max_iter': 2000,
                    'random_state': 42
                }
            },
            'liblinear': {
                'model_type': 'logistic_regression',
                'params': {
                    'solver': 'liblinear',
                    'max_iter': 2000,
                    'random_state': 42
                }
            }
        },

        # Random Forest configurations
        'random_forest': {
            'default': {
                'model_type': 'random_forest',
                'params': {
                    'n_estimators': 100,
                    'max_depth': None,
                    'random_state': 42,
                    'n_jobs': -1
                }
            },
            'deep': {
                'model_type': 'random_forest',
                'params': {
                    'n_estimators': 200,
                    'max_depth': 20,
                    'random_state': 42,
                    'n_jobs': -1
                }
            },
            'shallow': {
                'model_type': 'random_forest',
                'params': {
                    'n_estimators': 200,
                    'max_depth': 5,
                    'random_state': 42,
                    'n_jobs': -1
                }
            },
            'balanced': {
                'model_type': 'random_forest',
                'params': {
                    'n_estimators': 200,
                    'class_weight': 'balanced',
                    'max_depth': 10,
                    'random_state': 42,
                    'n_jobs': -1
                }
            }
        },

        # DistilBERT configurations
        'distilbert': {
            'default': {
                'model_type': 'distilbert',
                'params': {
                    'model_name': 'distilbert-base-uncased',
                    'max_length': 128,
                    'batch_size': 16,
                    'epochs': 3,
                    'learning_rate': 2e-5
                }
            },
            'small_batch': {
                'model_type': 'distilbert',
                'params': {
                    'model_name': 'distilbert-base-uncased',
                    'max_length': 128,
                    'batch_size': 8,
                    'epochs': 3,
                    'learning_rate': 2e-5
                }
            },
            'large_batch': {
                'model_type': 'distilbert',
                'params': {
                    'model_name': 'distilbert-base-uncased',
                    'max_length': 128,
                    'batch_size': 32,
                    'epochs': 3,
                    'learning_rate': 2e-5
                }
            }
        },

        # NEW MODELS TO ADD:

        # XGBoost
        'xgboost': {
            'default': {
                'model_type': 'xgboost',
                'params': {
                    'n_estimators': 100,
                    'max_depth': 6,
                    'learning_rate': 0.1,
                    'subsample': 0.8,
                    'colsample_bytree': 0.8,
                    'random_state': 42,
                    'scale_pos_weight': 1  # Will be adjusted by class weights
                }
            },
            'tuned': {
                'model_type': 'xgboost',
                'params': {
                    'n_estimators': 200,
                    'max_depth': 8,
                    'learning_rate': 0.05,
                    'subsample': 0.9,
                    'colsample_bytree': 0.9,
                    'random_state': 42,
                    'scale_pos_weight': 1
                }
            }
        },

        # LightGBM
        'lightgbm': {
            'default': {
                'model_type': 'lightgbm',
                'params': {
                    'n_estimators': 100,
                    'max_depth': -1,
                    'learning_rate': 0.1,
                    'num_leaves': 31,
                    'random_state': 42,
                    'class_weight': None
                }
            },
            'tuned': {
                'model_type': 'lightgbm',
                'params': {
                    'n_estimators': 200,
                    'max_depth': -1,
                    'learning_rate': 0.05,
                    'num_leaves': 63,
                    'min_child_samples': 20,
                    'random_state': 42
                }
            }
        },

        # SVM
        'svm': {
            'linear': {
                'model_type': 'svm',
                'params': {
                    'C': 1.0,
                    'kernel': 'linear',
                    'class_weight': 'balanced',
                    'random_state': 42
                }
            },
            'rbf': {
                'model_type': 'svm',
                'params': {
                    'C': 1.0,
                    'kernel': 'rbf',
                    'gamma': 'scale',
                    'class_weight': 'balanced',
                    'random_state': 42
                }
            }
        },

        # CatBoost (great for categorical features)
        'catboost': {
            'default': {
                'model_type': 'catboost',
                'params': {
                    'iterations': 100,
                    'depth': 6,
                    'learning_rate': 0.1,
                    'random_state': 42,
                    'verbose': 0
                }
            },
            'tuned': {
                'model_type': 'catboost',
                'params': {
                    'iterations': 200,
                    'depth': 8,
                    'learning_rate': 0.05,
                    'random_state': 42,
                    'verbose': 0
                }
            }
        },

        # Ensemble: Voting Classifier
        'voting_ensemble': {
            'lr_rf': {
                'model_type': 'voting',
                'params': {
                    'estimators': [
                        ('lr', 'logistic_regression', {'C': 1.0, 'solver': 'lbfgs', 'max_iter': 2000}),
                        ('rf', 'random_forest', {'n_estimators': 100, 'random_state': 42})
                    ],
                    'voting': 'soft'
                }
            },
            'all_three': {
                'model_type': 'voting',
                'params': {
                    'estimators': [
                        ('lr', 'logistic_regression', {'C': 1.0, 'solver': 'lbfgs', 'max_iter': 2000}),
                        ('rf', 'random_forest', {'n_estimators': 100, 'random_state': 42}),
                        ('svm', 'svm', {'C': 1.0, 'kernel': 'linear'})
                    ],
                    'voting': 'soft'
                }
            }
        }
    }
    
#============================   End Of File   ================================