# test_logistic_regression.py
import sys
from pathlib import Path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
from src.models.classical_ml.model_factory import ModelFactory
from sklearn.datasets import make_multilabel_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
import numpy as np

X, y = make_multilabel_classification(n_samples=100, n_classes=5, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2)

model = ModelFactory.create_model('logistic_regression')
model.train(X_train, y_train)
y_pred = model.predict(X_val)

from sklearn.metrics import f1_score
print(f'Micro F1: {f1_score(y_val, y_pred, average="micro"):.4f}')
print(f'\u2705 Logistic Regression works')