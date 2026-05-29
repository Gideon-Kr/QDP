import sys
from pathlib import Path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
from src.models.neural.distilbert import DistilBertModel
import pandas as pd

train_data = pd.DataFrame({
    'text_fragment': ['Sample text 1', 'Sample text 2'],
    'context_text': ['Context 1', 'Context 2'],
    'category': ['A', 'B'],
    'broad_concept_indicator': [['label1'], ['label2']]
})

model = DistilBertModel(
    text_field='text_fragment',
    context_field='context_text',
    metadata_fields=['category'],
    label_field='broad_concept_indicator',
    model_name='distilbert-base-uncased',
    max_length=128,
    batch_size=2,
    epochs=1
)

print(f'Model device: {model.device}')
print('\u2705 DistilBERT device initialization works')