#<%REGION File header%>
#=============================================================================
# File      : distilbert.py
# Author    : Gideon Kruseman (info@gkruseman.nl) [lead-developer]
# Version   : 1.0
# Date      : 5/19/2026 1:37:25 PM
# Changed   :
# Changed by:
# Remarks   :
"""
#! <%GTREE 0 base documentation%>
#! <%GTREE 0.1 purpose%>
DistilBERT model for multi-label text classification with metadata support.
This implementation supports:
- Text + context concatenation
- Optional metadata integration
- Multi-label classification
- Model saving/loading with all components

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
from typing import Dict, Any, List, Optional, Tuple, Union
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
import transformers
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    DistilBertConfig,
    get_linear_schedule_with_warmup
)
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import f1_score, classification_report
from tqdm import tqdm


# <%GTREE 1.2 Setup Python path%>
from pathlib import Path
import sys
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

#! <%GTREE 1.3 import local components%>
from src.features.feature_pipeline import FeaturePipeline


#! <%GTREE 1.4 set-up logging%>
import logging
logger = logging.getLogger(__name__)

#! <%GTREE 1.5 checks%>
logger.info(f"PyTorch version: {torch.__version__}")
logger.info(f"AdamW available: {AdamW is not None}")
logger.info(f"Transformers version: {transformers.__version__}")

#! <%GTREE 2 classes%>
#! <%GTREE 2.1 DistelBert Dataset class%>
class DistilBertDataset(Dataset):
    """
    PyTorch Dataset for DistilBERT with optional metadata.
    """

    def __init__(self, texts: List[str], labels: List[List[str]], metadata: Optional[np.ndarray] = None):
        """
        Initialize the dataset.

        Args:
            texts: List of text strings
            labels: List of label lists (for multi-label)
            metadata: Optional array of metadata features
        """
        self.texts = texts
        self.labels = labels
        self.metadata = metadata

    def __len__(self):
            return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]

        # Convert label to tensor if it's a list
        if isinstance(label, list):
            label = torch.tensor(label, dtype=torch.float32)
        elif isinstance(label, np.ndarray):
            label = torch.from_numpy(label).float()

        item = {
            'text': text,
            'labels': label
        }

        if self.metadata is not None:
            item['metadata'] = torch.tensor(self.metadata[idx], dtype=torch.float32)

        return item

#! <%GTREE 2.2 DistelBert for multilabel with metadata class%>
class DistilBertForMultiLabelWithMetadata(torch.nn.Module):
    """
    DistilBERT model with metadata integration for multi-label classification.
    """

    def __init__(
        self, config: DistilBertConfig,
        metadata_dim: int = 0,
        device: str = None
    ):
        """
        Initialize the model.

        Args:
            config: DistilBERT configuration
            metadata_dim: Dimension of metadata features
            device: Device to use ('cuda' or 'cpu')
        """
        super().__init__()
        self.distilbert = DistilBertForSequenceClassification(config)
        self.metadata_dim = metadata_dim

        # Set device
        self.device = torch.device(device if device else ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.distilbert.to(self.device)

        if metadata_dim > 0:
            self.metadata_proj = torch.nn.Linear(metadata_dim, config.dim).to(self.device)
            self.dropout = torch.nn.Dropout(config.dropout)

        self.classifier = torch.nn.Linear(
            config.dim + (metadata_dim if metadata_dim > 0 else 0),
            config.num_labels
        ).to(self.device)

    def forward(self, input_ids, attention_mask, labels=None, metadata=None):
        # Get DistilBERT outputs
        outputs = self.distilbert.distilbert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        sequence_output = outputs[0]
        pooled_output = sequence_output[:, 0, :]  # (batch_size, dim)

        if metadata is not None and self.metadata_dim > 0:
            metadata_features = self.metadata_proj(metadata)
            metadata_features = self.dropout(metadata_features)
            combined_features = torch.cat([pooled_output, metadata_features], dim=1)
        else:
            combined_features = pooled_output

        logits = self.classifier(combined_features)

        loss = None
        if labels is not None:
            # Ensure labels are float tensor
            if isinstance(labels, list):
                labels = torch.tensor(labels, dtype=torch.float32).to(self.device)
            elif isinstance(labels, torch.Tensor):
                labels = labels.float().to(self.device)

            # Make sure labels are the right shape (batch_size, num_labels)
            if labels.dim() == 1:
                labels = labels.unsqueeze(1)

            loss_fct = torch.nn.BCEWithLogitsLoss()
            loss = loss_fct(logits, labels)

        return {
            'loss': loss,
            'logits': logits
        }

#! <%GTREE 2.3 DistelBert model class%>
class DistilBertModel:
    """
    High-level DistilBERT model wrapper for multi-label classification.
    Handles data preparation, training, evaluation, and saving.
    """

    def __init__(self,
                 text_field: str = 'text_fragment',
                 context_field: str = 'context_text',
                 metadata_fields: Optional[List[str]] = None,
                 label_field: str = 'broad_concept_indicator',
                 model_name: str = 'distilbert-base-uncased',
                 max_length: int = 128,
                 batch_size: int = 16,
                 learning_rate: float = 2e-5,
                 epochs: int = 3,
                 warmup_steps: int = 100,
                 device: Optional[str] = None):
        """
        Initialize the DistilBERT model.

        Args:
            text_field: Name of the text field in the DataFrame
            context_field: Name of the context field in the DataFrame
            metadata_fields: List of metadata field names
            label_field: Name of the label field
            model_name: Pretrained model name
            max_length: Maximum sequence length
            batch_size: Batch size for training
            learning_rate: Learning rate
            epochs: Number of training epochs
            warmup_steps: Number of warmup steps
            device: Device to use ('cuda' or 'cpu')
        """
        self.text_field = text_field
        self.context_field = context_field
        self.metadata_fields = metadata_fields or []
        self.label_field = label_field
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.warmup_steps = warmup_steps

        # Set device
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")

        # Initialize components
        self.tokenizer = None
        self.model = None
        self.mlb = None  # MultiLabelBinarizer
        self.metadata_dim = 0
        self.feature_pipeline = None
        self._trained = False

        # Store configuration
        self.config = {
            'text_field': text_field,
            'context_field': context_field,
            'metadata_fields': metadata_fields,
            'label_field': label_field,
            'model_name': model_name,
            'max_length': max_length,
            'batch_size': batch_size,
            'learning_rate': learning_rate,
            'epochs': epochs,
            'warmup_steps': warmup_steps,
            'device': self.device
        }

    def _combine_text(self, df: pd.DataFrame) -> List[str]:
        """Combine text and context fields."""
        texts = []
        for _, row in df.iterrows():
            text = row[self.text_field]
            context = row.get(self.context_field, '')
            combined = f"{text} [SEP] {context}" if context else text
            texts.append(combined)
        return texts

    def _prepare_metadata(self, df: pd.DataFrame) -> Optional[np.ndarray]:
        """Prepare metadata features if metadata_fields are specified."""
        if not self.metadata_fields:
            return None

        # Use a simple feature pipeline for metadata
        if not self.feature_pipeline:
            from src.features.metadata.onehot import OneHotFeatureEngineer
            self.feature_pipeline = FeaturePipeline([
                OneHotFeatureEngineer(metadata_fields=self.metadata_fields)
            ])
            # Fit the pipeline (we'll fit it later with actual data)

        try:
            return self.feature_pipeline.transform(df)
        except:
            logger.warning("Failed to prepare metadata features")
            return None

    def train(self, train_data: pd.DataFrame):
        """
        Train the DistilBERT model.

        Args:
            train_data: DataFrame containing training data
        """
        logger.info("Starting DistilBERT training...")

        # Prepare text
        texts = self._combine_text(train_data)

        # Prepare labels
        self.mlb = MultiLabelBinarizer()
        labels = self.mlb.fit_transform(train_data[self.label_field].apply(
            lambda x: [x] if pd.notna(x) and x else []
        ))
        num_labels = len(self.mlb.classes_)
        logger.info(f"Prepared {num_labels} labels: {self.mlb.classes_}")

        # Prepare metadata
        metadata = self._prepare_metadata(train_data)
        if metadata is not None:
            self.metadata_dim = metadata.shape[1]
            logger.info(f"Using {self.metadata_dim} metadata features")
            # Fit the feature pipeline if not already fitted
            if not hasattr(self.feature_pipeline, '_fitted') or not self.feature_pipeline._fitted:
                self.feature_pipeline.fit(train_data)
        else:
            self.metadata_dim = 0

        # Initialize tokenizer
        self.tokenizer = DistilBertTokenizer.from_pretrained(self.model_name)

        # Tokenize texts
        tokenized_inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

        # Create dataset
        dataset = DistilBertDataset(
            texts=texts,
            labels=labels.tolist(),
            metadata=metadata
        )

        # Create data loader
        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True
        )

        # Initialize model
        config = DistilBertConfig.from_pretrained(
            self.model_name,
            num_labels=num_labels,
            problem_type="multi_label_classification"
        )

        self.model = DistilBertForMultiLabelWithMetadata(
            config=config,
            metadata_dim=self.metadata_dim,
            device=str(self.device)
        ).to(self.device)

        # Set up optimizer and scheduler
        optimizer = AdamW(self.model.parameters(), lr=self.learning_rate)
        total_steps = len(dataloader) * self.epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=self.warmup_steps,
            num_training_steps=total_steps
        )

        # Training loop
        self.model.train()
        for epoch in range(self.epochs):
            total_loss = 0
            progress_bar = tqdm(dataloader, desc=f"Epoch {epoch + 1}")

            for batch in progress_bar:
                # Prepare batch
                batch_texts = batch['text']
                batch_labels = torch.tensor(batch['labels'], dtype=torch.float32).to(self.device)
                batch_metadata = batch.get('metadata')

                # Tokenize batch texts
                inputs = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt"
                ).to(self.device)

                # Forward pass
                outputs = self.model(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    labels=batch_labels,
                    metadata=batch_metadata.to(self.device) if batch_metadata is not None else None
                )

                loss = outputs['loss']
                total_loss += loss.item()

                # Backward pass
                loss.backward()
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                # Update progress bar
                progress_bar.set_postfix({'loss': loss.item()})

            avg_loss = total_loss / len(dataloader)
            logger.info(f"Epoch {epoch + 1} - Average loss: {avg_loss:.4f}")

        self._trained = True
        logger.info("? DistilBERT training completed")
        return self

    def evaluate(self, val_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Evaluate the model on validation data.

        Args:
            val_data: DataFrame containing validation data

        Returns:
            Dictionary of evaluation metrics
        """
        if not self._trained:
            raise RuntimeError("Model not trained. Call train() first.")

        logger.info("Evaluating DistilBERT model...")

        # Prepare text
        texts = self._combine_text(val_data)

        # Prepare labels
        labels = self.mlb.transform(val_data[self.label_field].apply(
            lambda x: [x] if pd.notna(x) and x else []
        ))

        # Prepare metadata
        metadata = self._prepare_metadata(val_data)

        # Tokenize texts
        tokenized_inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        ).to(self.device)

        # Create dataset
        dataset = DistilBertDataset(
            texts=texts,
            labels=labels.tolist(),
            metadata=metadata
        )

        # Create data loader
        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False
        )

        # Evaluation loop
        self.model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating"):
                # Prepare batch
                batch_texts = batch['text']
                batch_labels = torch.tensor(batch['labels'], dtype=torch.float32).to(self.device)
                batch_metadata = batch.get('metadata')

                # Tokenize batch texts
                inputs = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt"
                ).to(self.device)

                # Forward pass
                outputs = self.model(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    metadata=batch_metadata.to(self.device) if batch_metadata is not None else None
                )

                # Get predictions
                logits = outputs['logits']
                preds = torch.sigmoid(logits) > 0.5  # Threshold at 0.5
                preds = preds.int().cpu().numpy()

                all_preds.extend(preds)
                all_labels.extend(batch_labels.cpu().numpy())

        # Calculate metrics
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)

        metrics = {
            'micro_f1': f1_score(all_labels, all_preds, average='micro', zero_division=0),
            'macro_f1': f1_score(all_labels, all_preds, average='macro', zero_division=0),
            'weighted_f1': f1_score(all_labels, all_preds, average='weighted', zero_division=0),
            'classification_report': classification_report(
                all_labels,
                all_preds,
                target_names=self.mlb.classes_,
                zero_division=0
            ),
            'per_class_f1': {
                class_name: f1_score(
                    all_labels[:, i],
                    all_preds[:, i],
                    average='binary',
                    zero_division=0
                )
                for i, class_name in enumerate(self.mlb.classes_)
            }
        }

        logger.info(f"Evaluation - Micro F1: {metrics['micro_f1']:.4f}, "
                   f"Macro F1: {metrics['macro_f1']:.4f}")
        return metrics

    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """
        Generate predictions for new data.

        Args:
            data: DataFrame containing new data

        Returns:
            Array of predicted labels
        """
        if not self._trained:
            raise RuntimeError("Model not trained. Call train() first.")

        # Prepare text
        texts = self._combine_text(data)

        # Prepare metadata
        metadata = self._prepare_metadata(data)

        # Tokenize texts
        tokenized_inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        ).to(self.device)

        # Create dataset
        dataset = DistilBertDataset(
            texts=texts,
            labels=[[] for _ in texts],  # Dummy labels
            metadata=metadata
        )

        # Create data loader
        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False
        )

        # Prediction loop
        self.model.eval()
        all_preds = []

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Predicting"):
                # Prepare batch
                batch_texts = batch['text']
                batch_metadata = batch.get('metadata')

                # Tokenize batch texts
                inputs = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt"
                ).to(self.device)

                # Forward pass
                outputs = self.model(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    metadata=batch_metadata.to(self.device) if batch_metadata is not None else None
                )

                # Get predictions
                logits = outputs['logits']
                preds = torch.sigmoid(logits) > 0.5  # Threshold at 0.5
                preds = preds.int().cpu().numpy()

                all_preds.extend(preds)

        # Convert predictions to label names
        all_preds = np.array(all_preds)
        return self.mlb.inverse_transform(all_preds)

    # In src/models/neural/distilbert.py, update the save method:
    def save(self, path: Path):
        """Save the model and all its components to disk."""
        path.mkdir(parents=True, exist_ok=True)

        # Save model state dict instead of using save_pretrained
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': self.config,
            'metadata_dim': self.metadata_dim,
            'mlb': self.mlb
        }, path / 'model.pt')

        # Save tokenizer separately
        self.tokenizer.save_pretrained(path)

        # Save feature pipeline if it exists
        if self.feature_pipeline:
            self.feature_pipeline.save(path / 'feature_pipeline')

        # Save configuration
        with open(path / 'config.json', 'w') as f:
            json.dump(self.config, f, indent=2)

        logger.info(f"Saved DistilBERT model to {path}")

    @classmethod
    def load(cls, path: Path):
        """Load a saved model from disk."""
        # Load configuration
        with open(path / 'config.json', 'r') as f:
            config = json.load(f)

        # Create instance
        model = cls(**config)

        # Load model state
        checkpoint = torch.load(path / 'model.pt')
        model.model.load_state_dict(checkpoint['model_state_dict'])
        model.metadata_dim = checkpoint['metadata_dim']

        # Load tokenizer
        model.tokenizer = DistilBertTokenizer.from_pretrained(path)

        # Load MultiLabelBinarizer
        import joblib
        model.mlb = joblib.load(path / 'mlb.joblib')

        # Load feature pipeline if it exists
        feature_pipeline_path = path / 'feature_pipeline'
        if feature_pipeline_path.exists():
            model.feature_pipeline = FeaturePipeline.load(feature_pipeline_path)

        model._trained = True
        logger.info(f"Loaded DistilBERT model from {path}")
        return model



    def __repr__(self):
        return (f"DistilBertModel(model_name={self.model_name}, "
                f"max_length={self.max_length}, "
                f"metadata_fields={self.metadata_fields}, "
                f"device={self.device})")




#============================   End Of File   ================================