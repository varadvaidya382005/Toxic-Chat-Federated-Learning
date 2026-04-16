"""
Local toxic chat classifier built on top of DistilBERT.
Each federated client trains this model on its own private data.
"""

import torch
import torch.nn as nn
from transformers import AutoModel

PRETRAINED_MODEL = "distilbert-base-uncased"
NUM_LABELS = 2  # 0 = clean, 1 = toxic


class ToxicClassifier(nn.Module):
    """
    DistilBERT-based binary classifier for toxic chat detection.
    Only the classification head weights are shared in federation;
    the base transformer can optionally be frozen for efficiency.
    """

    def __init__(self, model_name: str = PRETRAINED_MODEL, freeze_base: bool = False):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)

        if freeze_base:
            for param in self.encoder.parameters():
                param.requires_grad = False

        hidden_size = self.encoder.config.hidden_size
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, NUM_LABELS),
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # Use [CLS] token representation
        cls_output = outputs.last_hidden_state[:, 0, :]
        return self.classifier(cls_output)

    def get_weights(self) -> dict:
        """Return model state dict for federation."""
        return {k: v.clone() for k, v in self.state_dict().items()}

    def set_weights(self, weights: dict):
        """Load aggregated global weights."""
        self.load_state_dict(weights)
