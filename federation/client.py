"""
Federated client — trains locally on private chat data and returns
weight updates to the server. Raw data never leaves this class.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from models.local_model import ToxicClassifier
from preprocessing.text_processor import TextProcessor


class FederatedClient:
    """
    Represents a single participant in the federated learning setup.
    Each client owns a private dataset (e.g., a chat platform or user group).
    """

    def __init__(
        self,
        client_id: str,
        texts: list[str],
        labels: list[int],
        device: str = "cpu",
        lr: float = 2e-5,
        batch_size: int = 16,
        local_epochs: int = 2,
    ):
        self.client_id = client_id
        self.device = torch.device(device)
        self.lr = lr
        self.batch_size = batch_size
        self.local_epochs = local_epochs

        processor = TextProcessor()
        dataset = processor.prepare_dataset(texts, labels)
        self.dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        self.n_samples = len(dataset)

        self.model = ToxicClassifier().to(self.device)

    def receive_global_weights(self, weights: dict):
        """Pull latest global model weights before local training."""
        self.model.set_weights(weights)

    def train(self) -> tuple[dict, int]:
        """
        Run local training for `local_epochs` epochs.

        Returns:
            (updated_weights, n_samples) — sent back to the server
        """
        self.model.train()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(self.local_epochs):
            total_loss = 0.0
            for batch in self.dataloader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                optimizer.zero_grad()
                logits = self.model(input_ids, attention_mask)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(self.dataloader)
            print(f"  [Client {self.client_id}] Epoch {epoch+1} loss: {avg_loss:.4f}")

        return self.model.get_weights(), self.n_samples

    def evaluate(self, texts: list[str], labels: list[int]) -> dict:
        """Local evaluation on held-out data."""
        processor = TextProcessor()
        dataset = processor.prepare_dataset(texts, labels)
        loader = DataLoader(dataset, batch_size=self.batch_size)

        self.model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels_t = batch["labels"].to(self.device)

                logits = self.model(input_ids, attention_mask)
                preds = logits.argmax(dim=-1)
                correct += (preds == labels_t).sum().item()
                total += labels_t.size(0)

        return {"accuracy": correct / total if total > 0 else 0.0, "total": total}
