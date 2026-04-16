"""
Global model registry — stores and serves the latest aggregated weights
to all federated clients after each round.
"""

import copy
import torch
from models.local_model import ToxicClassifier


class GlobalModel:
    """
    Holds the canonical global model weights.
    Clients pull from here at the start of each round and
    push their updates back after local training.
    """

    def __init__(self):
        self.model = ToxicClassifier()
        self.round = 0

    def get_weights(self) -> dict:
        return self.model.get_weights()

    def set_weights(self, weights: dict):
        self.model.set_weights(weights)
        self.round += 1

    def save(self, path: str):
        torch.save(
            {"round": self.round, "state_dict": self.model.state_dict()}, path
        )
        print(f"[GlobalModel] Saved round {self.round} weights to {path}")

    def load(self, path: str):
        checkpoint = torch.load(path, map_location="cpu")
        self.model.load_state_dict(checkpoint["state_dict"])
        self.round = checkpoint["round"]
        print(f"[GlobalModel] Loaded round {self.round} weights from {path}")
