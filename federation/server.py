"""
Federated server — orchestrates training rounds, collects client updates,
and aggregates them into a new global model. No client data is ever seen here.
"""

from models.global_model import GlobalModel
from federation.aggregator import FedAvgAggregator
from federation.client import FederatedClient
from utils.metrics import compute_metrics
from typing import List


class FederatedServer:
    """
    Central coordinator for federated learning.

    Responsibilities:
    - Distribute global weights to clients each round
    - Collect and aggregate local updates via FedAvg
    - Track global metrics across rounds
    """

    def __init__(self, clients: List[FederatedClient], rounds: int = 5):
        self.clients = clients
        self.rounds = rounds
        self.global_model = GlobalModel()
        self.aggregator = FedAvgAggregator()
        self.history = []  # per-round metrics

    def run(self):
        """Execute all federated learning rounds."""
        print(f"\n[Server] Starting federated training: {self.rounds} rounds, "
              f"{len(self.clients)} clients\n")

        for round_num in range(1, self.rounds + 1):
            print(f"--- Round {round_num}/{self.rounds} ---")
            round_updates = []

            global_weights = self.global_model.get_weights()

            for client in self.clients:
                # 1. Push global weights to client
                client.receive_global_weights(global_weights)
                # 2. Client trains locally and returns update
                weights, n_samples = client.train()
                round_updates.append((weights, n_samples))

            # 3. Aggregate all client updates
            new_weights = self.aggregator.aggregate(round_updates)
            self.global_model.set_weights(new_weights)

            print(f"[Server] Round {round_num} complete. "
                  f"Global model updated (round {self.global_model.round}).\n")

        print("[Server] Federated training complete.")
        return self.global_model

    def save_global_model(self, path: str = "global_model.pt"):
        self.global_model.save(path)
