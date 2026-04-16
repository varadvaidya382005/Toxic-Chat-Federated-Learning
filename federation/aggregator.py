"""
FedAvg aggregator — averages client model weights weighted by dataset size.
No raw data ever leaves the client; only weight tensors are shared.
"""

import torch
from typing import List, Tuple


class FedAvgAggregator:
    """
    Implements Federated Averaging (McMahan et al., 2017).

    Each client contributes:
        - weights: model state dict
        - n_samples: number of local training samples (for weighted avg)
    """

    def aggregate(
        self, client_updates: List[Tuple[dict, int]]
    ) -> dict:
        """
        Args:
            client_updates: list of (state_dict, n_samples) from each client

        Returns:
            Aggregated global state dict
        """
        if not client_updates:
            raise ValueError("No client updates to aggregate.")

        total_samples = sum(n for _, n in client_updates)
        aggregated = {}

        for key in client_updates[0][0].keys():
            # Weighted average across clients
            aggregated[key] = sum(
                weights[key].float() * (n / total_samples)
                for weights, n in client_updates
            )

        return aggregated
