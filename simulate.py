"""
simulate.py — Entry point for the federated toxic chat detection simulation.

Steps:
  1. Generate (or load) per-client datasets
  2. Instantiate FederatedClient for each data silo
  3. Run FederatedServer for N rounds
  4. Evaluate the final global model
  5. Save the global model checkpoint

Usage:
  python simulate.py
"""

import json
import os
import sys
import torch

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(__file__))

from federation.client import FederatedClient
from federation.server import FederatedServer
from preprocessing.text_processor import TextProcessor
from utils.metrics import compute_metrics, print_report

# ── Config ────────────────────────────────────────────────────────────────────
NUM_ROUNDS = 3
LOCAL_EPOCHS = 2
BATCH_SIZE = 8
LEARNING_RATE = 2e-5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_DIR = "data/clients"
MODEL_SAVE_PATH = "global_model.pt"
# ─────────────────────────────────────────────────────────────────────────────


def load_client_data(path: str) -> tuple[list, list]:
    with open(path) as f:
        d = json.load(f)
    return d["texts"], d["labels"]


def generate_data_if_missing():
    if not os.path.exists(DATA_DIR) or not os.listdir(DATA_DIR):
        print("[Setup] Generating sample client data...")
        import subprocess
        subprocess.run([sys.executable, "data/generate_sample_data.py"], check=True)


def build_clients() -> list[FederatedClient]:
    clients = []
    for fname in sorted(os.listdir(DATA_DIR)):
        if not fname.endswith(".json"):
            continue
        client_id = fname.replace(".json", "")
        texts, labels = load_client_data(os.path.join(DATA_DIR, fname))

        # Hold out last 10 samples for local eval
        train_texts, train_labels = texts[:-10], labels[:-10]
        eval_texts, eval_labels = texts[-10:], labels[-10:]

        client = FederatedClient(
            client_id=client_id,
            texts=train_texts,
            labels=train_labels,
            device=DEVICE,
            lr=LEARNING_RATE,
            batch_size=BATCH_SIZE,
            local_epochs=LOCAL_EPOCHS,
        )
        # Attach eval data for post-training assessment
        client._eval_texts = eval_texts
        client._eval_labels = eval_labels
        clients.append(client)
        print(f"[Setup] Loaded client '{client_id}' — {len(train_texts)} train, "
              f"{len(eval_texts)} eval samples")
    return clients


def evaluate_clients(clients: list[FederatedClient]):
    print("\n[Evaluation] Per-client results after final round:")
    for client in clients:
        result = client.evaluate(client._eval_texts, client._eval_labels)
        print(f"  Client {client.client_id}: accuracy={result['accuracy']:.2%} "
              f"on {result['total']} samples")


def main():
    print(f"[Config] Device: {DEVICE} | Rounds: {NUM_ROUNDS} | "
          f"Local epochs: {LOCAL_EPOCHS}\n")

    generate_data_if_missing()
    clients = build_clients()

    server = FederatedServer(clients=clients, rounds=NUM_ROUNDS)
    global_model = server.run()

    evaluate_clients(clients)
    server.save_global_model(MODEL_SAVE_PATH)
    print(f"\n[Done] Global model saved to {MODEL_SAVE_PATH}")


if __name__ == "__main__":
    main()
