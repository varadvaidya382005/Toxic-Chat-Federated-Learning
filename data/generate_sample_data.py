"""
Generates synthetic per-client datasets to simulate federated data silos.
In production, each client would load its own private chat logs.

Run: python data/generate_sample_data.py
"""

import json
import os
import random

random.seed(42)

CLEAN_MESSAGES = [
    "Hey, how are you doing today?",
    "Can you help me with this math problem?",
    "I love this game, it's so fun!",
    "What time does the meeting start?",
    "Thanks for your help yesterday.",
    "Let's grab lunch sometime.",
    "Good morning everyone!",
    "I finished the report, please review.",
    "Happy birthday! Hope you have a great day.",
    "The weather is really nice today.",
    "Can we reschedule the call?",
    "I agree with your point.",
    "Great work on the project!",
    "See you at the event tomorrow.",
    "This tutorial is really helpful.",
]

TOXIC_MESSAGES = [
    "You are such an idiot, get out of here.",
    "I hate you so much, go away.",
    "Nobody likes you, you loser.",
    "Shut up you stupid moron.",
    "You're worthless and pathetic.",
    "Go kill yourself you piece of trash.",
    "You're the dumbest person I've ever met.",
    "I will destroy you if you say that again.",
    "You disgust me, you freak.",
    "Stop talking, nobody cares what you think.",
    "You're a complete waste of space.",
    "I hope something bad happens to you.",
    "You're so ugly and dumb.",
    "Get lost you absolute garbage.",
    "You make me sick.",
]


def generate_client_data(n_samples: int = 40) -> tuple[list, list]:
    texts, labels = [], []
    for _ in range(n_samples // 2):
        texts.append(random.choice(CLEAN_MESSAGES))
        labels.append(0)
        texts.append(random.choice(TOXIC_MESSAGES))
        labels.append(1)
    combined = list(zip(texts, labels))
    random.shuffle(combined)
    texts, labels = zip(*combined)
    return list(texts), list(labels)


if __name__ == "__main__":
    os.makedirs("data/clients", exist_ok=True)
    for i in range(1, 4):  # 3 simulated clients
        texts, labels = generate_client_data(n_samples=40)
        payload = {"texts": texts, "labels": labels}
        path = f"data/clients/client_{i}.json"
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"Generated {path} ({len(texts)} samples)")
