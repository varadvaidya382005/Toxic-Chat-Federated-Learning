"""
Streamlit dashboard for Federated Toxic Chat Detection.
Run: streamlit run app.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import json
import torch
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from federation.client import FederatedClient
from federation.server import FederatedServer
from federation.aggregator import FedAvgAggregator
from models.global_model import GlobalModel
from models.local_model import ToxicClassifier
from preprocessing.text_processor import TextProcessor

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Federated Toxic Chat Detector",
    page_icon="🛡️",
    layout="wide",
)

DATA_DIR = "data/clients"
MODEL_PATH = "global_model.pt"
DEVICE = "cpu"

# ── Session state defaults ────────────────────────────────────────────────────
if "trained" not in st.session_state:
    st.session_state.trained = False
if "round_losses" not in st.session_state:
    st.session_state.round_losses = {}   # {client_id: [loss_r1, loss_r2, ...]}
if "round_accuracies" not in st.session_state:
    st.session_state.round_accuracies = {}
if "global_model" not in st.session_state:
    st.session_state.global_model = None


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_client_data(path):
    with open(path) as f:
        d = json.load(f)
    return d["texts"], d["labels"]


def build_clients(lr, batch_size, local_epochs):
    clients = []
    for fname in sorted(os.listdir(DATA_DIR)):
        if not fname.endswith(".json"):
            continue
        cid = fname.replace(".json", "")
        texts, labels = load_client_data(os.path.join(DATA_DIR, fname))
        client = FederatedClient(
            client_id=cid,
            texts=texts[:-10],
            labels=labels[:-10],
            device=DEVICE,
            lr=lr,
            batch_size=batch_size,
            local_epochs=local_epochs,
        )
        client._eval_texts = texts[-10:]
        client._eval_labels = labels[-10:]
        clients.append(client)
    return clients


def run_training(clients, num_rounds, local_epochs, progress_bar, status_text):
    """Custom training loop that captures per-round metrics for the UI."""
    aggregator = FedAvgAggregator()
    global_model = GlobalModel()

    round_losses = {c.client_id: [] for c in clients}
    round_accs = {c.client_id: [] for c in clients}

    for r in range(1, num_rounds + 1):
        status_text.markdown(f"**Round {r}/{num_rounds}** — training clients...")
        updates = []
        global_weights = global_model.get_weights()

        for client in clients:
            client.receive_global_weights(global_weights)

            # Capture loss per epoch manually
            import torch.nn as nn
            from torch.utils.data import DataLoader

            client.model.train()
            optimizer = torch.optim.AdamW(client.model.parameters(), lr=client.lr)
            criterion = nn.CrossEntropyLoss()
            epoch_losses = []

            for _ in range(local_epochs):
                total_loss = 0.0
                for batch in client.dataloader:
                    input_ids = batch["input_ids"].to(client.device)
                    attention_mask = batch["attention_mask"].to(client.device)
                    lbls = batch["labels"].to(client.device)
                    optimizer.zero_grad()
                    logits = client.model(input_ids, attention_mask)
                    loss = criterion(logits, lbls)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                epoch_losses.append(total_loss / len(client.dataloader))

            avg_loss = sum(epoch_losses) / len(epoch_losses)
            round_losses[client.client_id].append(round(avg_loss, 4))
            updates.append((client.model.get_weights(), client.n_samples))

        new_weights = aggregator.aggregate(updates)
        global_model.set_weights(new_weights)

        # Evaluate each client after aggregation
        for client in clients:
            client.receive_global_weights(global_model.get_weights())
            result = client.evaluate(client._eval_texts, client._eval_labels)
            round_accs[client.client_id].append(round(result["accuracy"] * 100, 1))

        progress_bar.progress(r / num_rounds)

    global_model.save(MODEL_PATH)
    return global_model, round_losses, round_accs


@st.cache_resource
def load_predictor():
    model = ToxicClassifier()
    if os.path.exists(MODEL_PATH):
        ckpt = torch.load(MODEL_PATH, map_location="cpu")
        model.load_state_dict(ckpt["state_dict"])
    model.eval()
    processor = TextProcessor()
    return model, processor


def predict(text: str, model, processor):
    cleaned = processor.clean(text)
    enc = processor.tokenizer(
        cleaned,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=128,
    )
    with torch.no_grad():
        logits = model(enc["input_ids"], enc["attention_mask"])
        probs = torch.softmax(logits, dim=-1)[0]
    toxic_prob = probs[1].item()
    label = "🚨 Toxic" if toxic_prob > 0.5 else "✅ Clean"
    return label, toxic_prob


# ── UI ────────────────────────────────────────────────────────────────────────

st.title("🛡️ Federated Toxic Chat Detector")
st.caption("Privacy-preserving toxic chat detection — raw messages never leave the client.")

tab1, tab2, tab3 = st.tabs(["🏋️ Train", "📊 Results", "💬 Test Model"])

# ── Tab 1: Training ───────────────────────────────────────────────────────────
with tab1:
    st.subheader("Federated Training Configuration")

    col1, col2, col3 = st.columns(3)
    with col1:
        num_rounds = st.slider("Federated Rounds", 1, 10, 3)
    with col2:
        local_epochs = st.slider("Local Epochs per Round", 1, 5, 2)
    with col3:
        lr = st.select_slider(
            "Learning Rate",
            options=[1e-5, 2e-5, 5e-5, 1e-4],
            value=2e-5,
            format_func=lambda x: f"{x:.0e}",
        )

    batch_size = st.radio("Batch Size", [8, 16, 32], horizontal=True, index=0)

    st.divider()

    if not os.path.exists(DATA_DIR) or not os.listdir(DATA_DIR):
        st.warning("No client data found. Generating sample data first...")
        import subprocess
        subprocess.run([sys.executable, "data/generate_sample_data.py"])
        st.success("Sample data generated.")

    # Show client data preview
    with st.expander("👀 Preview client data"):
        for fname in sorted(os.listdir(DATA_DIR)):
            if fname.endswith(".json"):
                texts, labels = load_client_data(os.path.join(DATA_DIR, fname))
                st.markdown(f"**{fname}** — {len(texts)} samples "
                            f"({labels.count(1)} toxic, {labels.count(0)} clean)")
                sample_df = {"Message": texts[:4], "Label": ["🚨 Toxic" if l else "✅ Clean" for l in labels[:4]]}
                st.table(sample_df)

    if st.button("🚀 Start Federated Training", type="primary", use_container_width=True):
        st.session_state.trained = False
        progress = st.progress(0)
        status = st.empty()

        with st.spinner("Loading clients and model weights..."):
            clients = build_clients(lr, batch_size, local_epochs)

        gm, losses, accs = run_training(
            clients, num_rounds, local_epochs, progress, status
        )

        st.session_state.global_model = gm
        st.session_state.round_losses = losses
        st.session_state.round_accuracies = accs
        st.session_state.trained = True
        st.cache_resource.clear()
        status.empty()
        st.success(f"Training complete! Global model saved to `{MODEL_PATH}`")
        st.balloons()

# ── Tab 2: Results ────────────────────────────────────────────────────────────
with tab2:
    st.subheader("Training Results")

    if not st.session_state.trained:
        st.info("Run training first to see results here.")
    else:
        losses = st.session_state.round_losses
        accs = st.session_state.round_accuracies
        rounds = list(range(1, len(next(iter(losses.values()))) + 1))

        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=("Loss per Round (avg across epochs)", "Accuracy per Round (%)"),
        )

        colors = ["#636EFA", "#EF553B", "#00CC96"]
        for i, (cid, loss_vals) in enumerate(losses.items()):
            fig.add_trace(
                go.Scatter(x=rounds, y=loss_vals, name=cid, mode="lines+markers",
                           line=dict(color=colors[i % len(colors)], width=2)),
                row=1, col=1,
            )

        for i, (cid, acc_vals) in enumerate(accs.items()):
            fig.add_trace(
                go.Scatter(x=rounds, y=acc_vals, name=cid, mode="lines+markers",
                           line=dict(color=colors[i % len(colors)], width=2),
                           showlegend=False),
                row=1, col=2,
            )

        fig.update_layout(height=400, template="plotly_dark", legend_title="Client")
        fig.update_xaxes(title_text="Round", dtick=1)
        fig.update_yaxes(title_text="Loss", row=1, col=1)
        fig.update_yaxes(title_text="Accuracy (%)", row=1, col=2, range=[0, 105])
        st.plotly_chart(fig, use_container_width=True)

        # Summary table
        st.subheader("Final Round Summary")
        summary = []
        for cid in losses:
            summary.append({
                "Client": cid,
                "Final Loss": losses[cid][-1],
                "Final Accuracy": f"{accs[cid][-1]}%",
            })
        st.table(summary)

# ── Tab 3: Test Model ─────────────────────────────────────────────────────────
with tab3:
    st.subheader("Test the Trained Model")

    if not os.path.exists(MODEL_PATH):
        st.info("Train the model first (Tab 1) to enable predictions.")
    else:
        model, processor = load_predictor()

        user_input = st.text_area(
            "Enter a chat message:",
            placeholder="Type something here...",
            height=100,
        )

        if st.button("🔍 Analyze", type="primary"):
            if user_input.strip():
                label, prob = predict(user_input, model, processor)
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Prediction", label)
                with col2:
                    st.metric("Toxic Probability", f"{prob:.1%}")

                st.progress(prob, text="Toxicity level")
            else:
                st.warning("Please enter a message.")

        st.divider()
        st.markdown("**Try these examples:**")
        examples = [
            ("Hey, can you help me with this problem?", 0),
            ("You are such an idiot, get lost.", 1),
            ("Good morning! Hope you have a great day.", 0),
            ("I hate you so much, nobody likes you.", 1),
        ]
        for msg, expected in examples:
            if st.button(f'"{msg[:55]}..."' if len(msg) > 55 else f'"{msg}"'):
                label, prob = predict(msg, model, processor)
                st.write(f"→ {label} ({prob:.1%} toxic)")
