"""
Model Comparison Study for Zomathon Next-Item Prediction
=========================================================

Trains and evaluates 5 models on the same data split:
1. Logistic Regression (baseline)
2. Random Forest
3. XGBoost
4. LSTM (existing BiLSTM architecture)
5. SASRec (Self-Attentive Sequential Recommendation - Transformer)

Outputs:
- Comparison table with AUC, Precision@K, Recall@K, NDCG@K, HitRate@K
- Average prediction latency per sample
- Model/parameter size

Usage:
    python model_comparison.py
    python model_comparison.py --csv output/synthetic_data.csv
"""

import os
import sys
import json
import math
import time
import pickle
import logging
import argparse
from collections import defaultdict

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
import xgboost as xgb

from feature_engineering import FeatureEngineer
from model import (
    ItemVocabulary,
    FastTextEmbedder,
    NextItemLSTM,
    RecommendationDataset,
    collate_fn,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ══════════════════════════════════════════════════════════════════════
# EVALUATION METRICS (reused from train.py)
# ══════════════════════════════════════════════════════════════════════

def precision_at_k(predictions, targets, k):
    top_k = np.argsort(predictions, axis=1)[:, -k:]
    hits = np.array([targets[i] in top_k[i] for i in range(len(targets))])
    return hits.mean()

def ndcg_at_k(predictions, targets, k):
    top_k = np.argsort(predictions, axis=1)[:, -k:][:, ::-1]
    ndcg_scores = []
    for i in range(len(targets)):
        if targets[i] in top_k[i]:
            rank = np.where(top_k[i] == targets[i])[0][0] + 1
            ndcg_scores.append(1.0 / math.log2(rank + 1))
        else:
            ndcg_scores.append(0.0)
    return np.mean(ndcg_scores)

def compute_auc(predictions, targets, num_classes):
    try:
        targets_onehot = np.zeros((len(targets), num_classes))
        for i, t in enumerate(targets):
            if 0 <= t < num_classes:
                targets_onehot[i, t] = 1
        valid_classes = np.where(targets_onehot.sum(axis=0) > 0)[0]
        if len(valid_classes) < 2:
            return 0.5
        return roc_auc_score(
            targets_onehot[:, valid_classes],
            predictions[:, valid_classes],
            average="macro", multi_class="ovr",
        )
    except ValueError:
        return 0.5

def compute_all_metrics(probs, targets, num_classes):
    """Compute all evaluation metrics at once."""
    metrics = {}
    metrics["AUC"] = compute_auc(probs, targets, num_classes)
    for k in [1, 3, 5, 10]:
        metrics[f"P@{k}"] = precision_at_k(probs, targets, k)
        metrics[f"R@{k}"] = precision_at_k(probs, targets, k)  # same as P@K for single-item
        metrics[f"NDCG@{k}"] = ndcg_at_k(probs, targets, k)
        metrics[f"HR@{k}"] = precision_at_k(probs, targets, k)
    return metrics


# ══════════════════════════════════════════════════════════════════════
# DATA PREPARATION
# ══════════════════════════════════════════════════════════════════════

def prepare_data(csv_path, test_ratio=0.2):
    """Prepare data for all models. Returns everything needed."""
    logger.info("=" * 60)
    logger.info("  DATA PREPARATION")
    logger.info("=" * 60)

    # Feature engineering
    fe = FeatureEngineer(csv_path)
    df = fe.run()
    context_columns = fe.get_contextual_feature_columns()
    logger.info(f"  {len(context_columns)} contextual features engineered")

    # Vocabulary
    vocab = ItemVocabulary()
    vocab.build_from_data(df)
    logger.info(f"  Vocabulary: {vocab.size} items")

    # FastText embeddings
    embedder = FastTextEmbedder(embed_dim=64, window_size=3)
    pretrained_embeddings = embedder.train(df, vocab)

    # Session-based train/test split (same as train.py)
    unique_sessions = df["session_id"].unique()
    np.random.seed(42)
    np.random.shuffle(unique_sessions)
    split_idx = int(len(unique_sessions) * (1 - test_ratio))
    train_sessions = set(unique_sessions[:split_idx])
    test_sessions = set(unique_sessions[split_idx:])

    train_df = df[df["session_id"].isin(train_sessions)].reset_index(drop=True)
    test_df = df[df["session_id"].isin(test_sessions)].reset_index(drop=True)
    logger.info(f"  Train: {len(train_df)} rows | Test: {len(test_df)} rows")

    # Scale context features
    scaler = StandardScaler()
    for col in context_columns:
        train_df[col] = train_df[col].replace([np.inf, -np.inf], np.nan).fillna(0)
        test_df[col] = test_df[col].replace([np.inf, -np.inf], np.nan).fillna(0)
    train_df[context_columns] = scaler.fit_transform(train_df[context_columns])
    test_df[context_columns] = scaler.transform(test_df[context_columns])

    # === Build flat feature matrices for sklearn models ===
    # Multi-hot item encoding + context features
    def build_flat_features(df_subset, vocab, context_columns):
        n = len(df_subset)
        num_items = vocab.size
        X = np.zeros((n, num_items + len(context_columns)), dtype=np.float32)
        y = np.zeros(n, dtype=np.int64)

        for i, (_, row) in enumerate(df_subset.iterrows()):
            # Multi-hot encoding of items in cart
            items_str = str(row["items"])
            for item_name in items_str.split(","):
                item_name = item_name.strip()
                idx = vocab.encode(item_name)
                if idx < num_items:
                    X[i, idx] = 1.0

            # Context features
            for j, col in enumerate(context_columns):
                X[i, num_items + j] = float(row[col])

            # Target
            y[i] = vocab.encode(str(row["next_recommendation"]))

        return X, y

    logger.info("  Building flat feature matrices for sklearn models...")
    X_train, y_train = build_flat_features(train_df, vocab, context_columns)
    X_test, y_test = build_flat_features(test_df, vocab, context_columns)

    # PyTorch datasets for neural models
    train_dataset = RecommendationDataset(train_df, vocab, context_columns)
    test_dataset = RecommendationDataset(test_df, vocab, context_columns)

    return {
        "X_train": X_train, "y_train": y_train,
        "X_test": X_test, "y_test": y_test,
        "train_dataset": train_dataset, "test_dataset": test_dataset,
        "vocab": vocab, "scaler": scaler,
        "context_columns": context_columns,
        "pretrained_embeddings": pretrained_embeddings,
        "train_df": train_df, "test_df": test_df,
    }


# ══════════════════════════════════════════════════════════════════════
# MODEL SIZE UTILITIES
# ══════════════════════════════════════════════════════════════════════

def get_sklearn_model_size(model):
    """Get approximate size of a sklearn model in bytes."""
    data = pickle.dumps(model)
    return len(data)

def get_pytorch_model_params(model):
    """Count trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_pytorch_model_size(model):
    """Get approximate size of a PyTorch model in bytes."""
    total = 0
    for p in model.parameters():
        total += p.nelement() * p.element_size()
    for b in model.buffers():
        total += b.nelement() * b.element_size()
    return total

def format_size(size_bytes):
    """Format bytes to human readable."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    else:
        return f"{size_bytes / (1024 * 1024):.1f} MB"


# ══════════════════════════════════════════════════════════════════════
# SASRec TRANSFORMER MODEL
# ══════════════════════════════════════════════════════════════════════

class SASRec(nn.Module):
    """
    Self-Attentive Sequential Recommendation (SASRec) model.

    Based on: "Self-Attentive Sequential Recommendation"
    by Wang-Cheng Kang and Julian McAuley (ICDM 2018).

    Architecture:
        Item Embeddings + Positional Encoding
        -> Causal Multi-Head Self-Attention (2 layers)
        -> Context MLP fusion
        -> Softmax output
    """

    def __init__(self, vocab_size, embed_dim=64, num_heads=4, num_layers=2,
                 context_dim=22, max_seq_len=10, dropout=0.2,
                 pretrained_embeddings=None):
        super().__init__()

        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len

        # Item embedding
        self.item_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        if pretrained_embeddings is not None:
            self.item_embedding.weight.data.copy_(
                torch.from_numpy(pretrained_embeddings).float()
            )

        # Positional encoding (learnable)
        self.pos_embedding = nn.Embedding(max_seq_len, embed_dim)

        # Transformer encoder layers (causal self-attention)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Layer norm
        self.ln = nn.LayerNorm(embed_dim)

        # Context MLP (same as LSTM model)
        self.context_net = nn.Sequential(
            nn.Linear(context_dim, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(dropout),
        )

        # Output head
        self.fc_out = nn.Sequential(
            nn.Linear(embed_dim + 64, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, vocab_size),
        )

        self.criterion = nn.CrossEntropyLoss(ignore_index=0)

    def forward(self, item_seq, seq_lengths, context):
        batch_size, max_len = item_seq.shape

        # Item embeddings + positional
        positions = torch.arange(max_len, device=item_seq.device).unsqueeze(0).expand(batch_size, -1)
        positions = positions.clamp(0, self.max_seq_len - 1)
        x = self.item_embedding(item_seq) + self.pos_embedding(positions)

        # Create causal mask (upper triangular = True means masked)
        causal_mask = torch.triu(
            torch.ones(max_len, max_len, device=item_seq.device), diagonal=1
        ).bool()

        # Padding mask
        padding_mask = (item_seq == 0)

        # Transformer
        x = self.transformer(x, mask=causal_mask, src_key_padding_mask=padding_mask)
        x = self.ln(x)

        # Get output at last valid position for each sequence
        idx = (seq_lengths - 1).long().clamp(0, max_len - 1)
        seq_out = x[torch.arange(batch_size, device=x.device), idx]

        # Context features
        ctx_out = self.context_net(context)

        # Combine and predict
        combined = torch.cat([seq_out, ctx_out], dim=-1)
        logits = self.fc_out(combined)

        return logits

    def predict_top_k(self, item_seq, seq_lengths, context, k=10):
        self.eval()
        with torch.no_grad():
            logits = self.forward(item_seq, seq_lengths, context)
            probs = torch.softmax(logits, dim=-1)
            top_k_probs, top_k_indices = torch.topk(probs, k=k, dim=-1)
        return top_k_indices, top_k_probs


# ══════════════════════════════════════════════════════════════════════
# TRAINING & EVALUATION FUNCTIONS
# ══════════════════════════════════════════════════════════════════════

def train_sklearn_model(model, X_train, y_train, X_test, y_test, num_classes, model_name):
    """Train and evaluate a sklearn model. Returns metrics + meta."""
    print(f"\n{'─' * 50}")
    print(f"  Training: {model_name}")
    print(f"{'─' * 50}")

    # Remap labels to contiguous [0, N) based on TRAIN labels only
    # This is needed for XGBoost which requires all classes 0..N-1 in training
    train_unique = np.unique(y_train)
    label_map = {lbl: i for i, lbl in enumerate(train_unique)}
    n_mapped_classes = len(train_unique)

    y_train_mapped = np.array([label_map[y] for y in y_train])
    # For test: labels not seen in training get mapped to nearest class (won't be predicted correctly anyway)
    y_test_mapped = np.array([label_map.get(y, 0) for y in y_test])

    # Reverse map: mapped label -> original label
    rev_map = {i: lbl for lbl, i in label_map.items()}

    # Train
    t0 = time.time()
    model.fit(X_train, y_train_mapped)
    train_time = time.time() - t0
    print(f"  Training time: {train_time:.1f}s")

    # Predict probabilities
    t0 = time.time()
    probs = model.predict_proba(X_test)
    pred_time = time.time() - t0
    avg_latency_ms = (pred_time / len(X_test)) * 1000

    # Map probabilities back to full-size class space (vocab.size)
    classes = model.classes_
    full_probs = np.zeros((len(X_test), num_classes), dtype=np.float32)
    for i, cls_mapped in enumerate(classes):
        original_cls = rev_map.get(int(cls_mapped), int(cls_mapped))
        if 0 <= original_cls < num_classes:
            full_probs[:, original_cls] = probs[:, i]

    # Metrics (use original y_test labels)
    metrics = compute_all_metrics(full_probs, y_test, num_classes)

    # Model size
    model_size = get_sklearn_model_size(model)

    # Parameter count (approximate)
    if hasattr(model, 'n_estimators'):
        param_count = f"~{model.n_estimators} trees"
    elif hasattr(model, 'coef_'):
        param_count = f"{model.coef_.size:,}"
    else:
        param_count = "N/A"

    meta = {
        "train_time_s": round(train_time, 2),
        "avg_latency_ms": round(avg_latency_ms, 4),
        "model_size": format_size(model_size),
        "model_size_bytes": model_size,
        "param_count": param_count,
    }

    print(f"  AUC: {metrics['AUC']:.4f} | P@5: {metrics['P@5']:.4f} | NDCG@5: {metrics['NDCG@5']:.4f}")
    print(f"  Latency: {avg_latency_ms:.4f} ms/sample | Size: {format_size(model_size)}")

    return metrics, meta


def train_pytorch_model(model, train_dataset, test_dataset, vocab, model_name,
                        epochs=50, lr=0.001, batch_size=32, patience=10):
    """Train and evaluate a PyTorch model. Returns metrics + meta."""
    print(f"\n{'─' * 50}")
    print(f"  Training: {model_name}")
    print(f"{'─' * 50}")

    model = model.to(DEVICE)
    num_params = get_pytorch_model_params(model)
    print(f"  Parameters: {num_params:,}")

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              collate_fn=collate_fn, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             collate_fn=collate_fn, drop_last=False)

    best_loss = float("inf")
    best_state = None
    no_improve = 0
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        # Train
        model.train()
        total_loss = 0
        n_batches = 0
        for batch in train_loader:
            item_seq, seq_lengths, context, targets = batch
            item_seq = item_seq.to(DEVICE)
            seq_lengths = seq_lengths.to(DEVICE)
            context = context.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad()
            logits = model(item_seq, seq_lengths, context)
            loss = model.criterion(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg_train_loss = total_loss / max(n_batches, 1)

        # Eval
        model.eval()
        test_loss = 0
        t_batches = 0
        with torch.no_grad():
            for batch in test_loader:
                item_seq, seq_lengths, context, targets = batch
                item_seq = item_seq.to(DEVICE)
                seq_lengths = seq_lengths.to(DEVICE)
                context = context.to(DEVICE)
                targets = targets.to(DEVICE)
                logits = model(item_seq, seq_lengths, context)
                loss = model.criterion(logits, targets)
                test_loss += loss.item()
                t_batches += 1

        avg_test_loss = test_loss / max(t_batches, 1)
        scheduler.step(avg_test_loss)

        if epoch % 10 == 0 or epoch <= 3:
            print(f"  Epoch {epoch:3d}/{epochs} | Train Loss: {avg_train_loss:.4f} | Test Loss: {avg_test_loss:.4f}")

        # Early stopping
        if avg_test_loss < best_loss:
            best_loss = avg_test_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    train_time = time.time() - t_start

    # Restore best
    if best_state:
        model.load_state_dict(best_state)

    # Full evaluation
    model.eval()
    all_probs = []
    all_targets = []

    # Measure prediction latency
    t0 = time.time()
    with torch.no_grad():
        for batch in test_loader:
            item_seq, seq_lengths, context, targets = batch
            item_seq = item_seq.to(DEVICE)
            seq_lengths = seq_lengths.to(DEVICE)
            context = context.to(DEVICE)
            logits = model(item_seq, seq_lengths, context)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            all_probs.append(probs)
            all_targets.append(targets.numpy())

    pred_time = time.time() - t0
    all_probs = np.concatenate(all_probs, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    avg_latency_ms = (pred_time / len(all_targets)) * 1000

    metrics = compute_all_metrics(all_probs, all_targets, vocab.num_classes)

    model_size = get_pytorch_model_size(model)
    meta = {
        "train_time_s": round(train_time, 2),
        "avg_latency_ms": round(avg_latency_ms, 4),
        "model_size": format_size(model_size),
        "model_size_bytes": model_size,
        "param_count": f"{num_params:,}",
    }

    print(f"  AUC: {metrics['AUC']:.4f} | P@5: {metrics['P@5']:.4f} | NDCG@5: {metrics['NDCG@5']:.4f}")
    print(f"  Latency: {avg_latency_ms:.4f} ms/sample | Size: {format_size(model_size)} | Params: {num_params:,}")

    return metrics, meta


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Model Comparison Study")
    parser.add_argument("--csv", default="output/synthetic_data.csv", help="Input CSV path")
    parser.add_argument("--epochs", type=int, default=50, help="Max epochs for neural models")
    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("  ZOMATHON - Model Comparison Study")
    print("  5 Models x Same Data Split x Same Metrics")
    print("=" * 70)

    # ── Prepare data ──
    data = prepare_data(args.csv)
    vocab = data["vocab"]
    num_classes = vocab.num_classes
    context_columns = data["context_columns"]

    results = {}

    # ══════════════════════════════════════════════════════════════════
    # MODEL 1: Logistic Regression
    # ══════════════════════════════════════════════════════════════════
    lr_model = LogisticRegression(
        max_iter=1000,
        multi_class="multinomial",
        solver="lbfgs",
        C=1.0,
        n_jobs=-1,
    )
    metrics, meta = train_sklearn_model(
        lr_model, data["X_train"], data["y_train"],
        data["X_test"], data["y_test"], vocab.size, "Logistic Regression"
    )
    results["Logistic Regression"] = {**metrics, **meta}

    # ══════════════════════════════════════════════════════════════════
    # MODEL 2: Random Forest
    # ══════════════════════════════════════════════════════════════════
    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_split=5,
        n_jobs=-1,
        random_state=42,
    )
    metrics, meta = train_sklearn_model(
        rf_model, data["X_train"], data["y_train"],
        data["X_test"], data["y_test"], vocab.size, "Random Forest"
    )
    results["Random Forest"] = {**metrics, **meta}

    # ══════════════════════════════════════════════════════════════════
    # MODEL 3: XGBoost
    # ══════════════════════════════════════════════════════════════════
    xgb_model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=8,
        learning_rate=0.1,
        objective="multi:softprob",
        eval_metric="mlogloss",
        use_label_encoder=False,
        n_jobs=-1,
        random_state=42,
        verbosity=0,
    )
    metrics, meta = train_sklearn_model(
        xgb_model, data["X_train"], data["y_train"],
        data["X_test"], data["y_test"], vocab.size, "XGBoost"
    )
    results["XGBoost"] = {**metrics, **meta}

    # ══════════════════════════════════════════════════════════════════
    # MODEL 4: LSTM (existing architecture)
    # ══════════════════════════════════════════════════════════════════
    lstm_model = NextItemLSTM(
        vocab_size=vocab.size,
        embed_dim=64,
        lstm_hidden=128,
        lstm_layers=2,
        context_dim=len(context_columns),
        dropout=0.3,
        pretrained_embeddings=data["pretrained_embeddings"],
    )
    metrics, meta = train_pytorch_model(
        lstm_model, data["train_dataset"], data["test_dataset"],
        vocab, "BiLSTM (Existing)", epochs=args.epochs,
    )
    results["BiLSTM"] = {**metrics, **meta}

    # ══════════════════════════════════════════════════════════════════
    # MODEL 5: SASRec (Transformer)
    # ══════════════════════════════════════════════════════════════════
    sasrec_model = SASRec(
        vocab_size=vocab.size,
        embed_dim=64,
        num_heads=4,
        num_layers=2,
        context_dim=len(context_columns),
        max_seq_len=10,
        dropout=0.2,
        pretrained_embeddings=data["pretrained_embeddings"],
    )
    metrics, meta = train_pytorch_model(
        sasrec_model, data["train_dataset"], data["test_dataset"],
        vocab, "SASRec (Transformer)", epochs=args.epochs,
    )
    results["SASRec"] = {**metrics, **meta}

    # ══════════════════════════════════════════════════════════════════
    # PRINT COMPARISON TABLE
    # ══════════════════════════════════════════════════════════════════
    print("\n\n" + "=" * 110)
    print("  COMPARISON RESULTS")
    print("=" * 110)

    models = list(results.keys())

    # Table 1: Accuracy Metrics
    print("\n  --- Accuracy Metrics ---")
    header = f"  {'Model':<22} {'AUC':>7} {'P@1':>7} {'P@3':>7} {'P@5':>7} {'P@10':>7} {'NDCG@5':>8} {'HR@10':>7}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for m in models:
        r = results[m]
        print(f"  {m:<22} {r['AUC']:>7.4f} {r['P@1']:>7.4f} {r['P@3']:>7.4f} "
              f"{r['P@5']:>7.4f} {r['P@10']:>7.4f} {r['NDCG@5']:>8.4f} {r['HR@10']:>7.4f}")

    # Table 2: Efficiency Metrics
    print("\n  --- Efficiency Metrics ---")
    header2 = f"  {'Model':<22} {'Train Time':>12} {'Latency(ms)':>13} {'Model Size':>12} {'Params':>15}"
    print(header2)
    print("  " + "-" * (len(header2) - 2))
    for m in models:
        r = results[m]
        print(f"  {m:<22} {r['train_time_s']:>10.1f}s {r['avg_latency_ms']:>12.4f} "
              f"{r['model_size']:>12} {r['param_count']:>15}")

    print("\n" + "=" * 110)

    # ── Find best model per metric ──
    print("\n  --- Best Model per Metric ---")
    key_metrics = ["AUC", "P@1", "P@5", "NDCG@5", "HR@10"]
    for metric in key_metrics:
        best_model = max(models, key=lambda m: results[m].get(metric, 0))
        best_val = results[best_model].get(metric, 0)
        print(f"  {metric:<10}: {best_model} ({best_val:.4f})")

    fastest = min(models, key=lambda m: results[m]["avg_latency_ms"])
    print(f"  {'Fastest':<10}: {fastest} ({results[fastest]['avg_latency_ms']:.4f} ms)")

    smallest = min(models, key=lambda m: results[m]["model_size_bytes"])
    print(f"  {'Smallest':<10}: {smallest} ({results[smallest]['model_size']})")

    print("\n" + "=" * 110)

    # ── Save results ──
    output_path = "output/model_comparison_results.json"
    os.makedirs("output", exist_ok=True)

    # Clean up non-serializable fields
    save_results = {}
    for m in models:
        save_results[m] = {k: v for k, v in results[m].items()}

    with open(output_path, "w") as f:
        json.dump(save_results, f, indent=2)
    print(f"\n  Results saved to: {output_path}")
    print("=" * 110)


if __name__ == "__main__":
    main()
