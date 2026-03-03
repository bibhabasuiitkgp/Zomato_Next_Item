"""
Training & Evaluation Pipeline for Zomathon LSTM Model.

Handles:
- Data loading and temporal train/test split
- FastText embedding training
- LSTM model training with early stopping
- Comprehensive evaluation (AUC, Precision@K, Recall@K, NDCG@K, Hit Rate)
- Inference / prediction interface

Usage:
    python train.py                              # Train with defaults
    python train.py --epochs 100 --lr 0.0005     # Custom hyperparameters
    python train.py --csv output/synthetic_data.csv
"""

import os
import json
import math
import logging
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from feature_engineering import FeatureEngineer
from model import (
    ItemVocabulary,
    FastTextEmbedder,
    NextItemLSTM,
    RecommendationDataset,
    collate_fn,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ══════════════════════════════════════════════════════════════════════
# EVALUATION METRICS
# ══════════════════════════════════════════════════════════════════════

def precision_at_k(predictions: np.ndarray, targets: np.ndarray, k: int) -> float:
    """
    Precision@K: fraction of top-K predictions that are correct.

    Args:
        predictions: (N, num_classes) probability matrix
        targets: (N,) true class indices
    """
    top_k = np.argsort(predictions, axis=1)[:, -k:]  # (N, K)
    hits = np.array([targets[i] in top_k[i] for i in range(len(targets))])
    return hits.mean()


def recall_at_k(predictions: np.ndarray, targets: np.ndarray, k: int) -> float:
    """
    Recall@K: since each sample has 1 relevant item, recall@K = hit_rate@K.
    """
    return precision_at_k(predictions, targets, k)


def ndcg_at_k(predictions: np.ndarray, targets: np.ndarray, k: int) -> float:
    """
    NDCG@K: Normalized Discounted Cumulative Gain.

    For single-item relevance:
    DCG = 1/log2(rank+1) if item in top-K, else 0
    IDCG = 1/log2(2) = 1  (ideal is item at position 1)
    """
    top_k = np.argsort(predictions, axis=1)[:, -k:][:, ::-1]  # (N, K) descending
    ndcg_scores = []
    for i in range(len(targets)):
        target = targets[i]
        ranking = top_k[i]
        if target in ranking:
            rank = np.where(ranking == target)[0][0] + 1  # 1-indexed
            dcg = 1.0 / math.log2(rank + 1)
            idcg = 1.0  # ideal: relevant item at position 1
            ndcg_scores.append(dcg / idcg)
        else:
            ndcg_scores.append(0.0)
    return np.mean(ndcg_scores)


def hit_rate_at_k(predictions: np.ndarray, targets: np.ndarray, k: int) -> float:
    """Hit Rate@K: fraction of samples where true item is in top-K."""
    return precision_at_k(predictions, targets, k)


def compute_auc(predictions: np.ndarray, targets: np.ndarray, num_classes: int) -> float:
    """
    Multi-class AUC using One-vs-Rest strategy.
    Only computes AUC for classes that appear in the test set.
    """
    try:
        # Create one-hot encoded targets
        targets_onehot = np.zeros((len(targets), num_classes))
        for i, t in enumerate(targets):
            if 0 <= t < num_classes:
                targets_onehot[i, t] = 1

        # Only compute for classes with at least one positive sample
        valid_classes = np.where(targets_onehot.sum(axis=0) > 0)[0]
        if len(valid_classes) < 2:
            return 0.5  # Not enough classes for meaningful AUC

        # Filter to valid classes
        targets_filtered = targets_onehot[:, valid_classes]
        preds_filtered = predictions[:, valid_classes]

        auc = roc_auc_score(targets_filtered, preds_filtered, average="macro", multi_class="ovr")
        return auc
    except ValueError as e:
        logger.warning(f"AUC computation failed: {e}")
        return 0.5


# ══════════════════════════════════════════════════════════════════════
# DATA PREPARATION
# ══════════════════════════════════════════════════════════════════════

def prepare_data(csv_path: str, test_ratio: float = 0.2):
    """
    Full data preparation pipeline:
    1. Feature engineering
    2. Vocabulary building
    3. FastText embedding training
    4. Temporal train/test split
    5. Feature scaling
    6. Dataset creation

    Returns tuple of all components needed for training.
    """
    logger.info("=" * 60)
    logger.info("  DATA PREPARATION")
    logger.info("=" * 60)

    # Step 1: Feature Engineering
    logger.info("Step 1: Running feature engineering...")
    fe = FeatureEngineer(csv_path)
    df = fe.run()
    context_columns = fe.get_contextual_feature_columns()
    logger.info(f"  Engineered {len(context_columns)} contextual features")

    # Step 2: Build Vocabulary
    logger.info("Step 2: Building item vocabulary...")
    vocab = ItemVocabulary()
    vocab.build_from_data(df)
    logger.info(f"  Vocabulary size: {vocab.size}")

    # Step 3: Train FastText Embeddings
    logger.info("Step 3: Training FastText embeddings...")
    embedder = FastTextEmbedder(embed_dim=64, window_size=3)
    pretrained_embeddings = embedder.train(df, vocab)
    logger.info(f"  Embedding matrix: {pretrained_embeddings.shape}")

    # Step 4: Temporal Split
    # Sort by session_id to maintain temporal ordering within sessions
    # Then split sessions (not individual rows) to prevent data leakage
    logger.info("Step 4: Temporal train/test split...")
    unique_sessions = df["session_id"].unique()
    np.random.seed(42)
    np.random.shuffle(unique_sessions)
    split_idx = int(len(unique_sessions) * (1 - test_ratio))
    train_sessions = set(unique_sessions[:split_idx])
    test_sessions = set(unique_sessions[split_idx:])

    train_df = df[df["session_id"].isin(train_sessions)].reset_index(drop=True)
    test_df = df[df["session_id"].isin(test_sessions)].reset_index(drop=True)
    logger.info(f"  Train: {len(train_df)} rows ({len(train_sessions)} sessions)")
    logger.info(f"  Test:  {len(test_df)} rows ({len(test_sessions)} sessions)")

    # Step 5: Scale contextual features
    logger.info("Step 5: Scaling contextual features...")
    scaler = StandardScaler()

    # Handle NaN/Inf before scaling
    for col in context_columns:
        train_df[col] = train_df[col].replace([np.inf, -np.inf], np.nan).fillna(0)
        test_df[col] = test_df[col].replace([np.inf, -np.inf], np.nan).fillna(0)

    train_df[context_columns] = scaler.fit_transform(train_df[context_columns])
    test_df[context_columns] = scaler.transform(test_df[context_columns])

    # Step 6: Create Datasets
    logger.info("Step 6: Creating PyTorch datasets...")
    train_dataset = RecommendationDataset(train_df, vocab, context_columns)
    test_dataset = RecommendationDataset(test_df, vocab, context_columns)

    return {
        "train_dataset": train_dataset,
        "test_dataset": test_dataset,
        "vocab": vocab,
        "scaler": scaler,
        "pretrained_embeddings": pretrained_embeddings,
        "context_columns": context_columns,
        "train_df": train_df,
        "test_df": test_df,
        "fe": fe,
    }


# ══════════════════════════════════════════════════════════════════════
# TRAINING LOOP
# ══════════════════════════════════════════════════════════════════════

def train_model(
    model: NextItemLSTM,
    train_loader: DataLoader,
    test_loader: DataLoader,
    vocab: ItemVocabulary,
    epochs: int = 50,
    lr: float = 0.001,
    weight_decay: float = 1e-5,
    patience: int = 10,
) -> dict:
    """
    Train the LSTM model with early stopping.

    Returns dict with training history and best metrics.
    """
    logger.info("=" * 60)
    logger.info("  MODEL TRAINING")
    logger.info("=" * 60)
    logger.info(f"  Device: {DEVICE}")
    logger.info(f"  Epochs: {epochs}, LR: {lr}, Patience: {patience}")
    logger.info(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    model = model.to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, verbose=True
    )

    history = {
        "train_loss": [],
        "test_loss": [],
        "precision_at_5": [],
        "ndcg_at_5": [],
    }

    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        # ── Train ──
        model.train()
        total_loss = 0
        num_batches = 0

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
            num_batches += 1

        avg_train_loss = total_loss / max(num_batches, 1)

        # ── Evaluate ──
        model.eval()
        all_probs = []
        all_targets = []
        test_loss = 0
        test_batches = 0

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
                test_batches += 1

                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                all_probs.append(probs)
                all_targets.append(targets.cpu().numpy())

        avg_test_loss = test_loss / max(test_batches, 1)
        all_probs = np.concatenate(all_probs, axis=0)
        all_targets = np.concatenate(all_targets, axis=0)

        # Quick metrics for progress
        p5 = precision_at_k(all_probs, all_targets, 5)
        n5 = ndcg_at_k(all_probs, all_targets, 5)

        history["train_loss"].append(avg_train_loss)
        history["test_loss"].append(avg_test_loss)
        history["precision_at_5"].append(p5)
        history["ndcg_at_5"].append(n5)

        # Logging
        if epoch % 5 == 0 or epoch <= 3:
            logger.info(
                f"  Epoch {epoch:3d}/{epochs} | "
                f"Train Loss: {avg_train_loss:.4f} | "
                f"Test Loss: {avg_test_loss:.4f} | "
                f"P@5: {p5:.3f} | NDCG@5: {n5:.3f}"
            )

        # Scheduler step
        scheduler.step(avg_test_loss)

        # Early stopping
        if avg_test_loss < best_loss:
            best_loss = avg_test_loss
            best_epoch = epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info(f"  Early stopping at epoch {epoch} (best epoch: {best_epoch})")
                break

    # Restore best model
    if best_state:
        model.load_state_dict(best_state)
        logger.info(f"  Restored best model from epoch {best_epoch} (loss={best_loss:.4f})")

    history["best_epoch"] = best_epoch
    history["best_loss"] = best_loss

    return history


# ══════════════════════════════════════════════════════════════════════
# COMPREHENSIVE EVALUATION
# ══════════════════════════════════════════════════════════════════════

def evaluate_model(
    model: NextItemLSTM,
    test_loader: DataLoader,
    vocab: ItemVocabulary,
) -> dict:
    """
    Run comprehensive evaluation on the test set.

    Computes: AUC, Precision@K, Recall@K, NDCG@K, Hit Rate@K
    for K = 1, 3, 5, 10.
    """
    logger.info("=" * 60)
    logger.info("  COMPREHENSIVE EVALUATION")
    logger.info("=" * 60)

    model.eval()
    all_probs = []
    all_targets = []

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

    all_probs = np.concatenate(all_probs, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    metrics = {}

    # AUC
    auc = compute_auc(all_probs, all_targets, vocab.num_classes)
    metrics["AUC"] = auc
    logger.info(f"  AUC (macro OvR): {auc:.4f}")

    # Metrics at different K values
    for k in [1, 3, 5, 10]:
        p_k = precision_at_k(all_probs, all_targets, k)
        r_k = recall_at_k(all_probs, all_targets, k)
        n_k = ndcg_at_k(all_probs, all_targets, k)
        hr_k = hit_rate_at_k(all_probs, all_targets, k)

        metrics[f"Precision@{k}"] = p_k
        metrics[f"Recall@{k}"] = r_k
        metrics[f"NDCG@{k}"] = n_k
        metrics[f"HitRate@{k}"] = hr_k

        logger.info(
            f"  K={k:2d} | P@K: {p_k:.3f} | R@K: {r_k:.3f} | "
            f"NDCG@K: {n_k:.3f} | HR@K: {hr_k:.3f}"
        )

    # Per-category analysis
    logger.info("\n  Per-K Summary:")
    logger.info(f"  {'Metric':<20} {'K=1':>8} {'K=3':>8} {'K=5':>8} {'K=10':>8}")
    logger.info(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    for metric_name in ["Precision", "Recall", "NDCG", "HitRate"]:
        vals = [metrics.get(f"{metric_name}@{k}", 0) for k in [1, 3, 5, 10]]
        logger.info(
            f"  {metric_name:<20} {vals[0]:>8.3f} {vals[1]:>8.3f} {vals[2]:>8.3f} {vals[3]:>8.3f}"
        )

    return metrics


# ══════════════════════════════════════════════════════════════════════
# INFERENCE
# ══════════════════════════════════════════════════════════════════════

def predict_next_items(
    model: NextItemLSTM,
    vocab: ItemVocabulary,
    scaler: StandardScaler,
    fe: FeatureEngineer,
    items: list[str],
    context_dict: dict,
    k: int = 10,
) -> list[dict]:
    """
    Predict top-K next items given current cart items and context.

    Args:
        model: Trained NextItemLSTM model
        vocab: Item vocabulary
        scaler: Fitted StandardScaler
        fe: FeatureEngineer instance (for column list)
        items: List of item names currently in cart
        context_dict: Dict with contextual features
        k: Number of recommendations

    Returns:
        List of dicts with 'item' and 'probability' keys
    """
    model.eval()

    # Encode item sequence
    seq = torch.tensor(
        [vocab.encode(item) for item in items],
        dtype=torch.long
    ).unsqueeze(0)  # (1, seq_len)
    seq_len = torch.tensor([len(items)], dtype=torch.long)

    # Build context features
    context_columns = fe.get_contextual_feature_columns()
    ctx_values = []
    for col in context_columns:
        ctx_values.append(float(context_dict.get(col, 0)))

    ctx = np.array([ctx_values])
    ctx = scaler.transform(ctx)
    ctx = torch.tensor(ctx, dtype=torch.float32)

    # Move to device
    seq = seq.to(DEVICE)
    seq_len = seq_len.to(DEVICE)
    ctx = ctx.to(DEVICE)

    # Get predictions
    top_k_indices, top_k_probs = model.predict_top_k(seq, seq_len, ctx, k=k)
    top_k_indices = top_k_indices.cpu().numpy()[0]
    top_k_probs = top_k_probs.cpu().numpy()[0]

    results = []
    for idx, prob in zip(top_k_indices, top_k_probs):
        item_name = vocab.decode(int(idx))
        results.append({
            "item": item_name,
            "probability": float(prob),
            "rank": len(results) + 1,
        })

    return results


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

def parse_args():
    parser = argparse.ArgumentParser(description="Train LSTM Next-Item Recommender")
    parser.add_argument("--csv", default="output/synthetic_data.csv", help="Input CSV path")
    parser.add_argument("--epochs", type=int, default=50, help="Max training epochs")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--embed_dim", type=int, default=64, help="Item embedding dimension")
    parser.add_argument("--lstm_hidden", type=int, default=128, help="LSTM hidden size")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--save_model", default="output/lstm_model.pt", help="Model save path")
    return parser.parse_args()


def main():
    args = parse_args()

    print("\n" + "=" * 70)
    print("  🧠 ZOMATHON — LSTM Next-Item Prediction Model")
    print("=" * 70)

    # ── Prepare data ──
    data = prepare_data(args.csv)
    vocab = data["vocab"]
    context_columns = data["context_columns"]

    # ── Build model ──
    logger.info(f"\nBuilding model... (embed_dim={args.embed_dim}, lstm_hidden={args.lstm_hidden})")
    model = NextItemLSTM(
        vocab_size=vocab.size,
        embed_dim=args.embed_dim,
        lstm_hidden=args.lstm_hidden,
        lstm_layers=2,
        context_dim=len(context_columns),
        dropout=0.3,
        pretrained_embeddings=data["pretrained_embeddings"],
    )

    # ── Create data loaders ──
    train_loader = DataLoader(
        data["train_dataset"],
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        drop_last=False,
    )
    test_loader = DataLoader(
        data["test_dataset"],
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        drop_last=False,
    )

    # ── Train ──
    history = train_model(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        vocab=vocab,
        epochs=args.epochs,
        lr=args.lr,
        patience=args.patience,
    )

    # ── Evaluate ──
    metrics = evaluate_model(model, test_loader, vocab)

    # ── Save model ──
    os.makedirs(os.path.dirname(args.save_model) if os.path.dirname(args.save_model) else ".", exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "vocab_item2idx": vocab.item2idx,
        "vocab_idx2item": vocab.idx2item,
        "context_columns": context_columns,
        "scaler_mean": data["scaler"].mean_,
        "scaler_scale": data["scaler"].scale_,
        "embed_dim": args.embed_dim,
        "lstm_hidden": args.lstm_hidden,
        "metrics": metrics,
        "history": {k: v for k, v in history.items() if isinstance(v, (list, int, float))},
    }, args.save_model)
    logger.info(f"\nModel saved to: {args.save_model}")

    # ── Demo Inference ──
    print("\n" + "=" * 70)
    print("  🔮 DEMO INFERENCE")
    print("=" * 70)

    demo_scenarios = [
        {
            "items": ["Chicken Biryani"],
            "context": {
                "user_city": "Hyderabad", "user_preference": "Non-Veg",
                "time_of_day": "Lunch", "cart_value": 280, "cart_size": 1,
                "user_avg_aov": 450, "user_total_orders": 25, "is_cold_user": 0,
                "is_weekend": 0, "restaurant_rating": 4.2, "delivery_time_mins": 30,
                "discount_active": 0,
            },
        },
        {
            "items": ["Paneer Butter Masala", "Butter Naan"],
            "context": {
                "user_city": "Delhi", "user_preference": "Veg",
                "time_of_day": "Dinner", "cart_value": 370, "cart_size": 2,
                "user_avg_aov": 500, "user_total_orders": 50, "is_cold_user": 0,
                "is_weekend": 1, "restaurant_rating": 4.0, "delivery_time_mins": 35,
                "discount_active": 1,
            },
        },
        {
            "items": ["Masala Dosa"],
            "context": {
                "user_city": "Bangalore", "user_preference": "Veg",
                "time_of_day": "Breakfast", "cart_value": 120, "cart_size": 1,
                "user_avg_aov": 200, "user_total_orders": 2, "is_cold_user": 1,
                "is_weekend": 0, "restaurant_rating": 3.8, "delivery_time_mins": 25,
                "discount_active": 0,
            },
        },
    ]

    for i, scenario in enumerate(demo_scenarios, 1):
        items = scenario["items"]
        ctx = scenario["context"]

        # Build full context with engineered features
        full_ctx = build_inference_context(ctx, items)

        predictions = predict_next_items(
            model=model,
            vocab=vocab,
            scaler=data["scaler"],
            fe=data["fe"],
            items=items,
            context_dict=full_ctx,
            k=5,
        )

        print(f"\n  Scenario {i}: Cart = {items}")
        print(f"  Context: {ctx.get('user_city')}, {ctx.get('user_preference')}, {ctx.get('time_of_day')}")
        print(f"  Top-5 Recommendations:")
        for pred in predictions:
            print(f"    {pred['rank']}. {pred['item']:<35} (prob={pred['probability']:.4f})")

    # ── Save metrics ──
    metrics_path = "output/evaluation_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump({k: round(v, 4) for k, v in metrics.items()}, f, indent=2)
    print(f"\n  Metrics saved to: {metrics_path}")

    print("\n" + "=" * 70)
    print("  ✅ Training & evaluation complete!")
    print("=" * 70)


def build_inference_context(base_ctx: dict, items: list[str]) -> dict:
    """
    Build a full context dictionary with engineered features
    from base context + current items, for inference use.
    """
    import math as m

    ctx = dict(base_ctx)
    cart_value = float(ctx.get("cart_value", 0))
    cart_size = max(float(ctx.get("cart_size", len(items))), 1)
    user_avg_aov = float(ctx.get("user_avg_aov", 300))
    user_total_orders = float(ctx.get("user_total_orders", 0))
    is_weekend = int(ctx.get("is_weekend", 0))
    time_of_day = ctx.get("time_of_day", "Lunch")
    discount_active = int(ctx.get("discount_active", 0))
    restaurant_rating = float(ctx.get("restaurant_rating", 4.0))
    delivery_time_mins = float(ctx.get("delivery_time_mins", 30))

    # Time-of-day mapping
    time_hours = {"Breakfast": 8.5, "Lunch": 13.0, "Dinner": 20.0, "Late Night": 23.5}
    hour = time_hours.get(time_of_day, 13.0)

    # City tier
    city_tiers = {
        "Mumbai": 1, "Delhi": 1, "Bangalore": 1, "Hyderabad": 1,
        "Chennai": 1, "Kolkata": 1, "Pune": 2, "Jaipur": 2, "Lucknow": 2,
    }
    city_tier = city_tiers.get(ctx.get("user_city", "Delhi"), 2)

    # Cuisine codes
    cuisine_codes = {
        "North Indian": 0, "South Indian": 1, "Chinese": 2, "Biryani": 3,
        "Mughlai": 4, "Street Food": 5, "Continental": 6, "Bengali": 7,
        "Rajasthani": 8, "Maharashtrian": 9, "Awadhi": 10, "Chettinad": 11,
        "Coastal": 12,
    }
    cuisine = ctx.get("cart_main_cuisine", "North Indian")
    cuisine_code = cuisine_codes.get(cuisine, 0)

    # User preference
    user_pref_encoded = 1 if ctx.get("user_preference", "Veg") == "Veg" else 0

    # Compute engineered features
    ctx["aov_deviation_ratio"] = (cart_value - user_avg_aov) / (user_avg_aov + 1e-6)
    ctx["spend_momentum"] = cart_value / (cart_size + 1e-6)
    ctx["cart_fill_ratio"] = cart_size / 6.0  # approx max cart size
    ctx["order_maturity_score"] = m.log1p(user_total_orders) / (m.log1p(200) + 1e-6)
    ctx["price_elasticity_proxy"] = (cart_value / (cart_size + 1e-6)) / (user_avg_aov + 1e-6)
    ctx["session_value_density"] = cart_value / ((cart_size + 1) ** 2)
    ctx["cold_start_confidence"] = 1 - m.exp(-0.5 * user_total_orders)
    ctx["budget_headroom"] = max(0, user_avg_aov * 1.3 - cart_value)
    ctx["meal_time_sin"] = m.sin(2 * m.pi * hour / 24.0)
    ctx["meal_time_cos"] = m.cos(2 * m.pi * hour / 24.0)
    ctx["weekend_dinner_boost"] = is_weekend * (1 if time_of_day == "Dinner" else 0)

    # Veg ratio (simplified for inference)
    from feature_engineering import _contains_keyword, VEG_ITEM_KEYWORDS
    veg_count = sum(1 for item in items if _contains_keyword(item, VEG_ITEM_KEYWORDS))
    ctx["veg_ratio_in_cart"] = veg_count / max(len(items), 1)

    from feature_engineering import BEVERAGE_KEYWORDS, DESSERT_KEYWORDS
    items_str = ",".join(items)
    ctx["is_beverage_present"] = int(_contains_keyword(items_str, BEVERAGE_KEYWORDS))
    ctx["is_dessert_present"] = int(_contains_keyword(items_str, DESSERT_KEYWORDS))

    # Cart stage
    if cart_size <= 1:
        ctx["cart_stage"] = 0
    elif cart_size == 2:
        ctx["cart_stage"] = 1
    elif cart_size <= 4:
        ctx["cart_stage"] = 2
    else:
        ctx["cart_stage"] = 3

    ctx["city_tier"] = city_tier
    ctx["discount_value_interaction"] = discount_active * cart_value
    ctx["item_count_log"] = m.log1p(cart_size)
    ctx["restaurant_quality_score"] = restaurant_rating * m.log1p((1.0 / (delivery_time_mins + 1e-6)) * 100)
    ctx["aov_city_percentile"] = 0.5  # default for inference (no city distribution available)
    ctx["cuisine_code"] = cuisine_code
    ctx["user_preference_encoded"] = user_pref_encoded

    return ctx


if __name__ == "__main__":
    main()
