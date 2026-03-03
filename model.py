"""
LSTM Next-Item Prediction Model for Zomathon.

Architecture:
- FastText-style item embeddings (trainable, initialized with co-occurrence)
- Bidirectional LSTM (2 layers, 128 units) for item sequence encoding
- Context MLP for 22+ engineered features
- Fusion layer → Dense → Softmax over item vocabulary

Classes:
    ItemVocabulary: Manages item-to-index mapping
    FastTextEmbedder: Trains lightweight item embeddings from sequences
    NextItemLSTM: The main PyTorch model
    RecommendationDataset: PyTorch Dataset for training
"""

import logging
import numpy as np
import pandas as pd
from collections import Counter
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────
# Item Vocabulary
# ──────────────────────────────────────────────────────────────────────

class ItemVocabulary:
    """Manages bidirectional mapping between item names and integer indices."""

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"

    def __init__(self):
        self.item2idx = {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}
        self.idx2item = {0: self.PAD_TOKEN, 1: self.UNK_TOKEN}
        self._next_idx = 2

    def build_from_data(self, df: pd.DataFrame):
        """Build vocabulary from the items and next_recommendation columns."""
        all_items = set()
        for items_str in df["items"]:
            all_items.update(items_str.split(","))
        all_items.update(df["next_recommendation"].unique())

        # Sort for deterministic ordering
        for item in sorted(all_items):
            item = item.strip()
            if item and item not in self.item2idx:
                self.item2idx[item] = self._next_idx
                self.idx2item[self._next_idx] = item
                self._next_idx += 1

        logger.info(f"[Vocabulary] Built with {len(self.item2idx)} items (incl. PAD, UNK)")

    def encode(self, item_name: str) -> int:
        """Convert item name to index."""
        return self.item2idx.get(item_name.strip(), self.item2idx[self.UNK_TOKEN])

    def decode(self, idx: int) -> str:
        """Convert index to item name."""
        return self.idx2item.get(idx, self.UNK_TOKEN)

    def encode_sequence(self, items_str: str) -> list[int]:
        """Convert comma-separated items string to list of indices."""
        return [self.encode(item) for item in items_str.split(",")]

    @property
    def size(self) -> int:
        return len(self.item2idx)

    @property
    def num_classes(self) -> int:
        """Number of predictable classes (excludes PAD)."""
        return len(self.item2idx)


# ──────────────────────────────────────────────────────────────────────
# FastText-style Embeddings (co-occurrence based initialization)
# ──────────────────────────────────────────────────────────────────────

class FastTextEmbedder:
    """
    Lightweight FastText-style embedder that learns item representations
    from co-occurrence patterns in cart sequences.

    Uses skip-gram style window to build co-occurrence matrix,
    then applies SVD for initial embeddings (faster than training word2vec).
    """

    def __init__(self, embed_dim: int = 64, window_size: int = 3):
        self.embed_dim = embed_dim
        self.window_size = window_size
        self.embeddings: Optional[np.ndarray] = None

    def train(self, df: pd.DataFrame, vocab: ItemVocabulary) -> np.ndarray:
        """
        Train embeddings from item sequences using SVD on co-occurrence matrix.

        This is a FastText-inspired approach:
        1. Build co-occurrence matrix from cart sequences
        2. Apply SVD to get dense embeddings
        3. Normalize embeddings
        """
        vocab_size = vocab.size
        cooccurrence = np.zeros((vocab_size, vocab_size), dtype=np.float32)

        # Build co-occurrence from all sessions
        # Group by session_id and reconstruct full sequences
        sessions = {}
        for _, row in df.iterrows():
            sid = row["session_id"]
            items = row["items"].split(",")
            next_item = row["next_recommendation"]
            full_seq = items + [next_item]
            # Keep the longest sequence per session
            if sid not in sessions or len(full_seq) > len(sessions[sid]):
                sessions[sid] = full_seq

        # Populate co-occurrence with distance-weighted counts
        for seq in sessions.values():
            indices = [vocab.encode(item) for item in seq]
            for i, idx_i in enumerate(indices):
                for j in range(max(0, i - self.window_size), min(len(indices), i + self.window_size + 1)):
                    if i != j:
                        idx_j = indices[j]
                        distance = abs(i - j)
                        weight = 1.0 / distance  # Closer items get higher weight
                        cooccurrence[idx_i, idx_j] += weight

        # Apply log transform to dampen high-frequency pairs
        cooccurrence = np.log1p(cooccurrence)

        # SVD to get dense embeddings
        try:
            U, S, _ = np.linalg.svd(cooccurrence, full_matrices=False)
            # Take top embed_dim components, weight by sqrt(singular values)
            dim = min(self.embed_dim, U.shape[1])
            self.embeddings = U[:, :dim] * np.sqrt(S[:dim])

            # Pad to embed_dim if necessary
            if dim < self.embed_dim:
                padding = np.random.randn(vocab_size, self.embed_dim - dim) * 0.01
                self.embeddings = np.concatenate([self.embeddings, padding], axis=1)
        except np.linalg.LinAlgError:
            logger.warning("[FastText] SVD failed, using random initialization")
            self.embeddings = np.random.randn(vocab_size, self.embed_dim) * 0.1

        # L2 normalize
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True) + 1e-8
        self.embeddings = self.embeddings / norms

        # Zero out PAD embedding
        self.embeddings[0] = 0.0

        logger.info(f"[FastText] Trained embeddings: shape={self.embeddings.shape}")
        return self.embeddings


# ──────────────────────────────────────────────────────────────────────
# PyTorch Dataset
# ──────────────────────────────────────────────────────────────────────

class RecommendationDataset(Dataset):
    """
    PyTorch Dataset for next-item prediction.

    Each sample contains:
    - item_seq: Tensor of item indices (variable length, padded)
    - context: Tensor of contextual features (fixed size)
    - target: Integer index of the next item
    """

    def __init__(self, df: pd.DataFrame, vocab: ItemVocabulary, context_columns: list[str]):
        self.vocab = vocab
        self.context_columns = context_columns

        # Encode sequences
        self.sequences = []
        self.contexts = []
        self.targets = []

        for _, row in df.iterrows():
            seq = vocab.encode_sequence(row["items"])
            target = vocab.encode(row["next_recommendation"])

            # Context features
            ctx = [float(row[col]) for col in context_columns]

            self.sequences.append(torch.tensor(seq, dtype=torch.long))
            self.contexts.append(torch.tensor(ctx, dtype=torch.float32))
            self.targets.append(target)

        self.targets = torch.tensor(self.targets, dtype=torch.long)
        logger.info(f"[Dataset] Created with {len(self.sequences)} samples")

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.contexts[idx], self.targets[idx]


def collate_fn(batch):
    """Custom collate function to pad variable-length sequences."""
    sequences, contexts, targets = zip(*batch)
    # Pad sequences
    padded_seqs = pad_sequence(sequences, batch_first=True, padding_value=0)
    seq_lengths = torch.tensor([len(s) for s in sequences], dtype=torch.long)
    contexts = torch.stack(contexts)
    targets = torch.stack(targets)
    return padded_seqs, seq_lengths, contexts, targets


# ──────────────────────────────────────────────────────────────────────
# LSTM Model
# ──────────────────────────────────────────────────────────────────────

class NextItemLSTM(nn.Module):
    """
    Bidirectional LSTM model for next-item prediction.

    Architecture:
        Item Embeddings (FastText init) → BiLSTM(2 layers) → Last hidden
        Context Features → Dense(64) → ReLU → BatchNorm
        [LSTM output ⊕ Context] → Dense(128) → ReLU → Dropout → Dense(vocab)
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        lstm_hidden: int = 128,
        lstm_layers: int = 2,
        context_dim: int = 22,
        dropout: float = 0.3,
        pretrained_embeddings: Optional[np.ndarray] = None,
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.lstm_hidden = lstm_hidden

        # Item embedding layer (optionally initialized with FastText)
        self.item_embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=0,
        )
        if pretrained_embeddings is not None:
            self.item_embedding.weight.data.copy_(
                torch.from_numpy(pretrained_embeddings).float()
            )
            logger.info("[Model] Loaded pretrained FastText embeddings")

        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0,
        )

        # Context feature encoder
        self.context_encoder = nn.Sequential(
            nn.Linear(context_dim, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(dropout * 0.5),
        )

        # Fusion and classifier
        fusion_dim = lstm_hidden * 2 + 64  # BiLSTM output + context
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, vocab_size),
        )

        # Label smoothing cross entropy
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1, ignore_index=0)

    def forward(
        self,
        item_seq: torch.Tensor,        # (batch, seq_len)
        seq_lengths: torch.Tensor,      # (batch,)
        context: torch.Tensor,          # (batch, context_dim)
    ) -> torch.Tensor:
        """
        Forward pass.

        Returns logits of shape (batch, vocab_size).
        """
        batch_size = item_seq.size(0)

        # Embed items
        embedded = self.item_embedding(item_seq)  # (batch, seq_len, embed_dim)

        # Pack padded sequences for efficient LSTM processing
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, seq_lengths.cpu().clamp(min=1), batch_first=True, enforce_sorted=False
        )

        # LSTM
        lstm_out, (hidden, _) = self.lstm(packed)

        # Use last hidden state from both directions
        # hidden shape: (num_layers * 2, batch, hidden)
        # Take the last layer's forward and backward hidden states
        forward_hidden = hidden[-2]   # (batch, hidden)
        backward_hidden = hidden[-1]  # (batch, hidden)
        lstm_repr = torch.cat([forward_hidden, backward_hidden], dim=1)  # (batch, hidden*2)

        # Encode context features
        ctx_repr = self.context_encoder(context)  # (batch, 64)

        # Fuse LSTM + context
        fused = torch.cat([lstm_repr, ctx_repr], dim=1)  # (batch, hidden*2 + 64)

        # Classify
        logits = self.classifier(fused)  # (batch, vocab_size)

        return logits

    def predict_top_k(
        self,
        item_seq: torch.Tensor,
        seq_lengths: torch.Tensor,
        context: torch.Tensor,
        k: int = 10,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Get top-K predictions with probability scores.

        Returns:
            (top_k_indices, top_k_probabilities) each of shape (batch, k)
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(item_seq, seq_lengths, context)
            probs = torch.softmax(logits, dim=-1)
            # Zero out PAD and UNK probabilities
            probs[:, 0] = 0  # PAD
            probs[:, 1] = 0  # UNK
            top_k_probs, top_k_indices = torch.topk(probs, k, dim=-1)
        return top_k_indices, top_k_probs
