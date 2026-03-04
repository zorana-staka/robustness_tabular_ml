from __future__ import annotations

# ===============================
# Standard library
# ===============================
from dataclasses import dataclass
from typing import List

# ===============================
# Third-party
# ===============================
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# Configuration
# ============================================================

@dataclass
class FTTransformerConfig:
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 3
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 512
    epochs: int = 30
    patience: int = 5
    device: str = "cpu"


# ============================================================
# FT-Transformer Core
# ============================================================

class FTTransformer(nn.Module):
    def __init__(
        self,
        n_num: int,
        cat_cardinalities: List[int],
        cfg: FTTransformerConfig,
    ):
        super().__init__()

        self.cfg = cfg
        self.n_num = n_num
        self.cat_cardinalities = cat_cardinalities

        d = cfg.d_model

        # Numeric projection
        if n_num > 0:
            self.num_proj = nn.Linear(n_num, d)
        else:
            self.num_proj = None

        # Categorical embeddings
        self.cat_embeddings = nn.ModuleList()
        for card in cat_cardinalities:
            emb = nn.Embedding(card, d)
            self.cat_embeddings.append(emb)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=cfg.n_heads,
            dim_feedforward=d * 4,
            dropout=cfg.dropout,
            batch_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=cfg.n_layers,
        )

        # Classification head
        self.head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 1),
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor):
        tokens = []

        # Numeric token
        if self.num_proj is not None:
            num_token = self.num_proj(x_num).unsqueeze(1)
            tokens.append(num_token)

        # Categorical tokens
        for i, emb in enumerate(self.cat_embeddings):
            cat_token = emb(x_cat[:, i]).unsqueeze(1)
            tokens.append(cat_token)

        x = torch.cat(tokens, dim=1)

        x = self.encoder(x)

        # Mean pooling across tokens
        x = x.mean(dim=1)

        logits = self.head(x).squeeze(-1)

        return logits


# ============================================================
# Wrapper Class (Sklearn-like Interface)
# ============================================================

class FTTransformerClassifier:

    def __init__(
        self,
        n_num: int,
        cat_cardinalities: List[int],
        cfg: FTTransformerConfig,
    ):
        self.cfg = cfg
        self.device = torch.device(cfg.device)

        self.model = FTTransformer(
            n_num=n_num,
            cat_cardinalities=cat_cardinalities,
            cfg=cfg,
        ).to(self.device)

    # --------------------------------------------------------

    def fit(self, X_num: np.ndarray, X_cat: np.ndarray, y: np.ndarray):

        X_num = torch.tensor(X_num, dtype=torch.float32)
        X_cat = torch.tensor(X_cat, dtype=torch.long)
        y = torch.tensor(y, dtype=torch.float32)

        dataset = TensorDataset(X_num, X_cat, y)
        loader = DataLoader(
            dataset,
            batch_size=self.cfg.batch_size,
            shuffle=True,
        )

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
        )

        criterion = nn.BCEWithLogitsLoss()

        best_loss = float("inf")
        patience_counter = 0

        for epoch in range(self.cfg.epochs):
            self.model.train()
            total_loss = 0.0

            for xb_num, xb_cat, yb in loader:
                xb_num = xb_num.to(self.device)
                xb_cat = xb_cat.to(self.device)
                yb = yb.to(self.device)

                optimizer.zero_grad()
                logits = self.model(xb_num, xb_cat)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

                total_loss += loss.item() * len(yb)

            avg_loss = total_loss / len(dataset)

            # Early stopping (simple training-loss based)
            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.cfg.patience:
                    break

    # --------------------------------------------------------

    def predict_proba(self, X_num: np.ndarray, X_cat: np.ndarray):

        self.model.eval()

        X_num = torch.tensor(X_num, dtype=torch.float32).to(self.device)
        X_cat = torch.tensor(X_cat, dtype=torch.long).to(self.device)

        with torch.no_grad():
            logits = self.model(X_num, X_cat)
            probs = torch.sigmoid(logits)

        probs = probs.cpu().numpy()

        # Return sklearn-like format
        return np.vstack([1 - probs, probs]).T

    # --------------------------------------------------------

    def predict(self, X_num: np.ndarray, X_cat: np.ndarray):

        probs = self.predict_proba(X_num, X_cat)[:, 1]
        return (probs >= 0.5).astype(int)