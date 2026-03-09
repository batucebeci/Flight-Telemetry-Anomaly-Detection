"""PyTorch sequence models (LSTM-AE + Transformer)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .anomaly_detection import AnomalyResult, _attach_results, _normalize_scores
from .config import CONFIG
from .logger import get_logger
from .optional_deps import require


log = get_logger(__name__)


@dataclass
class SequenceModelConfig:
    sequence_length: int = 32
    hidden_size: int = 64
    num_layers: int = 2
    epochs: int = 30
    batch_size: int = 64
    learning_rate: float = 1e-3
    dropout: float = 0.1
    device: str = "cpu"


def _make_sequences(matrix: np.ndarray, seq_len: int) -> np.ndarray:
    """Build overlapping windows of length ``seq_len`` from a row-major matrix."""
    n, d = matrix.shape
    if n < seq_len:
        seq_len = max(2, n)
    sequences = np.stack([matrix[i : i + seq_len] for i in range(n - seq_len + 1)])
    return sequences


def _spread_errors(per_seq_errors: np.ndarray, seq_len: int, total: int) -> np.ndarray:
    """Map per-sequence reconstruction error back to per-row error (mean of overlapping windows)."""
    rows = np.zeros(total, dtype=float)
    counts = np.zeros(total, dtype=float)
    for i, err in enumerate(per_seq_errors):
        rows[i : i + seq_len] += err
        counts[i : i + seq_len] += 1
    counts[counts == 0] = 1.0
    return rows / counts


def _build_lstm_autoencoder(input_size: int, cfg: SequenceModelConfig):
    torch = require("torch")
    nn = torch.nn

    class LSTMAutoencoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.LSTM(input_size, cfg.hidden_size, cfg.num_layers,
                                   batch_first=True, dropout=cfg.dropout if cfg.num_layers > 1 else 0)
            self.decoder = nn.LSTM(cfg.hidden_size, cfg.hidden_size, cfg.num_layers,
                                   batch_first=True, dropout=cfg.dropout if cfg.num_layers > 1 else 0)
            self.output = nn.Linear(cfg.hidden_size, input_size)

        def forward(self, x):
            _, (h, _) = self.encoder(x)
            seq_len = x.size(1)
            decoded_input = h[-1].unsqueeze(1).repeat(1, seq_len, 1)
            decoded, _ = self.decoder(decoded_input)
            return self.output(decoded)

    return LSTMAutoencoder()


def _build_transformer(input_size: int, cfg: SequenceModelConfig):
    torch = require("torch")
    nn = torch.nn

    class TransformerAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_proj = nn.Linear(input_size, cfg.hidden_size)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=cfg.hidden_size,
                nhead=max(1, cfg.hidden_size // 16),
                dim_feedforward=cfg.hidden_size * 2,
                dropout=cfg.dropout,
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=cfg.num_layers)
            self.decoder = nn.Linear(cfg.hidden_size, input_size)

        def forward(self, x):
            h = self.input_proj(x)
            h = self.encoder(h)
            return self.decoder(h)

    return TransformerAE()


def _train_and_score(
    model_factory,
    feature_matrix: np.ndarray,
    cfg: SequenceModelConfig,
) -> np.ndarray:
    """Generic train/score loop used by both LSTM AE and Transformer."""
    torch = require("torch")
    device = torch.device(cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu")

    sequences = _make_sequences(feature_matrix, cfg.sequence_length)
    seq_len = sequences.shape[1]
    model = model_factory(feature_matrix.shape[1], cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    loss_fn = torch.nn.MSELoss(reduction="none")
    x = torch.tensor(sequences, dtype=torch.float32, device=device)

    model.train()
    for epoch in range(cfg.epochs):
        perm = torch.randperm(x.size(0))
        total = 0.0
        for i in range(0, x.size(0), cfg.batch_size):
            batch = x[perm[i : i + cfg.batch_size]]
            optimizer.zero_grad()
            out = model(batch)
            loss = loss_fn(out, batch).mean()
            loss.backward()
            optimizer.step()
            total += loss.item()
        if (epoch + 1) % max(1, cfg.epochs // 5) == 0:
            log.info("epoch %d/%d loss=%.4f", epoch + 1, cfg.epochs, total)

    model.eval()
    with torch.no_grad():
        recon = model(x).cpu().numpy()
    per_seq_err = ((sequences - recon) ** 2).mean(axis=(1, 2))
    return _spread_errors(per_seq_err, seq_len, len(feature_matrix))


def detect_lstm_autoencoder(
    df: pd.DataFrame,
    feature_matrix: np.ndarray,
    contamination: float | None = None,
    sequence_length: int = 32,
    epochs: int = 30,
    feature_columns: list[str] | None = None,
) -> AnomalyResult:
    contamination = contamination or CONFIG.models.contamination
    cfg = SequenceModelConfig(sequence_length=sequence_length, epochs=epochs)
    errors = _train_and_score(_build_lstm_autoencoder, feature_matrix, cfg)
    threshold = float(np.quantile(errors, 1 - contamination))
    is_anomaly = (errors >= threshold).astype(int)
    scores = _normalize_scores(errors, invert=False)
    return _attach_results(
        df, "LSTM Autoencoder", is_anomaly, scores,
        estimator=None, feature_columns=feature_columns,
        train_meta={"threshold": threshold, "sequence_length": cfg.sequence_length},
    )


def detect_transformer(
    df: pd.DataFrame,
    feature_matrix: np.ndarray,
    contamination: float | None = None,
    sequence_length: int = 32,
    epochs: int = 30,
    feature_columns: list[str] | None = None,
) -> AnomalyResult:
    contamination = contamination or CONFIG.models.contamination
    cfg = SequenceModelConfig(sequence_length=sequence_length, epochs=epochs)
    errors = _train_and_score(_build_transformer, feature_matrix, cfg)
    threshold = float(np.quantile(errors, 1 - contamination))
    is_anomaly = (errors >= threshold).astype(int)
    scores = _normalize_scores(errors, invert=False)
    return _attach_results(
        df, "Transformer", is_anomaly, scores,
        estimator=None, feature_columns=feature_columns,
        train_meta={"threshold": threshold, "sequence_length": cfg.sequence_length},
    )
