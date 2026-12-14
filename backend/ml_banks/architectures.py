"""
Three distinct bank-specific PyTorch neural architectures + shared ablation baseline:
- SBI: SBIGRUSequenceModel (GRU sequence model over retail account history; next-tx SSL pretraining)
- AXIS: AXISTransformerTCNModel (Dilated TCN + Transformer encoder for bursty digital users; contrastive SSL)
- IOB: IOBAutoencoderClassifier (Reconstruction Autoencoder + small classification head; recon SSL)
- ABLATION: SharedSingleMLPModel (Single shared baseline model for paper comparison only)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .feature_pipeline import SEQ_LEN, STEP_DIM, SUMMARY_DIM


class SBIGRUSequenceModel(nn.Module):
    """SBI: GRU sequence encoder over account transaction sequence + summary."""

    model_family = "SBI_GRU"

    def __init__(self, step_dim: int = STEP_DIM, summary_dim: int = SUMMARY_DIM, hidden_dim: int = 48):
        super().__init__()
        self.gru = nn.GRU(
            input_size=step_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1,
        )
        # SSL head: predicts next transaction log-amount (1) + channel flags (4)
        self.ssl_next_head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Linear(32, 5),
        )
        # Supervised classification head over [GRU last hidden, summary]
        self.cls_head = nn.Sequential(
            nn.Linear(hidden_dim + summary_dim, 32),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(32, 1),
        )

    def forward_pretrain(self, seq: torch.Tensor) -> torch.Tensor:
        # Encode history steps 0..SEQ_LEN-2 and predict step SEQ_LEN-1 attributes [amt, upi, imps, neft, cash]
        hist = seq[:, :-1, :]
        out, _ = self.gru(hist)
        last_h = out[:, -1, :]
        return self.ssl_next_head(last_h)

    def forward_logits(self, seq: torch.Tensor, summary: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(seq)
        last_h = out[:, -1, :]
        feat = torch.cat([last_h, summary], dim=-1)
        return self.cls_head(feat).squeeze(-1)


class AXISTransformerTCNModel(nn.Module):
    """AXIS: Dilated TCN + Transformer encoder tailored for bursty digital & UPI activity."""

    model_family = "AXIS_TRANSFORMER_TCN"

    def __init__(self, step_dim: int = STEP_DIM, summary_dim: int = SUMMARY_DIM, d_model: int = 48):
        super().__init__()
        self.in_proj = nn.Linear(step_dim, d_model)
        self.tcn1 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, dilation=1)
        self.tcn2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=2, dilation=2)
        self.pos_emb = nn.Parameter(torch.zeros(1, SEQ_LEN, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=96,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        # Contrastive SSL projection head
        self.proj_head = nn.Sequential(
            nn.Linear(d_model, 48),
            nn.GELU(),
            nn.Linear(48, 32),
        )
        self.cls_head = nn.Sequential(
            nn.Linear(d_model + summary_dim, 32),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(32, 1),
        )

    def encode_seq(self, seq: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.in_proj(seq))  # [B, T, D]
        xt = x.transpose(1, 2)  # [B, D, T]
        xt = xt + F.gelu(self.tcn1(xt))
        xt = xt + F.gelu(self.tcn2(xt))
        x = xt.transpose(1, 2) + self.pos_emb[:, : seq.size(1), :]
        x = self.transformer(x)
        # Combine last step (candidate tx) with mean pooled burst context
        return 0.6 * x[:, -1, :] + 0.4 * x.mean(dim=1)

    def forward_contrastive_proj(self, seq: torch.Tensor) -> torch.Tensor:
        z = self.encode_seq(seq)
        return F.normalize(self.proj_head(z), dim=-1)

    def forward_logits(self, seq: torch.Tensor, summary: torch.Tensor) -> torch.Tensor:
        z = self.encode_seq(seq)
        feat = torch.cat([z, summary], dim=-1)
        return self.cls_head(feat).squeeze(-1)


class IOBAutoencoderClassifier(nn.Module):
    """IOB: Autoencoder anomaly detector (reconstruction SSL) + neural classification head."""

    model_family = "IOB_AUTOENCODER_HEAD"

    def __init__(self, step_dim: int = STEP_DIM, summary_dim: int = SUMMARY_DIM, latent_dim: int = 12):
        super().__init__()
        self.in_dim = step_dim * 2 + summary_dim  # [mean_hist, last_step, summary]
        self.encoder = nn.Sequential(
            nn.Linear(self.in_dim, 32),
            nn.GELU(),
            nn.Linear(32, latent_dim),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.GELU(),
            nn.Linear(32, self.in_dim),
        )
        # Classification head consumes [latent_z (12), recon_mse (1), summary (12)]
        self.cls_head = nn.Sequential(
            nn.Linear(latent_dim + 1 + summary_dim, 24),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(24, 1),
        )

    def _build_vec(self, seq: torch.Tensor, summary: torch.Tensor) -> torch.Tensor:
        mean_hist = seq[:, :-1, :].mean(dim=1)
        last_step = seq[:, -1, :]
        return torch.cat([mean_hist, last_step, summary], dim=-1)

    def forward_reconstruct(self, seq: torch.Tensor, summary: torch.Tensor):
        x = self._build_vec(seq, summary)
        z = self.encoder(x)
        x_hat = self.decoder(z)
        recon_mse = ((x - x_hat) ** 2).mean(dim=-1, keepdim=True)
        return x, x_hat, z, recon_mse

    def forward_logits(self, seq: torch.Tensor, summary: torch.Tensor) -> torch.Tensor:
        _, _, z, recon_mse = self.forward_reconstruct(seq, summary)
        feat = torch.cat([z, torch.clamp(recon_mse, 0.0, 20.0), summary], dim=-1)
        return self.cls_head(feat).squeeze(-1)


class SharedSingleBaselineModel(nn.Module):
    """Single shared cross-bank ablation baseline for research comparison ONLY."""

    model_family = "SHARED_MLP_BASELINE"

    def __init__(self, step_dim: int = STEP_DIM, summary_dim: int = SUMMARY_DIM):
        super().__init__()
        in_dim = step_dim + summary_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, 48),
            nn.ReLU(),
            nn.Linear(48, 24),
            nn.ReLU(),
            nn.Linear(24, 1),
        )

    def forward_logits(self, seq: torch.Tensor, summary: torch.Tensor) -> torch.Tensor:
        x = torch.cat([seq[:, -1, :], summary], dim=-1)
        return self.net(x).squeeze(-1)


def create_bank_architecture(bank: str) -> nn.Module:
    b = bank.strip().upper()
    if b == "SBI":
        return SBIGRUSequenceModel()
    if b == "AXIS":
        return AXISTransformerTCNModel()
    if b == "IOB":
        return IOBAutoencoderClassifier()
    raise ValueError(f"Unsupported bank architecture: {bank}")
