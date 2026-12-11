#!/usr/bin/env python3
"""
Step 5: Fully Convolutional Siamese U-Net (FC-Siam-diff, Daudt et al., 2018b)
for Methods C1 (from scratch) and C2 (OSCD-pretrained transfer learning).

Features:
- Shared 4-level encoder applied to Date 1 (x1) and Date 2 (x2).
- Absolute feature difference |f1 - f2| passed through skip connections to U-Net decoder.
- Weighted BCE + soft Dice loss strictly ignoring Uncertain (gt == 2) pixels.
- Supports 3-seed training, label-budget subsets (25%, 50%, 100% for Experiment E4),
  and loading pretrained encoder weights for C2 transfer learning.
"""

from __future__ import annotations
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class FCSiamDiff(nn.Module):
    """Fully Convolutional Siamese Difference U-Net (Daudt et al., 2018b)."""

    def __init__(self, in_channels: int = 10, base: int = 32):
        super().__init__()
        self.in_channels = in_channels
        # Shared Siamese Encoder
        self.enc1 = ConvBlock(in_channels, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.enc4 = ConvBlock(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)

        # Decoder operating on |f1 - f2| skip connections
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(base * 8, base * 4)

        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base * 4, base * 2)

        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base * 2, base)

        self.head = nn.Conv2d(base, 1, kernel_size=1)

    def encode(self, x):
        f1 = self.enc1(x)
        f2 = self.enc2(self.pool(f1))
        f3 = self.enc3(self.pool(f2))
        f4 = self.enc4(self.pool(f3))
        return f1, f2, f3, f4

    def forward(self, x1, x2):
        a1, a2, a3, a4 = self.encode(x1)
        b1, b2, b3, b4 = self.encode(x2)

        d4 = torch.abs(a4 - b4)
        d3 = torch.abs(a3 - b3)
        d2 = torch.abs(a2 - b2)
        d1 = torch.abs(a1 - b1)

        u3 = self.dec3(torch.cat([self.up3(d4), d3], dim=1))
        u2 = self.dec2(torch.cat([self.up2(u3), d2], dim=1))
        u1 = self.dec1(torch.cat([self.up1(u2), d1], dim=1))
        return self.head(u1).squeeze(1)  # (B, H, W) logits


class MaskedBCEDiceLoss(nn.Module):
    """Weighted BCE + soft Dice loss ignoring Uncertain pixels (target == 2)."""

    def __init__(self, pos_weight: float = 4.0):
        super().__init__()
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        valid = (target != 2).float()
        y = (target == 1).float()

        pw = torch.tensor(self.pos_weight, device=logits.device, dtype=logits.dtype)
        bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pw, reduction="none")
        bce_loss = (bce * valid).sum() / (valid.sum() + 1e-6)

        probs = torch.sigmoid(logits) * valid
        y_m = y * valid
        inter = (probs * y_m).sum()
        dice_loss = 1.0 - (2.0 * inter + 1.0) / (probs.sum() + y_m.sum() + 1.0)
        return 0.5 * bce_loss + 0.5 * dice_loss


class ChangePairDataset(Dataset):
    def __init__(self, samples: list[dict], augment: bool = False):
        self.samples = samples
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        x1 = s["before"].copy()  # (C, H, W)
        x2 = s["after"].copy()
        y = s["mask"].copy()     # (H, W) int64 {0, 1, 2}

        if self.augment:
            # Random horizontal / vertical flips and 90-deg rotations (geometrically exact)
            if random.random() < 0.5:
                x1 = np.flip(x1, axis=2).copy()
                x2 = np.flip(x2, axis=2).copy()
                y = np.flip(y, axis=1).copy()
            if random.random() < 0.5:
                x1 = np.flip(x1, axis=1).copy()
                x2 = np.flip(x2, axis=1).copy()
                y = np.flip(y, axis=0).copy()
            k = random.randint(0, 3)
            if k > 0:
                x1 = np.rot90(x1, k, axes=(1, 2)).copy()
                x2 = np.rot90(x2, k, axes=(1, 2)).copy()
                y = np.rot90(y, k, axes=(0, 1)).copy()

        return torch.from_numpy(x1), torch.from_numpy(x2), torch.from_numpy(y.astype(np.int64))


def train_siamese_model(
    train_samples: list[dict],
    val_samples: list[dict],
    in_channels: int,
    seed: int = 42,
    epochs: int = 40,
    lr: float = 1e-3,
    batch_size: int = 4,
    pretrained_ckpt: Path | None = None,
) -> tuple[FCSiamDiff, dict]:
    set_seed(seed)
    device = get_device()
    model = FCSiamDiff(in_channels=in_channels, base=32).to(device)

    if pretrained_ckpt is not None and pretrained_ckpt.exists():
        state = torch.load(pretrained_ckpt, map_location=device, weights_only=True)
        # Load matching layers (allows seamless transfer even if channel count differs slightly)
        own = model.state_dict()
        matched = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
        own.update(matched)
        model.load_state_dict(own)

    train_loader = DataLoader(ChangePairDataset(train_samples, augment=True), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(ChangePairDataset(val_samples, augment=False), batch_size=batch_size, shuffle=False)

    # Estimate class imbalance weight on training masks
    pos_px = sum(int((s["mask"] == 1).sum()) for s in train_samples)
    neg_px = sum(int((s["mask"] == 0).sum()) for s in train_samples)
    pos_weight = float(np.clip(neg_px / max(pos_px, 1), 1.5, 12.0))

    criterion = MaskedBCEDiceLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val = float("inf")
    best_state = None
    history = {"train_loss": [], "val_loss": []}

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for x1, x2, y in train_loader:
            x1, x2, y = x1.to(device), x2.to(device), y.to(device)
            opt.zero_grad()
            loss = criterion(model(x1, x2), y)
            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * len(x1)
        tr_loss /= max(len(train_samples), 1)
        sched.step()

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for x1, x2, y in val_loader:
                x1, x2, y = x1.to(device), x2.to(device), y.to(device)
                va_loss += float(criterion(model(x1, x2), y).item()) * len(x1)
        va_loss /= max(len(val_samples), 1)

        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(va_loss, 4))

        if va_loss < best_val:
            best_val = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict_siamese(model: FCSiamDiff, before: np.ndarray, after: np.ndarray, threshold: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    device = next(model.parameters()).device
    model.eval()
    x1 = torch.from_numpy(before[None]).to(device)
    x2 = torch.from_numpy(after[None]).to(device)
    prob = torch.sigmoid(model(x1, x2))[0].cpu().numpy()
    mask = (prob >= threshold).astype(np.uint8)
    return mask, prob
