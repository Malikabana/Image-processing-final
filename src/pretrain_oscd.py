"""Pretrain FC-Siam-diff on the OSCD dataset for later fine-tuning on Niger (C2).

OSCD images are much larger than Niger patches, so we crop random 256x256
patches at every step. OSCD reflectance is in raw 0-10000 DN, Niger is 0-1,
so we divide OSCD by 10000 to match.
"""
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchgeo.datasets import OSCD

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

PATCH = 256
OSCD_SCALE = 10000.0


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.net(x)


class FCSiamDiff(nn.Module):
    def __init__(self, in_channels=6, base=16):
        super().__init__()
        self.e1 = ConvBlock(in_channels, base)
        self.e2 = ConvBlock(base, base * 2)
        self.e3 = ConvBlock(base * 2, base * 4)
        self.e4 = ConvBlock(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.d3 = ConvBlock(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.d2 = ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.d1 = ConvBlock(base * 2, base)
        self.head = nn.Conv2d(base, 1, 1)

    def encode(self, x):
        s1 = self.e1(x);  s2 = self.e2(self.pool(s1))
        s3 = self.e3(self.pool(s2)); s4 = self.e4(self.pool(s3))
        return s1, s2, s3, s4

    def forward(self, x1, x2):
        a1, a2, a3, a4 = self.encode(x1)
        b1, b2, b3, b4 = self.encode(x2)
        x = F.relu(self.up3(torch.abs(a4 - b4)))
        x = self.d3(torch.cat([x, torch.abs(a3 - b3)], dim=1))
        x = F.relu(self.up2(x))
        x = self.d2(torch.cat([x, torch.abs(a2 - b2)], dim=1))
        x = F.relu(self.up1(x))
        x = self.d1(torch.cat([x, torch.abs(a1 - b1)], dim=1))
        return self.head(x)


class OSCDCrops(Dataset):
    """Yields random 256x256 crops from OSCD pairs."""
    def __init__(self, split="train", crops_per_pair=20):
        self.base = OSCD(root=str(ROOT / "data" / "oscd"),
                         bands=["B02", "B03", "B04", "B08", "B11", "B12"],
                         split=split, download=True)
        self.crops_per_pair = crops_per_pair

    def __len__(self):
        return len(self.base) * self.crops_per_pair

    def __getitem__(self, i):
        pair_idx = i // self.crops_per_pair
        sample = self.base[pair_idx]
        img = sample["image"].float() / OSCD_SCALE
        msk = sample["mask"]
        _, _, H, W = img.shape[0], img.shape[1], img.shape[2], img.shape[3]
        pad_h = max(0, PATCH - H)
        pad_w = max(0, PATCH - W)
        if pad_h or pad_w:
            img = F.pad(img, (0, pad_w, 0, pad_h), mode="reflect")
            msk = F.pad(msk.unsqueeze(0).float(), (0, pad_w, 0, pad_h), mode="constant", value=0).squeeze(0).long()
            H, W = img.shape[2], img.shape[3]
        y0 = random.randint(0, H - PATCH)
        x0 = random.randint(0, W - PATCH)
        before = img[0, :, y0:y0 + PATCH, x0:x0 + PATCH]
        after = img[1, :, y0:y0 + PATCH, x0:x0 + PATCH]
        mask = msk[0, y0:y0 + PATCH, x0:x0 + PATCH].long()
        return before, after, mask


def loss_fn(logits, target, pos_weight=5.0, dice_weight=0.5):
    valid = (target != 2).float()
    y = (target == 1).float()
    p = torch.sigmoid(logits).squeeze(1)
    w = torch.where(y > 0.5, pos_weight, 1.0) * valid
    bce = (F.binary_cross_entropy(p, y, reduction="none") * w).sum() / w.sum().clamp(min=1.0)
    inter = (p * y * valid).sum()
    denom = (p * valid).sum() + (y * valid).sum()
    dice = 1 - (2 * inter + 1) / (denom + 1)
    return bce + dice_weight * dice


def main(epochs=25, lr=1e-3, batch_size=4, crops_per_pair=25):
    train_ds = OSCDCrops("train", crops_per_pair=crops_per_pair)
    val_ds = OSCDCrops("test", crops_per_pair=5)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size)
    print(f"OSCD train crops={len(train_ds)}, val crops={len(val_ds)}, device={DEVICE}")

    model = FCSiamDiff().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train(); total = 0.0
        for b, a, y in train_dl:
            b, a, y = b.to(DEVICE), a.to(DEVICE), y.to(DEVICE)
            loss = loss_fn(model(b, a), y)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * b.size(0)
        model.eval(); vt = 0.0
        with torch.no_grad():
            for b, a, y in val_dl:
                b, a, y = b.to(DEVICE), a.to(DEVICE), y.to(DEVICE)
                vt += loss_fn(model(b, a), y).item() * b.size(0)
        print(f"oscd epoch {epoch+1:2d}/{epochs}  train={total/len(train_ds):.4f}  val={vt/max(len(val_ds),1):.4f}", flush=True)

    out = RESULTS / "fcsiamdiff_oscd_pretrained.pt"
    torch.save(model.state_dict(), out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
