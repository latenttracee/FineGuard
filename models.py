"""FineGuard training objectives and neural networks."""

import numpy as np
import torch
from efficientnet_pytorch import EfficientNet
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


class DFLF(nn.Module):
    """Algorithm 1. Learn image and knowledge embeddings with joint supervision."""

    def __init__(self, kb_dim, pretrained=False):
        super().__init__()
        build = EfficientNet.from_pretrained if pretrained else EfficientNet.from_name
        self.image = build("efficientnet-b0")
        self.image._fc = nn.Sequential(nn.Linear(self.image._fc.in_features, 256), nn.ReLU())
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[:, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[:, None, None])
        self.kb = nn.Sequential(
            nn.LayerNorm(kb_dim), nn.Linear(kb_dim, 256), nn.ReLU(),
            nn.Dropout(0.1), nn.Linear(256, 256), nn.ReLU(),
        )
        self.image_head = nn.Linear(256, 4)
        self.kb_head = nn.Linear(256, 4)
        self.fusion = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 4),
        )

    def forward(self, image, kb):
        image = (image.float() / 255 - self.mean) / self.std
        return self.image(image), self.kb(kb)

    def loss(self, image, kb, y):
        a, b = self(image, kb)
        fused = F.cross_entropy(self.fusion(torch.cat((a, b), dim=1)), y)
        img = F.cross_entropy(self.image_head(a), y)
        knowledge = F.cross_entropy(self.kb_head(b), y)
        alignment = (1 - F.cosine_similarity(a, b)).mean()
        return fused + 0.3 * img + 0.3 * knowledge + 0.2 * alignment


def age_contrastive(z, y, tau=0.07, alpha=0.8):
    """Negative log of the weighted positive-pair probability for each valid anchor."""
    gap = (y[:, None] - y[None, :]).abs()
    diagonal = torch.eye(len(y), dtype=torch.bool, device=y.device)
    positive = (gap == 0) & ~diagonal
    valid = positive.any(1)
    if not valid.any():
        return z.sum() * 0
    scores = (z @ z.T / tau).masked_fill(diagonal, -torch.inf)
    # Same-group and adjacent pairs have weight 1. Larger age gaps decay exponentially.
    log_weights = -alpha * (gap - 1).clamp_min(0)
    numerator = scores[valid].masked_fill(~positive[valid], -torch.inf).logsumexp(1)
    denominator = (scores + log_weights)[valid].logsumexp(1)
    return (denominator - numerator).mean()


class APAI(nn.Module):
    """Algorithm 2. Identify ordered age groups from the two frozen embeddings."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.LayerNorm(512), nn.Linear(512, 512), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(512, 256), nn.ReLU(),
        )
        self.proj = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 128))
        self.cls = nn.Linear(256, 4)

    def forward(self, x):
        h = self.encoder(x)
        return self.cls(h), F.normalize(self.proj(h), dim=1)

    def loss(self, x, y, epoch):
        """Epochs are one-based. Use cross-entropy alone for the first two."""
        logits, z = self(x)
        ce = F.cross_entropy(logits, y)
        return ce if epoch <= 2 else ce + 0.3 * age_contrastive(z, y)


@torch.no_grad()
def embed(model, split, device):
    model.eval()
    bank = []
    for images, kb in DataLoader(TensorDataset(*split[:2]), batch_size=16):
        a, b = model(images.to(device), kb.to(device))
        bank.append(torch.cat((F.normalize(a), F.normalize(b)), dim=1).cpu())
    return torch.cat(bank)


@torch.no_grad()
def predict(fusion, classifier, split, group, device):
    """Average window probabilities for each participant, in sorted ID order."""
    bank = embed(fusion, split, device)
    probs = torch.cat([classifier(x.to(device))[0].softmax(1).cpu() for x in bank.split(1024)])
    counts = np.bincount(group)
    sums = torch.zeros(len(counts), 4).index_add_(0, torch.from_numpy(group), probs)
    return sums.numpy() / counts[:, None]
