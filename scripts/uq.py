"""UQ wrappers: Single Softmax, Temperature Scaling, MC Dropout, Deep Ensembles."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple


def predict(model: nn.Module, x: torch.Tensor, n_samples: int = 1,
            mc_dropout: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Return (mean_probs, entropy) for a single model.

    mc_dropout=True keeps dropout active at inference for MC Dropout.
    """
    model.train(mc_dropout)
    with torch.no_grad():
        probs_list = []
        for _ in range(n_samples):
            logits = model(x)
            probs_list.append(F.softmax(logits, dim=-1).cpu().numpy())
    probs = np.stack(probs_list, axis=0).mean(axis=0)  # (B, C)
    entropy = -np.sum(probs * np.log(probs + 1e-10), axis=-1)  # (B,)
    return probs, entropy


class TemperatureScaling(nn.Module):
    """Post-hoc calibration: learns a single scalar T on validation set."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            logits = self.model(x)
        return logits / self.temperature

    def fit(self, val_loader, device: str = "cpu", lr: float = 0.01, epochs: int = 50):
        self.to(device)
        opt = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=epochs)
        logits_all, labels_all = [], []
        self.model.eval()
        with torch.no_grad():
            for xb, yb in val_loader:
                logits_all.append(self.model(xb.to(device)).cpu())
                labels_all.append(yb)
        logits_all = torch.cat(logits_all)
        labels_all = torch.cat(labels_all)

        def closure():
            opt.zero_grad()
            scaled = logits_all / self.temperature
            loss = F.cross_entropy(scaled, labels_all)
            loss.backward()
            return loss

        opt.step(closure)
        return self


class DeepEnsemble:
    """M independently-trained models; averages their softmax outputs."""

    def __init__(self, models: list[nn.Module]):
        self.models = models

    def predict(self, x: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        probs_list = []
        for m in self.models:
            m.eval()
            with torch.no_grad():
                probs_list.append(F.softmax(m(x), dim=-1).cpu().numpy())
        probs = np.stack(probs_list, axis=0).mean(axis=0)
        entropy = -np.sum(probs * np.log(probs + 1e-10), axis=-1)
        return probs, entropy
