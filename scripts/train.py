"""Train EEGNet / ShallowConvNet with all UQ methods on BCI IV 2a."""

import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

from models import build_model
from uq import TemperatureScaling


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_CLASSES = 4
N_CHANNELS = 22
N_TIMES = 875  # (4.0 - 0.5) * 250
ENSEMBLE_SIZE = 5
MC_SAMPLES = 30


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one(model: nn.Module, X_tr: np.ndarray, y_tr: np.ndarray,
              X_val: np.ndarray, y_val: np.ndarray,
              lr: float = 1e-3, wd: float = 1e-4,
              batch_size: int = 64, max_epochs: int = 100, patience: int = 15) -> nn.Module:
    X_t = torch.tensor(X_tr, dtype=torch.float32)
    y_t = torch.tensor(y_tr, dtype=torch.long)
    Xv_t = torch.tensor(X_val, dtype=torch.float32).to(DEVICE)
    yv_t = torch.tensor(y_val, dtype=torch.long).to(DEVICE)

    loader = DataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    criterion = nn.CrossEntropyLoss()

    model.to(DEVICE)
    best_val, no_improve, best_state = float("inf"), 0, None

    for epoch in range(max_epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            criterion(model(xb), yb).backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(Xv_t), yv_t).item()

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    return model


def run(args):
    from data import load_subject

    os.makedirs(args.out_dir, exist_ok=True)
    results = {}

    for subject in range(1, 10):
        print(f"Subject {subject:02d}...")
        X_tr_full, y_tr_full, X_te, y_te = load_subject(subject)

        # 80/20 train/val split
        n_val = int(0.2 * len(X_tr_full))
        idx = np.random.permutation(len(X_tr_full))
        X_tr, X_val = X_tr_full[idx[n_val:]], X_tr_full[idx[:n_val]]
        y_tr, y_val = y_tr_full[idx[n_val:]], y_tr_full[idx[:n_val]]

        for arch in ["eegnet", "shallowconvnet"]:
            key = f"s{subject:02d}_{arch}"

            # single model (seed 42) used for Single Softmax, MC Dropout, Temp Scaling
            set_seed(42)
            model = build_model(arch, n_classes=N_CLASSES, n_channels=N_CHANNELS, n_times=N_TIMES)
            model = train_one(model, X_tr, y_tr, X_val, y_val)

            # temperature scaling
            val_loader = DataLoader(
                TensorDataset(
                    torch.tensor(X_val, dtype=torch.float32),
                    torch.tensor(y_val, dtype=torch.long),
                ),
                batch_size=64,
            )
            ts = TemperatureScaling(model).fit(val_loader, device=DEVICE)

            # ensemble (seeds 42–46)
            ensemble_models = [model]
            for seed in range(43, 42 + ENSEMBLE_SIZE):
                set_seed(seed)
                m = build_model(arch, n_classes=N_CLASSES, n_channels=N_CHANNELS, n_times=N_TIMES)
                m = train_one(m, X_tr, y_tr, X_val, y_val)
                ensemble_models.append(m)

            # save checkpoints
            ckpt_dir = os.path.join(args.out_dir, key)
            os.makedirs(ckpt_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(ckpt_dir, "base.pt"))
            torch.save(ts.temperature.item(), os.path.join(ckpt_dir, "temperature.pt"))
            for i, m in enumerate(ensemble_models):
                torch.save(m.state_dict(), os.path.join(ckpt_dir, f"ensemble_{i}.pt"))

            results[key] = {"subject": subject, "arch": arch, "ckpt_dir": ckpt_dir}
            print(f"  {arch} done → {ckpt_dir}")

    with open(os.path.join(args.out_dir, "manifest.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nAll models saved to {args.out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default="../results/checkpoints")
    run(parser.parse_args())
