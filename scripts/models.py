"""EEGNet and ShallowConvNet for BCI IV 2a (22 ch, 4 class)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EEGNet(nn.Module):
    def __init__(self, n_classes=4, n_channels=22, n_times=875,
                 F1=8, D=2, F2=16, dropout=0.5):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv2d(1, F1, (1, 64), padding=(0, 32), bias=False),
            nn.BatchNorm2d(F1),
        )
        self.depthwise = nn.Sequential(
            nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        self.separable = nn.Sequential(
            nn.Conv2d(F1 * D, F2, (1, 16), padding=(0, 8), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )
        flat = F2 * ((n_times // 32))
        self.classifier = nn.Linear(flat, n_classes)

    def forward(self, x):
        # x: (B, C, T) → unsqueeze to (B, 1, C, T)
        x = x.unsqueeze(1)
        x = self.temporal(x)
        x = self.depthwise(x)
        x = self.separable(x)
        x = x.flatten(1)
        return self.classifier(x)


class ShallowConvNet(nn.Module):
    def __init__(self, n_classes=4, n_channels=22, n_times=875,
                 n_filters=40, filter_len=25, pool_len=75, pool_stride=15,
                 dropout=0.5):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, n_filters, (1, filter_len), bias=False),
            nn.Conv2d(n_filters, n_filters, (n_channels, 1), bias=False),
            nn.BatchNorm2d(n_filters),
        )
        self.pool = nn.AvgPool2d((1, pool_len), stride=(1, pool_stride))
        self.drop = nn.Dropout(dropout)
        flat = n_filters * (((n_times - filter_len + 1) - pool_len) // pool_stride + 1)
        self.classifier = nn.Linear(flat, n_classes)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.conv(x)
        x = self.pool(x ** 2).log()
        x = self.drop(x)
        x = x.flatten(1)
        return self.classifier(x)


def build_model(name: str, **kwargs) -> nn.Module:
    return EEGNet(**kwargs) if name == "eegnet" else ShallowConvNet(**kwargs)
