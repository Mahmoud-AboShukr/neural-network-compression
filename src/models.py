"""CIFAR-adapted residual teacher and student architectures."""
from __future__ import annotations

import torch
from torch import nn


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride=1, hidden=None):
        super().__init__()
        hidden = cout if hidden is None else hidden
        self.conv1 = nn.Conv2d(cin, hidden, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden)
        self.relu = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(hidden, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.shortcut = nn.Identity() if stride == 1 and cin == cout else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        h = self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(h)) + self.shortcut(x))


class CIFARResNet(nn.Module):
    def __init__(self, arch="teacher", hidden_channels=None):
        super().__init__()
        self.arch = arch
        counts, width = ([3, 4, 6, 3], 64) if arch == "teacher" else ([2, 2, 2, 2], 32)
        self.stem = nn.Sequential(nn.Conv2d(3, width, 3, 1, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU())
        stages, cin, index = [], width, 0
        for stage, count in enumerate(counts):
            cout = width * 2 ** stage
            blocks = []
            for b in range(count):
                hidden = None if hidden_channels is None else hidden_channels[index]
                blocks.append(BasicBlock(cin, cout, 2 if stage and b == 0 else 1, hidden))
                cin, index = cout, index + 1
            stages.append(nn.Sequential(*blocks))
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(cin, 100)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.fc(self.pool(self.stages(self.stem(x))).flatten(1))

    def description(self):
        return dict(arch=self.arch, hidden_channels=[b.conv1.out_channels for b in self.modules() if isinstance(b, BasicBlock)])


def eligible(model):
    return [(m, "weight") for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
