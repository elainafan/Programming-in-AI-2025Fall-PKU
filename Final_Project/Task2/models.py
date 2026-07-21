"""
models.py
定义实验所用的神经网络模型。
包含:
1. LeNet (Baseline)
2. MiniVGG (High Performance, based on VGG-style architecture)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# --- Baseline Model: LeNet ---
class LeNet(nn.Module):

    def __init__(self, num_classes=10):
        super(LeNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


# --- High Performance Model: MiniVGG ---
class MiniVGG(nn.Module):
    """
    VGG-style Network adapted for CIFAR-10.
    Reference:
    - Architecture based on VGG [Simonyan & Zisserman, 2014]
    - Implementation inspired by kuangliu/pytorch-cifar
    """

    def __init__(self, num_classes: int = 10, dropout: float = 0.2) -> None:
        super().__init__()

        # 辅助函数：构建 Conv -> BN -> ReLU 块
        def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=3, padding=1, bias=False
                ),
                nn.BatchNorm2d(out_channels),  # 关键：BN层加速收敛
                nn.ReLU(inplace=True),
            )

        self.features = nn.Sequential(
            # Block 1 (64 channels)
            conv_block(3, 64),
            conv_block(64, 64),
            nn.MaxPool2d(2),
            # Block 2 (128 channels)
            conv_block(64, 128),
            conv_block(128, 128),
            nn.MaxPool2d(2),
            # Block 3 (256 channels)
            conv_block(128, 256),
            conv_block(256, 256),
            nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = self.classifier(x)
        return x


def get_model(name: str, num_classes: int = 10):
    if name.lower() == "lenet":
        return LeNet(num_classes)
    elif name.lower() in ["minivgg", "vgg"]:
        return MiniVGG(num_classes)
    else:
        raise ValueError(f"Unknown model: {name}")
