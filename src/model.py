"""
ResNet-50 1D architecture for 1D physiological signal classification.
Adapted from: https://www.nature.com/articles/s41598-021-97308-1
"""

import torch
import torch.nn as nn

# -- GaussianNoise layer --

class GaussianNoise(nn.Module):
    """
    Additive Gaussian noise layer applied only during training.

    Args:
        std: Standard deviation of the Gaussian noise.
    """
    def __init__(self, std: float = 0.1):
        super().__init__()
        self.std = std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.std > 0.0:
            noise = torch.randn_like(x) * self.std
            return x + noise
        return x

    def extra_repr(self) -> str:
        return f"std={self.std}"


# -- Bottleneck Block --

class Bottleneck1D(nn.Module):
    """
    1D ResNet Bottleneck block (3-layer: 1x1, 3x1, 1x1 convolutions).
    Mirrors the standard ResNet-50 bottleneck adapted to 1D convolutions.
    """
    expansion: int = 4

    def __init__(
        self,
        in_channels: int,
        mid_channels: int,
        stride: int = 1,
        downsample: nn.Module = None,
    ):
        super().__init__()
        out_channels = mid_channels * self.expansion

        self.conv1 = nn.Conv1d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1   = nn.BatchNorm1d(mid_channels)

        self.conv2 = nn.Conv1d(
            mid_channels, mid_channels,
            kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn2   = nn.BatchNorm1d(mid_channels)

        self.conv3 = nn.Conv1d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3   = nn.BatchNorm1d(out_channels)

        self.relu       = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride     = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out = self.relu(out + identity)
        return out


# -- ResNet-50 1D --

class ResNet50_1D(nn.Module):
    """
    ResNet-50 architecture adapted for 1D time-series classification.

    Architecture follows the 4-stage bottleneck layout [3, 4, 6, 3] blocks,
    identical to standard ResNet-50 but using Conv1d throughout.

    Args:
        in_channels:  Number of input channels (1 for single-lead ECG).
        num_classes:  Number of output classes (5 for AAMI standard).
        noise_std:    If > 0, prepend a GaussianNoise layer to the model.
                      This applies noise at the model level on top of any
                      noise added in the DataLoader.
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 5,
        noise_std: float = 0.0,
    ):
        super().__init__()

        # Optional noise preprocessing layer
        self.noise_layer = GaussianNoise(std=noise_std) if noise_std > 0.0 else nn.Identity()

        # Stem: large kernel initial convolution
        self.conv1   = nn.Conv1d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1     = nn.BatchNorm1d(64)
        self.relu    = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        # Residual stages [3, 4, 6, 3] blocks (ResNet-50 configuration)
        self.layer1 = self._make_layer(64,  64,  num_blocks=3, stride=1)
        self.layer2 = self._make_layer(256, 128, num_blocks=4, stride=2)
        self.layer3 = self._make_layer(512, 256, num_blocks=6, stride=2)
        self.layer4 = self._make_layer(1024, 512, num_blocks=3, stride=2)

        # Classification head
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc      = nn.Linear(2048, num_classes)

        # Weight initialisation
        self._init_weights()

    def _make_layer(
        self,
        in_channels: int,
        mid_channels: int,
        num_blocks: int,
        stride: int,
    ) -> nn.Sequential:
        out_channels = mid_channels * Bottleneck1D.expansion
        downsample = None

        if stride != 1 or in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )

        layers = [
            Bottleneck1D(in_channels, mid_channels, stride=stride, downsample=downsample)
        ]
        for _ in range(1, num_blocks):
            layers.append(Bottleneck1D(out_channels, mid_channels, stride=1))

        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch_size, in_channels, sequence_length).
        Returns:
            Logits of shape (batch_size, num_classes).
        """
        x = self.noise_layer(x)

        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)