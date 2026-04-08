"""
src/model.py

ResNet-50 adapted for 1D physiological signals (ECG).
Architecture follows: Seo et al., Scientific Reports (2021).
https://www.nature.com/articles/s41598-021-97308-1

Also includes a GaussianNoise layer used to investigate
the effect of input noise on the grokking phase transition.
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Gaussian Noise Layer
# ---------------------------------------------------------------------------

class GaussianNoise(nn.Module):
    """
    Additive Gaussian noise layer applied only during training.

    This layer is used to study how input-level noise affects the
    grokking phase transition in ECG classification. Three hypotheses
    are under investigation:
        - Hypothesis A: noise prevents grokking (memorization trap).
        - Hypothesis B: noise delays the generalization phase change.
        - Hypothesis C: noise improves generalization (regularization).

    Args:
        sigma (float): Standard deviation of the Gaussian noise.
                       Set to 0.0 to disable noise (clean baseline).
    """

    def __init__(self, sigma: float = 0.0):
        super().__init__()
        self.sigma = sigma

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.sigma > 0.0:
            noise = torch.randn_like(x) * self.sigma
            return x + noise
        return x

    def extra_repr(self) -> str:
        return f"sigma={self.sigma}"


# ---------------------------------------------------------------------------
# ResNet-50 1D Building Blocks
# ---------------------------------------------------------------------------

class Conv1dBlock(nn.Module):
    """
    A single 1D convolution followed by Batch Normalization.
    No activation is applied here; activation is handled by the caller.

    Args:
        in_channels  (int): Number of input feature channels.
        out_channels (int): Number of output feature channels.
        kernel_size  (int): Convolution kernel size.
        stride       (int): Convolution stride.
        padding      (int): Zero-padding added to both sides of the input.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
    ):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.conv(x))


class BottleneckBlock1D(nn.Module):
    """
    ResNet-50 bottleneck residual block adapted for 1D signals.

    The bottleneck design uses a 1x1 -> 3x1 -> 1x1 convolution pattern
    to reduce computational cost while maintaining representational capacity.
    This follows the standard ResNet-50/101/152 bottleneck convention
    (He et al., 2016) applied to 1D temporal data.

    Args:
        in_channels  (int): Number of input channels.
        out_channels (int): Number of output channels (after expansion).
        stride       (int): Stride for the middle 3x1 convolution.
                            Used to downsample temporal dimension.
        expansion    (int): Channel expansion factor. Default is 4,
                            consistent with ResNet-50 bottleneck design.
    """

    expansion: int = 4

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        mid_channels = out_channels  # bottleneck width before expansion

        # 1x1 pointwise: compress channels
        self.conv1 = Conv1dBlock(in_channels, mid_channels, kernel_size=1)

        # 3x1 temporal convolution: extract local temporal features
        self.conv2 = Conv1dBlock(
            mid_channels,
            mid_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
        )

        # 1x1 pointwise: expand channels back
        self.conv3 = Conv1dBlock(
            mid_channels,
            mid_channels * self.expansion,
            kernel_size=1,
        )

        self.relu = nn.ReLU(inplace=True)

        # Shortcut connection: project input to match output shape when needed
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != mid_channels * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv1d(
                    in_channels,
                    mid_channels * self.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm1d(mid_channels * self.expansion),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)

        out = self.relu(self.conv1(x))
        out = self.relu(self.conv2(out))
        out = self.conv3(out)  # no activation before residual add

        out = out + identity
        out = self.relu(out)
        return out


# ---------------------------------------------------------------------------
# ResNet-50 1D Main Architecture
# ---------------------------------------------------------------------------

class ResNet50_1D(nn.Module):
    """
    ResNet-50 adapted for 1D physiological time-series classification.

    Architecture is directly based on the residual network design described in:
        Seo et al. "ECG data dependency for atrial fibrillation detection
        based on residual networks." Scientific Reports 11, 18256 (2021).

    The standard 2D ResNet-50 structure (layer depths [3, 4, 6, 3]) is
    preserved, with all 2D convolutions replaced by 1D equivalents.
    The stem uses a larger kernel (7) to capture coarse temporal structure
    before the residual stages.

    Args:
        num_classes    (int):   Number of output classes.
                                For MIT-BIH: 5 (N, S, V, F, Q).
        input_channels (int):   Number of input signal channels.
                                For single-lead ECG: 1.
        noise_sigma    (float): Standard deviation for the GaussianNoise
                                input layer. Set to 0.0 for the clean baseline.
    """

    # ResNet-50 layer configuration: number of bottleneck blocks per stage
    LAYER_CONFIG = [3, 4, 6, 3]

    def __init__(
        self,
        num_classes: int = 5,
        input_channels: int = 1,
        noise_sigma: float = 0.0,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.input_channels = input_channels
        self.noise_sigma = noise_sigma

        # Input noise layer (active only during training when sigma > 0)
        self.input_noise = GaussianNoise(sigma=noise_sigma)

        # Stem: large-kernel convolution to process raw signal
        self.stem = nn.Sequential(
            nn.Conv1d(
                input_channels,
                64,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False,
            ),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )

        # Residual stages
        # in_channels tracks the current channel count across stages
        self.in_channels = 64

        self.layer1 = self._make_layer(
            out_channels=64, num_blocks=self.LAYER_CONFIG[0], stride=1
        )
        self.layer2 = self._make_layer(
            out_channels=128, num_blocks=self.LAYER_CONFIG[1], stride=2
        )
        self.layer3 = self._make_layer(
            out_channels=256, num_blocks=self.LAYER_CONFIG[2], stride=2
        )
        self.layer4 = self._make_layer(
            out_channels=512, num_blocks=self.LAYER_CONFIG[3], stride=2
        )

        # Global average pooling collapses the temporal dimension to 1
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

        # Fully connected classifier head
        self.classifier = nn.Linear(512 * BottleneckBlock1D.expansion, num_classes)

        # Weight initialization
        self._initialize_weights()

    def _make_layer(
        self, out_channels: int, num_blocks: int, stride: int
    ) -> nn.Sequential:
        """
        Build a sequential stage of BottleneckBlock1D residual blocks.

        The first block handles the stride (downsampling) and channel
        projection. Subsequent blocks use stride=1 and the expanded
        channel count as their input.

        Args:
            out_channels (int): Base channel width for this stage.
            num_blocks   (int): Number of bottleneck blocks in this stage.
            stride       (int): Stride applied only in the first block.

        Returns:
            nn.Sequential containing all blocks for this stage.
        """
        blocks = []

        # First block: may downsample and always adjusts channels
        blocks.append(
            BottleneckBlock1D(
                in_channels=self.in_channels,
                out_channels=out_channels,
                stride=stride,
            )
        )
        self.in_channels = out_channels * BottleneckBlock1D.expansion

        # Remaining blocks: same shape in and out
        for _ in range(1, num_blocks):
            blocks.append(
                BottleneckBlock1D(
                    in_channels=self.in_channels,
                    out_channels=out_channels,
                    stride=1,
                )
            )

        return nn.Sequential(*blocks)

    def _initialize_weights(self) -> None:
        """
        Initialize weights using Kaiming He initialization for Conv layers,
        and constant initialization for BatchNorm layers.
        """
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x (torch.Tensor): Input tensor of shape (batch, channels, length).
                              For MIT-BIH: (batch, 1, 187).

        Returns:
            torch.Tensor: Class logits of shape (batch, num_classes).
        """
        # Apply input noise (training only, no-op at eval or when sigma=0)
        x = self.input_noise(x)

        # Stem
        x = self.stem(x)

        # Residual stages
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # Aggregate temporal dimension
        x = self.global_avg_pool(x)
        x = torch.flatten(x, start_dim=1)

        # Classification
        x = self.classifier(x)
        return x

    def count_parameters(self) -> int:
        """Return the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def l2_norm(self) -> float:
        """
        Compute the L2 norm of all trainable parameters.

        This is a key grokking diagnostic metric. During the memorization
        phase the norm grows; during the generalization phase it typically
        decreases or stabilizes as the model finds a simpler circuit.

        Returns:
            float: L2 norm of all trainable weights.
        """
        total = 0.0
        for p in self.parameters():
            if p.requires_grad:
                total += p.data.norm(2).item() ** 2
        return total ** 0.5


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------

def build_model(
    num_classes: int = 5,
    input_channels: int = 1,
    noise_sigma: float = 0.0,
) -> ResNet50_1D:
    """
    Convenience factory for ResNet50_1D.

    Args:
        num_classes    (int):   Number of output classes.
        input_channels (int):   Number of input signal channels.
        noise_sigma    (float): GaussianNoise standard deviation.

    Returns:
        ResNet50_1D: Initialized model instance.
    """
    model = ResNet50_1D(
        num_classes=num_classes,
        input_channels=input_channels,
        noise_sigma=noise_sigma,
    )
    print(
        f"[model] ResNet50_1D initialized | "
        f"classes={num_classes} | "
        f"noise_sigma={noise_sigma} | "
        f"params={model.count_parameters():,}"
    )
    return model


# ---------------------------------------------------------------------------
# Smoke test (run directly: python src/model.py)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("--- ResNet50_1D Smoke Test ---")

    # Simulate a batch of single-lead ECG beats (MIT-BIH format: 187 samples)
    batch_size = 8
    signal_length = 187
    dummy_input = torch.randn(batch_size, 1, signal_length)

    # Test clean model (no noise)
    model_clean = build_model(num_classes=5, noise_sigma=0.0)
    model_clean.eval()
    with torch.no_grad():
        output = model_clean(dummy_input)
    print(f"[smoke] Input shape  : {dummy_input.shape}")
    print(f"[smoke] Output shape : {output.shape}")
    assert output.shape == (batch_size, 5), "Output shape mismatch."

    # Test noisy model (sigma=0.1)
    model_noisy = build_model(num_classes=5, noise_sigma=0.1)
    model_noisy.train()
    with torch.no_grad():
        output_noisy = model_noisy(dummy_input)
    print(f"[smoke] Noisy output shape : {output_noisy.shape}")
    assert output_noisy.shape == (batch_size, 5), "Output shape mismatch."

    print(f"[smoke] L2 norm (clean) : {model_clean.l2_norm():.4f}")
    print("[smoke] All assertions passed. Model is ready.")