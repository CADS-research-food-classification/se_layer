import torch
import torch.nn as nn


class SELayer(nn.Module):
    """Squeeze-and-Excitation block with lazy channel initialization.

    This implementation allows using SELayer in YAML without explicitly
    passing the channel count. The internal layers are built on the first
    forward pass using the observed channel dimension.
    """

    def __init__(self, channel: int = None, reduction: int = 16):
        super().__init__()
        self.reduction = reduction
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.channel = channel

        # If channel is provided, build immediately; otherwise build lazily on first forward
        if channel is not None:
            self._build(channel)

    def _build(self, channel: int) -> None:
        reduced_channels = max(channel // self.reduction, 1)
        self.fc = nn.Sequential(
            nn.Conv2d(channel, reduced_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced_channels, channel, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        if not hasattr(self, "fc"):
            self._build(c)
        y = self.avg_pool(x)
        y = self.fc(y)
        return x * y


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        reduced_channels = max(channels // reduction, 1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, reduced_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced_channels, channels, kernel_size=1, bias=False),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.activation = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        scale = self.activation(avg_out + max_out)
        return x * scale


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.activation = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, dim=1, keepdim=True)
        maxv, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg, maxv], dim=1)
        scale = self.activation(self.conv(x_cat))
        return x * scale


class CBAM(nn.Module):
    """Convolutional Block Attention Module (CBAM).

    Implements channel and spatial attention sequentially. Supports lazy
    initialization via inferring channel count on first forward if not provided.
    """

    def __init__(self, channels: int = None, reduction: int = 16, spatial_kernel: int = 7):
        super().__init__()
        self.channels = channels
        self.reduction = reduction
        self.spatial_kernel = spatial_kernel

        if channels is not None:
            self._build(channels)

    def _build(self, channels: int) -> None:
        self.ca = ChannelAttention(channels, self.reduction)
        self.sa = SpatialAttention(self.spatial_kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not hasattr(self, "ca"):
            self._build(x.size(1))
        x = self.ca(x)
        x = self.sa(x)
        return x
