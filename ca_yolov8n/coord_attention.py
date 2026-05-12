"""
Coordinate Attention (CA) module — directional spatial attention.

Reference
---------
Hou Q., Zhou D., Feng J.
"Coordinate Attention for Efficient Mobile Network Design",
CVPR 2021, pp. 13713-13722.
https://arxiv.org/abs/2103.02907

This module factorises the 2D global pooling used by classical channel-attention
mechanisms (e.g. Squeeze-and-Excitation) into two complementary 1D pooling
operations of size (H, 1) and (1, W), so that the recalibration weights vary
across spatial coordinates rather than being shared within a channel.

In CA-YOLOv8n the module is inserted on the deepest backbone feature (P5)
immediately after the SPPF block; see ``CA_yolov8n.yaml``.
"""

from __future__ import annotations

import torch
from torch import nn


class h_swish(nn.Module):
    """Hard-swish activation used inside CA's bottleneck."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x + 3.0) / 6.0


class CoordAtt(nn.Module):
    """Coordinate Attention block.

    The first positional argument follows the Ultralytics convention: when the
    block is instantiated from a YAML model definition, ``c1`` is filled in
    automatically by ``parse_model`` with the number of input channels emitted
    by the preceding layer; ``c2`` is taken from the explicit ``args`` list in
    the YAML and defaults to ``c1`` when omitted.

    Parameters
    ----------
    c1 : int
        Number of input channels (auto-injected by Ultralytics' YAML parser).
    c2 : int, optional
        Number of output channels. Defaults to ``c1``.
    reduction : int
        Channel reduction ratio for the internal bottleneck.
    """

    def __init__(self, c1: int, c2: int | None = None, reduction: int = 32) -> None:
        super().__init__()
        c2 = c1 if c2 is None else c2
        inp, oup = c1, c2

        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, inp // reduction)
        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_swish()

        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        _, _, h, w = x.size()

        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = self.act(self.bn1(self.conv1(torch.cat([x_h, x_w], dim=2))))
        x_h, x_w = torch.split(y, [h, w], dim=2)

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).permute(0, 1, 3, 2).sigmoid()
        return identity * a_h * a_w


__all__ = ["CoordAtt", "h_swish"]
