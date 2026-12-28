"""Backward warping for RIFE, adapted from ECCV2022-RIFE. See ../LICENSE."""

import torch
from torch.nn import functional as F


backwarp_tenGrid = {}


def warp(tenInput, tenFlow):
    batch, _, height, width = tenFlow.shape
    device = tenFlow.device
    key = (device, batch, height, width)
    if key not in backwarp_tenGrid:
        horizontal = torch.linspace(-1.0, 1.0, width, device=device).view(1, 1, 1, width)
        vertical = torch.linspace(-1.0, 1.0, height, device=device).view(1, 1, height, 1)
        backwarp_tenGrid[key] = torch.cat(
            (horizontal.expand(batch, 1, height, width), vertical.expand(batch, 1, height, width)), 1
        )

    flow = torch.cat(
        (tenFlow[:, 0:1] / ((tenInput.shape[3] - 1.0) / 2.0),
         tenFlow[:, 1:2] / ((tenInput.shape[2] - 1.0) / 2.0)), 1
    )
    grid = (backwarp_tenGrid[key] + flow).permute(0, 2, 3, 1)
    return F.grid_sample(tenInput, grid, mode="bilinear", padding_mode="border", align_corners=True)
