"""RIFE HD v3 frame interpolation, adapted from ECCV2022-RIFE. See ../LICENSE."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from rife.model.warplayer import warp


def conv(in_planes, out_planes, kernel_size=3, stride=1, padding=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride,
                  padding=padding, dilation=dilation, bias=True),
        nn.PReLU(out_planes),
    )


class IFBlock(nn.Module):
    def __init__(self, in_planes, c=64):
        super().__init__()
        self.conv0 = nn.Sequential(
            conv(in_planes, c // 2, 3, 2, 1),
            conv(c // 2, c, 3, 2, 1),
        )
        self.convblock0 = nn.Sequential(conv(c, c), conv(c, c))
        self.convblock1 = nn.Sequential(conv(c, c), conv(c, c))
        self.convblock2 = nn.Sequential(conv(c, c), conv(c, c))
        self.convblock3 = nn.Sequential(conv(c, c), conv(c, c))
        self.conv1 = nn.Sequential(
            nn.ConvTranspose2d(c, c // 2, 4, 2, 1),
            nn.PReLU(c // 2),
            nn.ConvTranspose2d(c // 2, 4, 4, 2, 1),
        )
        self.conv2 = nn.Sequential(
            nn.ConvTranspose2d(c, c // 2, 4, 2, 1),
            nn.PReLU(c // 2),
            nn.ConvTranspose2d(c // 2, 1, 4, 2, 1),
        )

    def forward(self, x, flow, scale=1):
        x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
        flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False) / scale
        feat = self.conv0(torch.cat((x, flow), 1))
        feat = self.convblock0(feat) + feat
        feat = self.convblock1(feat) + feat
        feat = self.convblock2(feat) + feat
        feat = self.convblock3(feat) + feat
        flow = self.conv1(feat)
        mask = self.conv2(feat)
        flow = F.interpolate(flow, scale_factor=scale, mode="bilinear", align_corners=False) * scale
        mask = F.interpolate(mask, scale_factor=scale, mode="bilinear", align_corners=False)
        return flow, mask


class IFNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.block0 = IFBlock(7 + 4, c=90)
        self.block1 = IFBlock(7 + 4, c=90)
        self.block2 = IFBlock(7 + 4, c=90)
        # The original checkpoint includes these keys. Strict loading requires
        # this block, but the three inference stages below never execute it.
        self.block_tea = IFBlock(10 + 4, c=90)

    def forward(self, x, scale_list=(4, 2, 1)):
        """Estimate the same midpoint at three scales. Texvent uses merged[-1]."""
        channel = x.shape[1] // 2
        img0, img1 = x[:, :channel], x[:, channel:]
        warped_img0, warped_img1 = img0, img1
        flow = x[:, :4].detach() * 0
        mask = x[:, :1].detach() * 0
        flow_list, merged = [], []

        for i, block in enumerate((self.block0, self.block1, self.block2)):
            scale = scale_list[i]
            f0, m0 = block(torch.cat((warped_img0, warped_img1, mask), 1), flow, scale)
            f1, m1 = block(
                torch.cat((warped_img1, warped_img0, -mask), 1),
                torch.cat((flow[:, 2:4], flow[:, :2]), 1),
                scale,
            )
            flow = flow + (f0 + torch.cat((f1[:, 2:4], f1[:, :2]), 1)) / 2
            mask = mask + (m0 + (-m1)) / 2
            flow_list.append(flow)
            warped_img0 = warp(img0, flow[:, :2])
            warped_img1 = warp(img1, flow[:, 2:4])
            # Keep the unnormalized mask for the next refinement stage.
            weight = torch.sigmoid(mask)
            merged.append(warped_img0 * weight + warped_img1 * (1 - weight))

        return flow_list, weight, merged
