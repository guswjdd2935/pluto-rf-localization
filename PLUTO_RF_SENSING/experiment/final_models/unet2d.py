"""Shared-encoder U-Net2D from the presentation model in GUIv2."""
import torch
from torch import nn
from torch.nn import functional as F


class ConvBlock2D(nn.Module):
    def __init__(self, ci: int, co: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.GELU(),
            nn.Conv2d(co, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class UNet2D(nn.Module):
    """The saved project architecture: input [B, 5, 1584], outputs count and 9 zones."""
    def __init__(self):
        super().__init__()
        self.e1 = ConvBlock2D(1, 32)
        self.e2 = ConvBlock2D(32, 64)
        self.e3 = ConvBlock2D(64, 128)
        self.mid = ConvBlock2D(128, 192)
        self.u3 = nn.Conv2d(192, 128, 1)
        self.d3 = ConvBlock2D(256, 128)
        self.u2 = nn.Conv2d(128, 64, 1)
        self.d2 = ConvBlock2D(128, 64)
        self.u1 = nn.Conv2d(64, 32, 1)
        self.d1 = ConvBlock2D(64, 32)
        self.head = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Dropout(.35))
        self.count = nn.Linear(128, 4)
        self.occ = nn.Linear(128, 9)

    @staticmethod
    def down(x):
        return F.max_pool2d(x, kernel_size=(1, 2), stride=(1, 2), ceil_mode=True)

    def forward(self, x):
        x = x.unsqueeze(1)
        a = self.e1(x)
        b = self.e2(self.down(a))
        c = self.e3(self.down(b))
        m = self.mid(self.down(c))
        u = F.interpolate(self.u3(m), size=c.shape[-2:], mode="bilinear", align_corners=False)
        d = self.d3(torch.cat((u, c), 1))
        u = F.interpolate(self.u2(d), size=b.shape[-2:], mode="bilinear", align_corners=False)
        d = self.d2(torch.cat((u, b), 1))
        u = F.interpolate(self.u1(d), size=a.shape[-2:], mode="bilinear", align_corners=False)
        d = self.d1(torch.cat((u, a), 1))
        z = torch.cat((d.mean((2, 3)), d.amax((2, 3))), dim=1)
        z = self.head(z)
        return self.count(z), self.occ(z)
