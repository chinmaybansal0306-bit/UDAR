"""Compact uncertainty-aware paired image restoration network."""
import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UDARNet(nn.Module):
    """U-Net with an RGB restoration head and pixelwise log-variance head."""

    def __init__(self, width=32):
        super().__init__()
        self.enc1 = ConvBlock(3, width)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(width, width * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ConvBlock(width * 2, width * 4)
        self.pool3 = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(width * 4, width * 8)

        self.up3 = nn.ConvTranspose2d(width * 8, width * 4, 2, 2)
        self.dec3 = ConvBlock(width * 8, width * 4)
        self.up2 = nn.ConvTranspose2d(width * 4, width * 2, 2, 2)
        self.dec2 = ConvBlock(width * 4, width * 2)
        self.up1 = nn.ConvTranspose2d(width * 2, width, 2, 2)
        self.dec1 = ConvBlock(width * 2, width)

        self.image_head = nn.Conv2d(width, 3, 1)
        self.uncertainty_head = nn.Conv2d(width, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        restored = torch.sigmoid(self.image_head(d1))
        log_var = torch.clamp(self.uncertainty_head(d1), -6, 4)
        return restored, log_var
