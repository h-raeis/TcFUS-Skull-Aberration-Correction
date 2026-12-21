"""Temporal encoder and spatial encoder–decoder.

B = batch (skulls), S = shots, R = receiver offsets, L = RF samples.
H,W = image dimensions.
"""
import torch
from torch import nn
from torch.nn import functional as F


class RFEncoder(nn.Module):
    """The SAME 1-D CNN is applied independently to every TX/RX path."""
    def __init__(self):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv1d(2, 16, 9, stride=2, padding=4), nn.ReLU(),
            nn.Conv1d(16, 32, 9, stride=2, padding=4), nn.ReLU(),
            nn.Conv1d(32, 32, 9, stride=2, padding=4), nn.ReLU(),
            nn.AdaptiveAvgPool1d(8),  # Keep 8 ordered temporal bins, not just 1.
        )
        self.path_feature = nn.Linear(32 * 8 + 4, 64)

    def forward(self, rf, geometry, valid):
        # rf: [B,S,R,2,L]; geometry: [B,S,R,4]; valid: [B,S,R] bool.
        # geometry contains [TX_x,TX_y,RX_x,RX_y] / ONE fixed length scale.
        b, s, r, channels, length = rf.shape
        if channels != 2 or valid.dtype != torch.bool:
            raise ValueError('Use 2 RF channels and Boolean validity flags.')
        if not valid.flatten(1).any(dim=1).all():
            raise ValueError('Each skull needs at least one valid RF path.')
        rf = rf.masked_fill(~valid[..., None, None], 0)
        paths = rf.reshape(b * s * r, 2, length)  # Merge paths into CNN batch.
        features = self.temporal(paths)           # [B*S*R,32,8]
        features = features.flatten(1)           # [B*S*R,256]
        geometry = geometry.masked_fill(~valid[..., None], 0)
        positions = geometry.reshape(b * s * r, 4)
        features = torch.cat([features, positions], dim=1)  # [...,260]
        features = F.relu(self.path_feature(features))     # [...,64]
        features = features.reshape(b, s * r, 64)          # Path tokens.
        features = features.masked_fill(~valid.reshape(b, s*r, 1), 0)
        return features                           # [B,P,64], P=S*R


def conv_block(input_channels, output_channels):
    return nn.Sequential(
        nn.Conv2d(input_channels, output_channels, 3, padding=1), nn.ReLU(),
        nn.Conv2d(output_channels, output_channels, 3, padding=1), nn.ReLU(),
    )


class MaskEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.level1 = conv_block(1, 8)
        self.level2 = conv_block(8, 16)
        self.bottom = conv_block(16, 32)

    def forward(self, mask):
        e1 = self.level1(mask)                       # [B,8,H,W]
        e2 = self.level2(F.max_pool2d(e1, 2))        # [B,16,H//2,W//2]
        bottom = self.bottom(F.max_pool2d(e2, 2))    # [B,32,H//4,W//4]
        return e1, e2, bottom


class MaskDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.level2 = conv_block(32 + 16, 16)
        self.level1 = conv_block(16 + 8, 8)
        self.output = nn.Conv2d(8, 1, 1)  # Regression: no sigmoid/softmax.

    def forward(self, bottom, e2, e1):
        x = F.interpolate(bottom, size=e2.shape[-2:], mode='bilinear', align_corners=False)
        x = self.level2(torch.cat([x, e2], dim=1))    # [B,16,H//2,W//2]
        x = F.interpolate(x, size=e1.shape[-2:], mode='bilinear', align_corners=False)
        x = self.level1(torch.cat([x, e1], dim=1))    # [B,8,H,W]
        return self.output(x)                       # [B,1,H,W]
