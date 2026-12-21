"""Spatial queries attend to valid TX/RX path tokens.

Attention uses a small 16x16 spatial grid to avoid a huge H*W*paths matrix.
Full-resolution mask skip features still reach the decoder.
"""
import torch
from torch import nn
from torch.nn import functional as F
from common_layers import RFEncoder, MaskEncoder, MaskDecoder


class AttentionModel(nn.Module):
    def __init__(self, query_grid=16):
        super().__init__()
        self.query_grid = query_grid
        self.rf_encoder = RFEncoder()
        self.mask_encoder = MaskEncoder()
        self.query_projection = nn.Linear(32 + 2, 64)  # Mask features + x,y.
        self.attention = nn.MultiheadAttention(64, num_heads=4, batch_first=True)
        self.to_image = nn.Conv2d(64, 32, 1)
        self.decoder = MaskDecoder()

    def forward(self, rf, geometry, valid, mask):
        tokens = self.rf_encoder(rf, geometry, valid)  # [B,P,64], P=S*R
        e1, e2, bottom = self.mask_encoder(mask)       # [B,32,h,w]
        b = mask.shape[0]
        g = self.query_grid
        small = F.adaptive_avg_pool2d(bottom, (g, g))  # [B,32,g,g]
        pixels = small.flatten(2).transpose(1, 2)     # [B,g*g,32]

        # Coordinates follow the two array axes; no image rotation occurs.
        # Fixed field of view is assumed. Use actual physical coordinates if it changes.
        axis = torch.linspace(-1, 1, g, device=mask.device, dtype=mask.dtype)
        x, y = torch.meshgrid(axis, axis, indexing='ij')
        xy = torch.stack([x, y], dim=-1).reshape(1, g*g, 2)
        xy = xy.expand(b, -1, -1)                      # [B,g*g,2]
        queries = self.query_projection(torch.cat([pixels, xy], dim=-1))
        # queries [B,Q,64], keys/values [B,P,64], Q=g*g.
        # True in key_padding_mask means IGNORE that path.
        context, _ = self.attention(
            queries, tokens, tokens,
            key_padding_mask=~valid.flatten(1), need_weights=False,
        )                                             # context [B,Q,64]
        context = context.transpose(1, 2).reshape(b, 64, g, g)
        context = self.to_image(context)               # [B,32,g,g]
        context = F.interpolate(context, size=bottom.shape[-2:],
                                mode='bilinear', align_corners=False)
        bottom = bottom + context                      # [B,32,h,w]
        prediction = self.decoder(bottom, e2, e1)      # [B,1,H,W]
        return prediction * mask
