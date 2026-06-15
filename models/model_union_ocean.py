"""UniOcean: Multi-scale CNN + Cross-Attention for ocean prediction.
Simplified from the UniOcean concept: multi-scale feature pyramid +
cross-spatial attention + multi-step prediction head.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossScaleAttention(nn.Module):
    """Cross-attention between different spatial scales"""
    def __init__(self, fine_dim, num_heads=4):
        super().__init__()
        self.proj_kv = nn.Linear(fine_dim * 4, fine_dim)  # coarse always 4× fine
        self.attn = nn.MultiheadAttention(fine_dim, num_heads, batch_first=True)

    def forward(self, fine, coarse):
        # fine: [B, C_f, H_f, W_f], coarse: [B, C_c, H_c, W_c]
        B, Cf, Hf, Wf = fine.shape

        q = fine.flatten(2).transpose(1, 2)                # [B, Hf*Wf, Cf]
        kv = coarse.flatten(2).transpose(1, 2)             # [B, Hc*Wc, Cc]
        kv = self.proj_kv(kv)                               # [B, Hc*Wc, Cf]

        out, _ = self.attn(q, kv, kv)
        return out.transpose(1, 2).reshape(B, Cf, Hf, Wf)


class ScaleBlock(nn.Module):
    """Single scale feature extraction block"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class UniOcean(nn.Module):
    """Unified Ocean model with multi-scale features and cross-attention"""
    def __init__(self, obs_len=28, pred_len=14, base=8):
        super().__init__()
        self.obs_len = obs_len
        self.pred_len = pred_len

        # Time encoding
        self.time_conv = nn.Conv1d(1, obs_len, 3, padding=1)

        # Multi-scale encoders (3 scales)
        self.scale0 = ScaleBlock(obs_len, base)             # full res
        self.pool1 = nn.AvgPool2d(2)
        self.scale1 = ScaleBlock(base, base * 2)            # H/2, W/2
        self.pool2 = nn.AvgPool2d(2)
        self.scale2 = ScaleBlock(base * 2, base * 4)        # H/4, W/4

        # Cross-scale attention
        self.cross_attn_high = CrossScaleAttention(base)        # coarse → fine
        self.cross_attn_mid = CrossScaleAttention(base * 2)    # coarse → mid

        # Fusion
        self.fusion_high = nn.Conv2d(base + base, base, 1)
        self.fusion_mid = nn.Conv2d(base * 2 + base * 2, base * 2, 1)

        # Decoder with upsampling
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2)
        self.dec2 = ScaleBlock(base * 4, base * 2)          # base*2(mid) + base*2(up) = base*4
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, 2)
        self.dec1 = ScaleBlock(base * 2, base)              # base(high) + base(up) = base*2

        self.head = nn.Conv2d(base, pred_len, 1)

    def forward(self, x):
        B, T, C_in, H, W = x.shape

        # Stack time as channels
        x = x.squeeze(2)                                    # [B, T, H, W]

        # Multi-scale encoding
        f0 = self.scale0(x)                                 # [B, base, H, W]
        f1 = self.scale1(self.pool1(f0))                   # [B, base*2, H/2, W/2]
        f2 = self.scale2(self.pool2(f1))                   # [B, base*4, H/4, W/4]

        # Cross-scale attention: coarse informs fine
        ca_high = self.cross_attn_high(f0, f2)             # [B, base, H, W]
        ca_mid = self.cross_attn_mid(f1, f2)               # [B, base*2, H/2, W/2]

        f0_fused = self.fusion_high(torch.cat([f0, ca_high], dim=1))
        f1_fused = self.fusion_mid(torch.cat([f1, ca_mid], dim=1))

        # Decoder
        d2 = self.up2(f2)                                   # [B, base*2, H/2, W/2]
        d2 = self.dec2(torch.cat([d2, f1_fused], dim=1))   # [B, base*2, H/2, W/2]
        d1 = self.up1(d2)                                   # [B, base, H, W]
        d1 = self.dec1(torch.cat([d1, f0_fused], dim=1))   # [B, base, H, W]

        return self.head(d1)                                # [B, pred_len, H, W]
