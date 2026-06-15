"""TCTN: 3D CNN + Transformer for spatiotemporal prediction.
Ref: "Temporal Convolutional Transformer Network for Video Prediction"
"""
import torch
import torch.nn as nn


class TimeAttention(nn.Module):
    """Temporal self-attention over time dimension"""
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        # x: [B*H*W, T, C]
        out, _ = self.attn(x, x, x)
        return self.norm(x + out)


class TCTN(nn.Module):
    """3D CNN encoder + Temporal Transformer + 3D CNN decoder"""
    def __init__(self, obs_len=28, pred_len=14, base=8):
        super().__init__()
        self.obs_len = obs_len
        self.pred_len = pred_len

        # 3D CNN Encoder: [B, 1, T, H, W] -> [B, C, T, H/p, W/p]
        self.enc = nn.Sequential(
            nn.Conv3d(1, base, (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.AvgPool3d((1, 2, 2)),                        # T, H/2, W/2

            nn.Conv3d(base, base * 2, (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
            nn.AvgPool3d((2, 2, 2)),                        # T/2, H/4, W/4

            nn.Conv3d(base * 2, base * 4, (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
        )  # output: [B, 32, T/2, H/4, W/4]

        # Temporal Transformer
        self.time_attn = TimeAttention(base * 4)

        # 3D CNN Decoder
        self.dec = nn.Sequential(
            nn.ConvTranspose3d(base * 4, base * 2, (2, 2, 2), stride=(2, 2, 2)),
            nn.ReLU(inplace=True),
            nn.Conv3d(base * 2, base * 2, (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),

            nn.ConvTranspose3d(base * 2, base, (1, 2, 2), stride=(1, 2, 2)),
            nn.ReLU(inplace=True),
            nn.Conv3d(base, base, (3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(inplace=True),
        )

        self.head = nn.Conv3d(base, 1, (3, 3, 3), padding=(1, 1, 1))

    def forward(self, x):
        B, T, _, H, W = x.shape
        # [B, T, 1, H, W] -> [B, 1, T, H, W]
        x = x.permute(0, 2, 1, 3, 4)

        enc = self.enc(x)                                   # [B, C, T', H', W']
        B, C, T_e, H_e, W_e = enc.shape

        # Temporal attention: [B*H'*W', T', C]
        enc_t = enc.permute(0, 2, 3, 4, 1).reshape(B * H_e * W_e, T_e, C)
        enc_t = self.time_attn(enc_t)
        enc_t = enc_t.reshape(B, T_e, H_e, W_e, C).permute(0, 4, 1, 2, 3)

        dec = self.dec(enc_t)                               # [B, base, T_dec, H, W]
        out = self.head(dec)                                # [B, 1, T_dec, H, W]
        out = out[:, :, -self.pred_len:]                    # [B, 1, pred_len, H, W]
        return out.squeeze(1)                               # [B, pred_len, H, W]
