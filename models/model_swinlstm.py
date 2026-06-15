"""SwinLSTM: Swin Transformer + ConvLSTM hybrid.
Ref: "SwinLSTM: Improving Spatiotemporal Prediction Accuracy using Swin
Transformer and LSTM" (ICCV 2023)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvLSTMCell(nn.Module):
    """Inline ConvLSTM cell"""
    def __init__(self, in_ch, hidden_ch, kernel_size=3):
        super().__init__()
        self.hidden_ch = hidden_ch
        pad = kernel_size // 2
        self.conv = nn.Conv2d(in_ch + hidden_ch, 4 * hidden_ch, kernel_size, padding=pad)

    def forward(self, x, h, c):
        combined = torch.cat([x, h], dim=1)
        i, f, o, g = self.conv(combined).chunk(4, dim=1)
        c_next = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h_next = torch.sigmoid(o) * torch.tanh(c_next)
        return h_next, c_next


class SwinBlock(nn.Module):
    """Simplified Swin Transformer block with window attention"""
    def __init__(self, dim, window_size=7, num_heads=4):
        super().__init__()
        self.window_size = window_size
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, x):
        # x: [B, C, H, W]
        B, C, H, W = x.shape
        ws = self.window_size
        Hp, Wp = (H // ws) * ws, (W // ws) * ws
        x_cropped = x[:, :, :Hp, :Wp]

        # Partition into windows
        x_w = x_cropped.reshape(B, C, Hp // ws, ws, Wp // ws, ws)
        x_w = x_w.permute(0, 2, 4, 3, 5, 1).reshape(-1, ws * ws, C)

        # Self-attention within each window
        x_norm = self.norm1(x_w)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x_w = x_w + attn_out
        x_w = x_w + self.mlp(self.norm2(x_w))

        # Reverse window partition
        x_w = x_w.reshape(B, Hp // ws, Wp // ws, ws, ws, C)
        x_w = x_w.permute(0, 5, 1, 3, 2, 4).reshape(B, C, Hp, Wp)

        # Pad back if needed
        if Hp != H or Wp != W:
            out = F.pad(x_w, (0, W - Wp, 0, H - Hp))
        else:
            out = x_w
        return out + x[:, :, :out.shape[2], :out.shape[3]] * 0.0


class PatchMerging(nn.Module):
    """Downsample spatial resolution by 2x"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 2, 2)

    def forward(self, x):
        return self.conv(x)


class SwinLSTM(nn.Module):
    """Swin Transformer encoder + ConvLSTM + Swin decoder"""
    def __init__(self, obs_len=28, pred_len=14, base=8):
        super().__init__()
        self.obs_len = obs_len
        self.pred_len = pred_len

        self.embed = nn.Conv2d(1, base, 3, padding=1)

        # Swin Encoder
        self.swin1 = SwinBlock(base, window_size=8)
        self.merge1 = PatchMerging(base, base * 2)
        self.swin2 = SwinBlock(base * 2, window_size=4)
        self.merge2 = PatchMerging(base * 2, base * 4)
        self.swin3 = SwinBlock(base * 4, window_size=4)

        # ConvLSTM for temporal modeling
        self.lstm = _ConvLSTMCell(base * 4, base * 4)

        # Swin Decoder
        self.expand2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2)
        self.swin_d2 = SwinBlock(base * 2, window_size=4)
        self.expand1 = nn.ConvTranspose2d(base * 2, base, 2, 2)
        self.swin_d1 = SwinBlock(base, window_size=8)

        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        B, T, _, H, W = x.shape
        device = x.device

        # Encode all input frames
        enc_feats = []
        for t in range(T):
            f = self.embed(x[:, t])
            f = self.swin1(f)
            f2 = self.merge1(f)
            f2 = self.swin2(f2)
            f3 = self.merge2(f2)
            f3 = self.swin3(f3)
            enc_feats.append(f3)

        # ConvLSTM over encoded sequence
        h = c = torch.zeros(B, 32, enc_feats[0].shape[2], enc_feats[0].shape[3], device=device)
        for feat in enc_feats:
            h, c = self.lstm(feat, h, c)

        # Decoder autoregressive rollout
        preds = []
        for _ in range(self.pred_len):
            d2 = self.expand2(h)
            d2 = self.swin_d2(d2)
            d1 = self.expand1(d2)
            d1 = self.swin_d1(d1)
            out = self.head(d1)
            preds.append(out)

            # Feed back
            fb = self.embed(out.mean(dim=1, keepdim=True))
            fb = self.swin1(fb)
            fb = self.merge1(fb)
            fb = self.swin2(fb)
            fb = self.merge2(fb)
            fb = self.swin3(fb)
            h, c = self.lstm(fb, h, c)

        return torch.cat(preds, dim=1)
