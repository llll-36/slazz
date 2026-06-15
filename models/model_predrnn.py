"""PredRNN with ST-LSTM cells.
Ref: Wang et al. "PredRNN: Recurrent Neural Networks for Predictive Learning
using Spatiotemporal LSTMs" (NeurIPS 2017)
"""
import torch
import torch.nn as nn


class STLSTMCell(nn.Module):
    """Spatiotemporal LSTM cell with dual memory (C + M)"""
    def __init__(self, in_ch, hidden_ch, kernel_size=3):
        super().__init__()
        self.hidden_ch = hidden_ch
        pad = kernel_size // 2
        # Input gate + C memory
        self.conv_x = nn.Conv2d(in_ch + hidden_ch, 7 * hidden_ch, kernel_size, padding=pad)
        # M memory flow
        self.conv_m = nn.Conv2d(hidden_ch, 3 * hidden_ch, kernel_size, padding=pad)

    def forward(self, x, h, c, m):
        # x: [B, in_ch, H, W]
        # h, c: [B, hidden_ch, H, W] (short-term states)
        # m: [B, hidden_ch, H, W] (spatiotemporal memory)
        combined = torch.cat([x, h], dim=1)
        gates = self.conv_x(combined)
        i, f, o, g, ii, ff, gg = gates.chunk(7, dim=1)

        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)

        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)

        # M memory update (spatiotemporal flow)
        m_gates = self.conv_m(m)
        i_m, f_m, g_m = m_gates.chunk(3, dim=1)

        i_m = torch.sigmoid(ii + i_m)
        f_m = torch.sigmoid(ff + f_m)
        g_m = torch.tanh(gg + g_m)

        m_next = f_m * m + i_m * g_m

        return h_next, c_next, m_next


class PredRNN(nn.Module):
    """4-layer PredRNN with ST-LSTM"""
    def __init__(self, obs_len=28, pred_len=14, base=8):
        super().__init__()
        self.obs_len = obs_len
        self.pred_len = pred_len

        self.embed = nn.Conv2d(1, base, 3, padding=1)

        self.cell1 = STLSTMCell(base, base)
        self.cell2 = STLSTMCell(base * 2, base * 2)
        self.cell3 = STLSTMCell(base * 4, base * 4)
        self.cell4 = STLSTMCell(base * 4, base * 4)

        self.pool = nn.AvgPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)

        # Between-layer channel transitions
        self.t12 = nn.Conv2d(base, base * 2, 3, padding=1)
        self.t23 = nn.Conv2d(base * 2, base * 4, 3, padding=1)

        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        B, T, _, H, W = x.shape
        b = 8  # base

        s1 = tuple(torch.zeros(B, b, H, W, device=x.device) for _ in range(3))
        s2 = tuple(torch.zeros(B, b*2, H//2, W//2, device=x.device) for _ in range(3))
        s3 = tuple(torch.zeros(B, b*4, H//4, W//4, device=x.device) for _ in range(3))
        s4 = tuple(torch.zeros(B, b*4, H//8, W//8, device=x.device) for _ in range(3))

        # Encoder
        for t in range(T):
            feat = self.embed(x[:, t])                     # [B, 8, H, W]
            s1 = self.cell1(feat, *s1)

            f2 = self.t12(self.pool(s1[0]))                # [B, 16, H/2, W/2]
            s2 = self.cell2(f2, *s2)

            f3 = self.t23(self.pool(s2[0]))                # [B, 32, H/4, W/4]
            s3 = self.cell3(f3, *s3)

            f4 = self.pool(s3[0])                          # [B, 32, H/8, W/8]
            s4 = self.cell4(f4, *s4)

        # Decoder autoregressive rollout
        preds = []
        h1, c1, m1 = s1
        h2, c2, m2 = s2
        h3, c3, m3 = s3
        h4, c4, m4 = s4

        for _ in range(self.pred_len):
            # Get last frame as input to layer1 (approximation: use h1)
            s1 = self.cell1(h1, h1, c1, m1)

            f2 = self.t12(self.pool(s1[0]))
            s2 = self.cell2(f2, *s2)
            f3 = self.t23(self.pool(s2[0]))
            s3 = self.cell3(f3, *s3)
            f4 = self.pool(s3[0])
            s4 = self.cell4(f4, *s4)

            # Output from layer1 hidden state
            preds.append(self.head(s1[0]))

        return torch.cat(preds, dim=1)
