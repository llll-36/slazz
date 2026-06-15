"""ConvLSTM Encoder-Decoder for SLA prediction.
Ref: Shi et al. "Convolutional LSTM Network" (2015)
"""
import torch
import torch.nn as nn


class ConvLSTMCell(nn.Module):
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


class ConvLSTM_ED(nn.Module):
    def __init__(self, obs_len=28, pred_len=14, base=8):
        super().__init__()
        self.obs_len = obs_len
        self.pred_len = pred_len

        self.embed = nn.Conv2d(1, base, 3, padding=1)
        self.enc_cell1 = ConvLSTMCell(base, base)
        self.enc_cell2 = ConvLSTMCell(base, base * 2)
        self.enc_cell3 = ConvLSTMCell(base * 2, base * 4)
        self.pool = nn.AvgPool2d(2)

        self.bottleneck = ConvLSTMCell(base * 4, base * 4)

        self.dec_cell3 = ConvLSTMCell(base * 4, base * 4)
        self.dec_cell2 = ConvLSTMCell(base * 2, base * 2)
        self.dec_cell1 = ConvLSTMCell(base, base)

        self.up3 = nn.ConvTranspose2d(base * 4, base * 4, 2, 2)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, 2)

        self.dec_conv3 = nn.Conv2d(base * 8, base * 4, 3, padding=1)
        self.dec_conv2 = nn.Conv2d(base * 4, base * 2, 3, padding=1)
        self.dec_conv1 = nn.Conv2d(base * 2, base, 3, padding=1)
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        B, T, _, H, W = x.shape
        base = 8

        h1 = c1 = torch.zeros(B, base, H, W, device=x.device)
        h2 = c2 = torch.zeros(B, base * 2, H // 2, W // 2, device=x.device)
        h3 = c3 = torch.zeros(B, base * 4, H // 4, W // 4, device=x.device)

        for t in range(T):
            feat = self.embed(x[:, t])
            h1, c1 = self.enc_cell1(feat, h1, c1)
            h2, c2 = self.enc_cell2(self.pool(h1), h2, c2)
            h3, c3 = self.enc_cell3(self.pool(h2), h3, c3)

        skips = [h1, h2, h3]

        hb = self.pool(h3)
        hb, cb = self.bottleneck(hb, hb, hb)  # h=c for initial
        hd3, cd3 = h3, c3
        hd2, cd2 = h2, c2
        hd1, cd1 = h1, c1

        preds = []
        for _ in range(self.pred_len):
            d3 = self.dec_conv3(torch.cat([self.up3(hb), skips[2]], dim=1))
            hd3, cd3 = self.dec_cell3(d3, hd3, cd3)
            d2 = self.dec_conv2(torch.cat([self.up2(hd3), skips[1]], dim=1))
            hd2, cd2 = self.dec_cell2(d2, hd2, cd2)
            d1 = self.dec_conv1(torch.cat([self.up1(hd2), skips[0]], dim=1))
            hd1, cd1 = self.dec_cell1(d1, hd1, cd1)
            preds.append(self.head(hd1))

        return torch.cat(preds, dim=1)
