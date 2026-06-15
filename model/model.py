import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================
# 1. STA 空间注意力 (保持原样)
# =========================
class STA(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 8, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        w = self.avg_pool(x)
        w = self.fc(w)
        return x * w


# =========================
# 2. TTA 时序注意力 (保持原样)
# =========================
class TTA(nn.Module):
    def __init__(self, channels, win_size=7):
        super().__init__()
        self.win_size = win_size
        # kernel_size 随窗口大小增长，实现真正的多尺度时序感受野
        _kernel_map = {7: 3, 14: 5, 28: 7}
        k = _kernel_map.get(win_size, 3)
        self.conv = nn.Conv1d(channels, channels, k, padding=k // 2)
        self.bn = nn.BatchNorm1d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        feat = self.act(self.bn(self.conv(x)))
        score = feat.mean(dim=1)

        score = torch.clamp(score, min=-50.0, max=50.0)
        score = score - score.max(dim=-1, keepdim=True)[0]
        score = torch.softmax(score, dim=-1) + 1e-8
        score = score / score.sum(dim=-1, keepdim=True)

        score = score.unsqueeze(1)
        feat = feat * score
        return feat


# =========================
# 3. LightTTA 轻量化解码时序修正 (保持原样)
# =========================
class LightTTA(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.dw = nn.Conv1d(channels, channels, 3, padding=1, groups=channels)
        self.pw = nn.Conv1d(channels, channels, 1)
        self.gate = nn.Sequential(
            nn.Conv1d(channels, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        identity = x
        x = self.pw(self.dw(x))
        x = x * self.gate(x)
        return x + identity


# =========================
# 4. TSTA 矩阵化时空注意力模块 (保持原样)
# =========================
class TSTA(nn.Module):
    def __init__(self, channels, patch=16):
        super().__init__()
        self.sta = STA(channels)
        self.tta7 = TTA(channels, win_size=7)
        self.tta14 = TTA(channels, win_size=14)
        self.tta28 = TTA(channels, win_size=28)

        self.fusion = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )
        self.patch = patch

    def forward(self, x):
        B, T, C, H, W = x.shape
        p = self.patch
        Hp, Wp = (H // p) * p, (W // p) * p

        x = self.sta(x.reshape(B * T, C, H, W)).view(B, T, C, H, W)

        max_win = 28
        # 复制第一帧填充，避免零填充在标准化空间引入系统偏差
        pad = x[:, 0:1].repeat(1, max_win - 1, 1, 1, 1)
        x_pad = torch.cat([pad, x], dim=1)

        idx7 = torch.arange(T, device=x.device).unsqueeze(1) + torch.arange(max_win - 7, max_win,
                                                                            device=x.device).unsqueeze(0)
        win7 = x_pad[:, idx7]

        idx14 = torch.arange(T, device=x.device).unsqueeze(1) + torch.arange(max_win - 14, max_win,
                                                                             device=x.device).unsqueeze(0)
        win14 = x_pad[:, idx14]

        idx28 = torch.arange(T, device=x.device).unsqueeze(1) + torch.arange(0, max_win, device=x.device).unsqueeze(0)
        win28 = x_pad[:, idx28]

        def process_window(win, win_size, tta_module):
            w = win[:, :, :, :, :Hp, :Wp]
            w = w.permute(0, 1, 4, 5, 3, 2)
            w = w.reshape(B, T, Hp // p, p, Wp // p, p, C, win_size)
            w = w.mean(dim=(3, 5))

            B_T_HW = B * T * (Hp // p) * (Wp // p)
            w = w.reshape(B_T_HW, C, win_size)
            w = tta_module(w)

            w = w.reshape(B, T, Hp // p, Wp // p, C, win_size)
            out = w[:, :, :, :, :, -1]
            return out.permute(0, 1, 4, 2, 3)

        out7 = process_window(win7, 7, self.tta7)
        out14 = process_window(win14, 14, self.tta14)
        out28 = process_window(win28, 28, self.tta28)

        multi_feats = torch.cat([out7, out14, out28], dim=2)
        multi_feats = multi_feats.view(B * T, C * 3, Hp // p, Wp // p)

        out_fused = F.interpolate(multi_feats, size=(H, W), mode='bilinear', align_corners=False)
        out_fused = self.fusion(out_fused)

        return out_fused.view(B, T, C, H, W)


# =========================
# 5. CTSTA 全局时空注意力（含真正时序自注意力）
# =========================
class CTSTA(nn.Module):
    def __init__(self, dim, pool_size=2, num_heads=4):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.pool = nn.AdaptiveAvgPool2d(pool_size)
        self.pool_size = pool_size
        # 时序自注意力：在 T 维度跨时间步建模
        self.temporal_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x):
        B, T, C, H, W = x.shape
        p = self.pool_size

        # 1. 空间池化 -> [B*T, C, p, p]
        out = self.pool(x.view(B * T, C, H, W))

        # 2. [B*T, C, p, p] -> [B, T, p*p, C]，空间 LayerNorm
        out = out.permute(0, 2, 3, 1).reshape(B, T, p * p, C)
        out = self.norm(out)

        # 3. 时序自注意力：对每个空间位置在 T 维度做 attention
        # [B, T, p*p, C] -> [B*p*p, T, C]
        out_t = out.permute(0, 2, 1, 3).reshape(B * p * p, T, C)
        attn_out, _ = self.temporal_attn(out_t, out_t, out_t)
        out_t = self.norm2(out_t + attn_out)
        # [B*p*p, T, C] -> [B, T, p*p, C]
        out = out_t.reshape(B, p * p, T, C).permute(0, 2, 1, 3)

        # 4. 恢复空间分辨率 -> [B*T, C, H, W]
        out = out.reshape(B * T, p, p, C).permute(0, 3, 1, 2)
        out = F.interpolate(out, size=(H, W), mode='bilinear', align_corners=False)

        return out.view(B, T, C, H, W)


# =========================
# 6. Encoder Block (保持原样)
# =========================
class Block(nn.Module):
    def __init__(self, in_ch, out_ch, patch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.tsta = TSTA(out_ch, patch=patch)

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = self.conv(x.reshape(B * T, C, H, W))
        x = x.view(B, T, -1, H, W)
        return self.tsta(x)


# =========================
# 7. Decoder Block (🌟 时空并行解码重构版)
# =========================
class DecoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch, patch_size=2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.ReLU(inplace=True)
        )
        # 💥 引入空间解码通道，守护涡旋图像边缘清晰度
        self.sta = STA(out_ch)
        self.tta = LightTTA(out_ch)
        self.patch_size = patch_size

    def forward(self, x):
        B, T, C, H, W = x.shape
        p = self.patch_size

        # 基础卷积特征融合
        x = self.conv(x.reshape(B * T, C, H, W))
        x = x.view(B, T, -1, H, W)

        # 🌟【通道一：空间显式自适应解码 (STA)】
        s_feat = self.sta(x.view(B * T, -1, H, W)).view(B, T, -1, H, W)

        # 🌟【通道二：空间分块局部时序解码 (TTA)】
        # 杜绝全局一刀切的 mean(dim=[3,4])，采用 Patch 分割保留空间局域特征
        Hp, Wp = (H // p) * p, (W // p) * p
        x_cropped = x[:, :, :, :Hp, :Wp]

        # 块内局部平均化
        t_feat = x_cropped.view(B, T, -1, Hp // p, p, Wp // p, p).mean(dim=(4, 6))
        H_p, W_p = Hp // p, Wp // p

        # 变换匹配 LightTTA 输入: [Batch_Spatial, Channels, Time]
        t_feat = t_feat.permute(0, 3, 4, 2, 1).reshape(B * H_p * W_p, -1, T)
        t_feat = self.tta(t_feat)

        # 恢复维度结构
        t_feat = t_feat.view(B, H_p, W_p, -1, T).permute(0, 4, 3, 1, 2)  # [B, T, C, H_p, W_p]
        t_feat = t_feat.reshape(B * T, -1, H_p, W_p)

        # 💥 双线性上采样平滑：使生成的 SLA 等值线平滑连续，极度有利于 eddy-tracker 圈定闭合线
        t_feat = F.interpolate(t_feat, size=(H, W), mode='bilinear', align_corners=False)
        t_feat = t_feat.view(B, T, -1, H, W)

        # 残差多通道聚合
        return x + s_feat + t_feat


# =========================
# 8. UNet 核心 (🌟 重新配置了 Decoder 专属 Patch 尺度)
# =========================
class UNet(nn.Module):
    def __init__(self, in_channels=1, base=16, obs_len=28):
        super().__init__()
        self.obs_len = obs_len
        self.pool = nn.AvgPool2d(2)

        # Encoder 层级
        self.e1 = Block(in_channels, base, patch=4)  # 160x240 -> 40x60
        self.e2 = Block(base, base * 2, patch=4)  # 80x120  -> 20x30
        self.e3 = Block(base * 2, base * 4, patch=8)  # 40x60   -> 5x7
        self.e4 = Block(base * 4, base * 8, patch=8)  # 20x30   -> 2x3
        self.e5 = Block(base * 8, base * 16, patch=5)  # 10x15   -> 2x3 (修复空间坍塌)

        self.ctsta = CTSTA(base * 16, pool_size=2)  # 💥 内部聚合维持 2x2 分辨率

        # Decoder 恢复层级 (根据各层空间分辨率，合理指定 patch_size 以贴合中尺度涡旋大小)
        # Decoder 恢复层级（请对齐这四行配置）
        self.up5 = nn.ConvTranspose2d(base * 16, base * 8, 2, 2)
        self.d5 = DecoderBlock(base * 16, base * 8, patch_size=2)  # 128 -> 64

        self.up4 = nn.ConvTranspose2d(base * 8, base * 4, 2, 2)
        self.d4 = DecoderBlock(base * 8, base * 4, patch_size=2)  # 64 -> 32

        self.up3 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2)
        self.d3 = DecoderBlock(base * 4, base * 2, patch_size=4)  # up3输出base*2 + e2输出base*2 = base*4，正确

        self.up2 = nn.ConvTranspose2d(base * 2, base, 2, 2)
        self.d2 = DecoderBlock(base * 2, base, patch_size=4)  # 16 -> 8

        self.out = nn.Conv2d(base, base, 1)

    def forward(self, x):
        BT, C, H, W = x.shape
        T = self.obs_len
        B = BT // T
        x = x.view(B, T, C, H, W)

        # Encoder
        e1 = self.e1(x)

        e2_in = self.pool(e1.flatten(0, 1)).view(B, T, -1, H // 2, W // 2)
        e2 = self.e2(e2_in)

        e3_in = self.pool(e2.flatten(0, 1)).view(B, T, -1, H // 4, W // 4)
        e3 = self.e3(e3_in)

        e4_in = self.pool(e3.flatten(0, 1)).view(B, T, -1, H // 8, W // 8)
        e4 = self.e4(e4_in)

        e5_in = self.pool(e4.flatten(0, 1)).view(B, T, -1, H // 16, W // 16)
        e5 = self.e5(e5_in)

        # 💥 元素级相乘融合，完美矩阵结构广播
        e5 = e5 * self.ctsta(e5)

        # Decoder 阶段
        d5 = self.up5(e5.flatten(0, 1))
        d5 = torch.cat([d5, e4.flatten(0, 1)], dim=1)
        d5 = self.d5(d5.view(B, T, -1, H // 8, W // 8))

        d4 = self.up4(d5.flatten(0, 1))
        d4 = torch.cat([d4, e3.flatten(0, 1)], dim=1)
        d4 = self.d4(d4.view(B, T, -1, H // 4, W // 4))

        d3 = self.up3(d4.flatten(0, 1))
        d3 = torch.cat([d3, e2.flatten(0, 1)], dim=1)
        # up3(base*4->base*2) concat e2(base*2) = base*4，与 DecoderBlock(base*4, base*2) 对齐
        d3 = self.d3(d3.view(B, T, -1, H // 2, W // 2))

        d2 = self.up2(d3.flatten(0, 1))
        d2 = torch.cat([d2, e1.flatten(0, 1)], dim=1)
        d2 = self.d2(d2.view(B, T, -1, H, W))

        return self.out(d2.flatten(0, 1))


# =========================
# 9. TSTA_UNet 最终预测封装模型 (保持原样)
# =========================
class TSTA_UNet(nn.Module):
    def __init__(self, obs_len=28, pred_len=14, base=8):
        super().__init__()
        self.unet = UNet(5, base, obs_len=obs_len)
        self.head = nn.Conv2d(base, pred_len, 1)

    def forward(self, x):
        if x.dim() == 4:
            x = x.unsqueeze(2)
        B, T, C, H, W = x.shape

        lat_deg = torch.linspace(-20, 20, H, device=x.device)
        lon_deg = torch.linspace(120, 180, W, device=x.device)

        lat_rad = torch.deg2rad(lat_deg)
        lon_rad = torch.deg2rad(lon_deg)

        lat_sin = torch.sin(lat_rad).view(1, 1, 1, H, 1).expand(B, T, 1, H, W)
        lat_cos = torch.cos(lat_rad).view(1, 1, 1, H, 1).expand(B, T, 1, H, W)
        lon_sin = torch.sin(lon_rad).view(1, 1, 1, 1, W).expand(B, T, 1, H, W)
        lon_cos = torch.cos(lon_rad).view(1, 1, 1, 1, W).expand(B, T, 1, H, W)

        x = torch.cat([x, lat_sin, lat_cos, lon_sin, lon_cos], dim=2)

        feat = self.unet(x.flatten(0, 1))
        feat = feat.view(B, T, -1, H, W)[:, -1]

        delta = self.head(feat)
        last = x[:, -1, 0:1]
        output = last + delta

        # output = torch.clamp(output, min=-15.0, max=15.0)  5.28  clamp会截断梯度，现在需要的是学习极值边缘，删除后损失可能会增加

        return output