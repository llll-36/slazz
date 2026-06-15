# ===========================
# train.py 低显存稳定版
# 支持断点续训
# 不会 OOM！速度快！不掉点！
# ===========================

import os
import gc
import torch
import numpy as np
#
# 新增 5.28  梯度损失

import torch.nn as nn
import torch.nn.functional as F

from tqdm import tqdm
from torch.utils.data import DataLoader

from datasets.sla_dataset import SLADataset
from model.model import TSTA_UNet
from config import Config

# ===========================5.28 新增
class GradientLoss(nn.Module):

    def __init__(self):
        super().__init__()

        sobel_x = torch.tensor([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ], dtype=torch.float32)

        sobel_y = torch.tensor([
            [-1, -2, -1],
            [0, 0, 0],
            [1, 2, 1]
        ], dtype=torch.float32)

        self.register_buffer(
            "weight_x",
            sobel_x.view(1, 1, 3, 3)
        )

        self.register_buffer(
            "weight_y",
            sobel_y.view(1, 1, 3, 3)
        )

    # =========================
    # Charbonnier Loss
    # =========================
    def charbonnier(self, x, eps=1e-3):

        return torch.mean(
            torch.sqrt(x * x + eps * eps)
        )

    # =========================
    # Gradient
    # =========================
    def gradient(self, x):

        # x shape:
        # [B, T, H, W]

        B, T, H, W = x.shape

        x = x.reshape(B * T, 1, H, W)

        # replicate padding
        x = F.pad(
            x,
            (1, 1, 1, 1),
            mode='replicate'
        )

        gx = F.conv2d(
            x,
            self.weight_x,
            padding=0
        )

        gy = F.conv2d(
            x,
            self.weight_y,
            padding=0
        )

        return gx, gy


    def forward(self, pred, target):

        pred_gx, pred_gy = self.gradient(pred)
        true_gx, true_gy = self.gradient(target)

        loss_x = self.charbonnier(
            pred_gx - true_gx
        )

        loss_y = self.charbonnier(
            pred_gy - true_gy
        )

        return loss_x + loss_y
# ===========================
# ===========================
# 显存防碎片配置
# ===========================
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"
torch.backends.cudnn.benchmark = True

# ===========================
# 配置
# ===========================
cfg = Config()
os.makedirs(cfg.checkpoint_dir, exist_ok=True)

# ===========================
# 加载 MDT 物理约束
# ===========================
mdt_train = torch.from_numpy(
    np.load("/home/lab/zhangxm/tzjzllllll/wtpdmt/train_mdt.npy")
).float().to(cfg.device)  # [H, W]

print(f"MDT loaded: shape={mdt_train.shape}, "
      f"range=[{mdt_train.min():.4f},{mdt_train.max():.4f}]")

# ===========================
# 数据集（batch=1 不动）
# ===========================
train_dataset = SLADataset(cfg.train_path)
val_dataset   = SLADataset(cfg.val_path)
test_dataset  = SLADataset(cfg.test_path)

# 5.21修改后的 DataLoader 配置
train_loader = DataLoader(
    train_dataset,
    batch_size=cfg.batch_size,
    shuffle=True,
    num_workers=4,        # 适度增加抗抖动
    pin_memory=True,      # ⚡ 关键：开启锁页内存，极大加快数据从内存拷贝到显存（.to(device)）的速度
    persistent_workers=True # 保持工作进程常驻，避免每个 Epoch 重新创建进程带来卡顿
)

val_loader = DataLoader(
    val_dataset,
    batch_size=cfg.batch_size,
    shuffle=False,
    num_workers=4,
    pin_memory=True,
    persistent_workers=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=cfg.batch_size,
    shuffle=False,
    num_workers=4,
    pin_memory=True,
    persistent_workers=True
)
# ===========================
# 模型
# ===========================
device = cfg.device
# model = TSTA_UNet().to(device)
model = TSTA_UNet(pred_len=cfg.pred_days).to(device)

# 新加5.22
# =========================================================
# 📊 [新增] 独立模型架构摘要打印（不影响原有训练逻辑）
# =========================================================
try:
    from thop import profile

    # 模拟一个符合你模型输入尺寸的伪输入 (Batch_size=1, Channels=28, H=160, W=240)
    # 这里的 28 对应你输入的 28 天历史数据，160 和 240 对应你的空间网格大小
    dummy_input = torch.randn(1, 28, 160, 240).to(device)

    # 计算 FLOPs 和参数量
    flops, params = profile(model, inputs=(dummy_input,), verbose=False)
    gflops = flops / 1e9  # 转换为 GFLOPs

    # 统计层数 (只统计具有可学习参数的层/模块)
    layers_count = len([m for m in model.modules() if len(list(m.parameters())) > 0])

    # 统计总参数量和需要梯度的参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("\n" + "=" * 60)
    print(f"📦 final_model_light summary: "
          f"{layers_count} layers, "
          f"{total_params:,} parameters, "
          f"{trainable_params:,} gradients, "
          f"{gflops:.1f} GFLOPs")
    print("=" * 60 + "\n")

    # 及时释放伪数据显存
    del dummy_input
    torch.cuda.empty_cache()
except ImportError:
    print("\n⚠️ 提示：未安装 thop 库，无法计算 GFLOPs。请运行 'pip install thop' 以启用完整摘要。")
    # 退化版：如果没安装库，只打印参数量
    layers_count = len([m for m in model.modules() if len(list(m.parameters())) > 0])
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"\n📦 final_model_light summary: {layers_count} layers, {total_params:,} parameters, {trainable_params:,} gradients\n")
# =========================================================

optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
scheduler = torch       .optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-6
)

mse_loss_fn = torch.nn.MSELoss()
grad_loss_fn = GradientLoss().to(device)

# scaler = torch.cuda.amp.GradScaler() 5.21

best_loss = 1e9
start_epoch = 0
early_stop_patience = 10
no_improve_epochs = 0

# ===========================
# checkpoint 路径
# ===========================
best_model_path = os.path.join(
    cfg.checkpoint_dir,
    "best_model.pth"
)

latest_model_path = os.path.join(
    cfg.checkpoint_dir,
    "latest_model.pth"
)

checkpoint_path = os.path.join(
    cfg.checkpoint_dir,
    "latest_checkpoint.pth"
)

# ===========================
# 自动恢复训练
# ===========================
if os.path.exists(checkpoint_path):

    print("🔄 检测到 checkpoint，恢复训练...")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    model.load_state_dict(checkpoint["model"])

    optimizer.load_state_dict(
        checkpoint["optimizer"]
    )

    if "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])

    start_epoch = checkpoint["epoch"] + 1

    best_loss = checkpoint["best_loss"]
    no_improve_epochs = checkpoint.get("no_improve_epochs", 0)

    print(f"✅ 已恢复到 Epoch {start_epoch}")

# =========================================================
# 📊 [新增] 初始化 Loss 日志记录文件5.22
# =========================================================
log_file_path = os.path.join(cfg.checkpoint_dir, "train_loss_log.txt")
# 如果是第一次从头训练(start_epoch==0)，先写入表头；如果是断点续训，则不覆盖继续追加
if start_epoch == 0:
    with open(log_file_path, "w", encoding="utf-8") as f:
        f.write("Epoch,Train_MSE,Train_Grad,Train_MDT,Train_Loss,Val_Loss\n")
# =========================================================
# ===========================
# 训练
# ===========================
# ===========================
# 训练 (彻底移除 AMP 混合精度，换用纯 FP32 稳定版)
# ===========================
print("🚀 开始训练...")

for epoch in range(start_epoch, cfg.epochs):

    model.train()
    total_loss = 0
    total_mse_train = 0
    total_grad_train = 0
    total_mdt_train = 0
    valid_train_batches = 0

    pbar = tqdm(
        train_loader,
        desc=f"Epoch {epoch + 1}/{cfg.epochs}"
    )

    for x, y in pbar:
        x = x.to(device)
        y = y.to(device)

        # 梯度清零
        optimizer.zero_grad(set_to_none=True)

        # 💥 纯 FP32 前向传播 (删除了 with torch.cuda.amp.autocast())
        pred = model(x)
        # ===========================
        # MSE Loss
        # ===========================
        mse_loss = mse_loss_fn(pred, y)
        # ===========================
        # Gradient Loss
        # ===========================
        grad_loss = grad_loss_fn(pred, y)
        # ===========================
        # MDT Physics Loss: <SLA> → 0
        # ===========================
        mdt_loss = (pred.mean(dim=(0, 1)) ** 2).mean()
        # ===========================
        # Total Loss
        # ===========================
        loss = mse_loss + 0.05 * grad_loss + 0.1 * mdt_loss

        # NaN/Inf保护
        if not torch.isfinite(loss):
            print("⚠️ loss 非有限值，跳过本批次")
            del x, y, pred, loss
            continue

        # 💥 标准反向传播与梯度裁剪
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        total_mse_train += mse_loss.item()
        total_grad_train += grad_loss.item()
        total_mdt_train += mdt_loss.item()
        valid_train_batches += 1
        pbar.set_postfix(loss=f"{loss.item():.6f}", mdt=f"{mdt_loss.item():.6f}")

        # 释放显存
        del x, y, pred, loss

    if valid_train_batches > 0:
        avg_train = total_loss / valid_train_batches
        avg_mse_train = total_mse_train / valid_train_batches
        avg_grad_train = total_grad_train / valid_train_batches
        avg_mdt_train = total_mdt_train / valid_train_batches
    else:
        avg_train = avg_mse_train = avg_grad_train = avg_mdt_train = float('nan')
    print(f"✅ Train Loss: {avg_train:.6f}  (MSE={avg_mse_train:.6f}, Grad={avg_grad_train:.6f}, MDT={avg_mdt_train:.6f})")

    # ===========================
    # 验证 (纯 FP32 稳定版)
    # ===========================
    model.eval()
    val_loss = 0
    valid_batches = 0

    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device)
            y = y.to(device)

            # 前向传播
            pred = model(x)
            mse_loss = mse_loss_fn(pred, y)
            grad_loss = grad_loss_fn(pred, y)
            mdt_loss = (pred.mean(dim=(0, 1)) ** 2).mean()
            loss = mse_loss + 0.05 * grad_loss + 0.01 * mdt_loss

            # 拦截验证集异常
            if not torch.isfinite(loss):
                print("⚠️ 验证集检测到非有限 Loss，单步跳过")
                continue

            val_loss += loss.item()
            valid_batches += 1

            del x, y, pred, loss

    # 防止分母为 0
    if valid_batches > 0:
        avg_val = val_loss / valid_batches
        print(f"✅ Val Loss: {avg_val:.6f}")
    else:
        avg_val = 1e9
        print("❌ 警告：整个验证集全部沦陷为 nan！")

    # ===========================
    # 学习率调度
    # ===========================
    scheduler.step(avg_val)
    current_lr = optimizer.param_groups[0]['lr']
    print(f"📉 Current LR: {current_lr:.2e}")

    # ===========================
    # 早停 & 保存最佳模型
    # ===========================
    if avg_val < best_loss:
        best_loss = avg_val
        no_improve_epochs = 0
        torch.save(model.state_dict(), best_model_path)
        print("✅ 已保存最佳模型")
    else:
        no_improve_epochs += 1
        print(f"⚠️ 未改善 {no_improve_epochs}/{early_stop_patience}")

    # 每轮都保存 latest model
    torch.save(model.state_dict(), latest_model_path)

    # 保存完整 checkpoint
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "best_loss": best_loss,
        "no_improve_epochs": no_improve_epochs
    }, checkpoint_path)

    print("✅ 已保存 checkpoint")

    # ===========================
    # 早停判断
    # ===========================
    if no_improve_epochs >= early_stop_patience:
        print(f"\n🛑 早停触发：连续 {early_stop_patience} 轮验证集无改善，停止训练。")
        break

    # =========================================================
    # 📊 [新增] 将当前 Epoch 的 Loss 追加写入日志文件5.22
    # =========================================================
    with open(log_file_path, "a", encoding="utf-8") as f:
        f.write(f"{epoch + 1},{avg_mse_train:.6f},{avg_grad_train:.6f},{avg_mdt_train:.6f},{avg_train:.6f},{avg_val:.6f}\n")
    # =========================================================

    # 清理显存碎片
    gc.collect()
    torch.cuda.empty_cache()

# ===========================
# 测试 (纯 FP32 稳定版)
# ===========================
print("\n🎯 开始测试...")

model.load_state_dict(
    torch.load(best_model_path, map_location=device)
)
model.eval()

total_mse = 0
total_grad = 0
test_batches = 0

with torch.no_grad():
    for x, y in tqdm(test_loader, desc="Testing"):
        x = x.to(device)
        y = y.to(device)

        pred = model(x)
        mse_loss = mse_loss_fn(pred, y)
        grad_loss = grad_loss_fn(pred, y)

        if torch.isfinite(mse_loss) and torch.isfinite(grad_loss):
            total_mse += mse_loss.item()
            total_grad += grad_loss.item()
            test_batches += 1

        del x, y, pred, mse_loss, grad_loss

if test_batches > 0:
    avg_mse = total_mse / test_batches
    avg_grad = total_grad / test_batches
    rmse = np.sqrt(avg_mse)

    print(f"\n🎉 Final Test RMSE  : {rmse:.6f}")
    print(f"🎉 Final Grad Loss  : {avg_grad:.6f}")

else:
    print("\n❌ 测试失败，所有 Batch 均为非有限值！")