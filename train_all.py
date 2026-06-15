"""统一训练入口 — 支持 6 个模型对比训练"""
import os, gc, sys, argparse

# 确保项目根目录在 Python Path 中
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import numpy as np
import torch.nn as nn
from tqdm import tqdm
from torch.utils.data import DataLoader

from datasets.sla_dataset import SLADataset
from models import get_model, MODELS
from config import Config

# ===========================
# Gradient Loss（同原版）
# ===========================
class GradientLoss(nn.Module):
    def __init__(self):
        super().__init__()
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        self.register_buffer("weight_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("weight_y", sobel_y.view(1, 1, 3, 3))

    def charbonnier(self, x, eps=1e-3):
        return torch.mean(torch.sqrt(x * x + eps * eps))

    def gradient(self, x):
        B, T, H, W = x.shape
        x_r = x.reshape(B * T, 1, H, W)
        x_r = torch.nn.functional.pad(x_r, (1, 1, 1, 1), mode='replicate')
        gx = torch.nn.functional.conv2d(x_r, self.weight_x, padding=0)
        gy = torch.nn.functional.conv2d(x_r, self.weight_y, padding=0)
        return gx, gy

    def forward(self, pred, target):
        pgx, pgy = self.gradient(pred)
        tgx, tgy = self.gradient(target)
        return self.charbonnier(pgx - tgx) + self.charbonnier(pgy - tgy)


def train_one_epoch(model, loader, optimizer, mse_fn, grad_fn, device, epoch, total_epochs):
    model.train()
    total_loss = total_mse = total_grad = total_mdt = 0.0
    valid_batches = 0
    pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{total_epochs}")
    for x, y in pbar:
        x, y = x.to(device), y.to(device)
        x = x.unsqueeze(2)  # [B, T, H, W] → [B, T, 1, H, W]
        optimizer.zero_grad(set_to_none=True)
        pred = model(x)
        mse = mse_fn(pred, y)
        grad = grad_fn(pred, y)
        mdt = (pred.mean(dim=1) ** 2).mean()
        loss = mse + 0.05 * grad + 0.1 * mdt
        if not torch.isfinite(loss):
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
        total_mse += mse.item()
        total_grad += grad.item()
        total_mdt += mdt.item()
        valid_batches += 1
        pbar.set_postfix(loss=f"{loss.item():.4f}")
    n = max(valid_batches, 1)
    return total_loss / n, total_mse / n, total_grad / n, total_mdt / n


@torch.no_grad()
def validate(model, loader, mse_fn, grad_fn, device):
    model.eval()
    total_loss = 0.0
    valid_batches = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        x = x.unsqueeze(2)
        pred = model(x)
        mse = mse_fn(pred, y)
        grad = grad_fn(pred, y)
        mdt = (pred.mean(dim=1) ** 2).mean()
        loss = mse + 0.05 * grad + 0.1 * mdt
        if torch.isfinite(loss):
            total_loss += loss.item()
            valid_batches += 1
    return total_loss / max(valid_batches, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, choices=list(MODELS.keys()))
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    args = parser.parse_args()

    cfg = Config()
    device = cfg.device
    if args.checkpoint_dir:
        cfg.checkpoint_dir = args.checkpoint_dir
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)

    print(f"Model: {args.model} | Device: {device} | Checkpoint: {cfg.checkpoint_dir}")

    # Data
    train_ds = SLADataset(cfg.train_path)
    val_ds = SLADataset(cfg.val_path)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)

    # Model
    model = get_model(args.model, obs_len=cfg.input_days, pred_len=cfg.pred_days, base=cfg.base).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Params: {total_params:,}")

    # MDT 物理约束加载（与 train.py 一致）
    mdt_train = torch.from_numpy(
        np.nan_to_num(np.load("/home/lab/zhangxm/tzjzllllll/wtpdmt/train_mdt.npy"))
    ).float().to(device)
    print(f"MDT loaded: shape={mdt_train.shape}, "
          f"range=[{mdt_train.min():.4f},{mdt_train.max():.4f}]")

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-6)

    mse_fn = nn.MSELoss()
    grad_fn = GradientLoss().to(device)

    # Checkpoint
    ckpt_path = os.path.join(cfg.checkpoint_dir, "latest_checkpoint.pth")
    best_path = os.path.join(cfg.checkpoint_dir, "best_model.pth")
    log_path = os.path.join(cfg.checkpoint_dir, "train_loss_log.txt")

    start_epoch, best_loss, no_improve = 0, 1e9, 0
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt.get("scheduler", scheduler.state_dict()))
        start_epoch = ckpt["epoch"] + 1
        best_loss = ckpt["best_loss"]
        no_improve = ckpt.get("no_improve", 0)
        print(f"Resumed from epoch {start_epoch}")

    if start_epoch == 0:
        with open(log_path, "w") as f:
            f.write("Epoch,Train_MSE,Train_Grad,Train_MDT,Train_Loss,Val_Loss\n")

    for epoch in range(start_epoch, cfg.epochs):
        t_loss, t_mse, t_grad, t_mdt = train_one_epoch(model, train_loader, optimizer, mse_fn, grad_fn, device, epoch, cfg.epochs)
        val_loss = validate(model, val_loader, mse_fn, grad_fn, device)
        scheduler.step(val_loss)
        lr = optimizer.param_groups[0]['lr']
        print(f"Train={t_loss:.4f} (MSE={t_mse:.4f} Grad={t_grad:.4f} MDT={t_mdt:.4f}) Val={val_loss:.4f} LR={lr:.2e}")

        if val_loss < best_loss:
            best_loss = val_loss
            no_improve = 0
            torch.save(model.state_dict(), best_path)
            print("  -> Best saved")
        else:
            no_improve += 1

        torch.save(model.state_dict(), os.path.join(cfg.checkpoint_dir, "latest_model.pth"))
        torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "best_loss": best_loss, "no_improve": no_improve}, ckpt_path)

        with open(log_path, "a") as f:
            f.write(f"{epoch+1},{t_mse:.4f},{t_grad:.4f},{t_mdt:.4f},{t_loss:.4f},{val_loss:.4f}\n")

        if no_improve >= 5:
            print(f"Early stop at epoch {epoch+1}")
            break

    print(f"Done! Best val loss = {best_loss:.4f}")


if __name__ == "__main__":
    main()
