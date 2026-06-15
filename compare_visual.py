"""TSTA_UNet vs ConvLSTM 全方位可视化对比"""
import os, sys
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import DataLoader
from scipy.stats import pearsonr

from datasets.sla_dataset import SLADataset
from models import get_model
from config import Config

cfg = Config()
device = "cuda" if torch.cuda.is_available() else "cpu"
save_dir = "results_comparison"
os.makedirs(save_dir, exist_ok=True)

# ======================
# 加载
# ======================
norm = np.load(cfg.norm_path)
mean, std = float(norm[0]), float(norm[1])

tsta = get_model("tsta_unet", obs_len=cfg.input_days, pred_len=cfg.pred_days, base=cfg.base).to(device)
tsta.load_state_dict(torch.load(os.path.join(cfg.checkpoint_dir, "best_model.pth"),
                                map_location=device, weights_only=True), strict=False)
tsta.eval()

convlstm = get_model("convlstm", obs_len=cfg.input_days, pred_len=cfg.pred_days, base=cfg.base).to(device)
convlstm.load_state_dict(torch.load(os.path.join(cfg.root, "slazz/outputs/convlstm/best_model.pth"),
                                    map_location=device, weights_only=True), strict=False)
convlstm.eval()

test_ds = SLADataset(cfg.test_path)
test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)

# ======================
# 全测试集评估
# ======================
print("Evaluating on full test set...")
daily_rmse_t = np.zeros(cfg.pred_days)
daily_mae_t  = np.zeros(cfg.pred_days)
daily_pcc_t  = np.zeros(cfg.pred_days)
daily_rmse_c = np.zeros(cfg.pred_days)
daily_mae_c  = np.zeros(cfg.pred_days)
daily_pcc_c  = np.zeros(cfg.pred_days)
sum_err_t = 0.0
sum_err_c = 0.0
n_samples = 0

with torch.no_grad():
    for x, y in tqdm(test_loader, desc="Eval"):
        xg = x.unsqueeze(2).to(device)
        pt = tsta(xg).cpu().numpy()
        pc = convlstm(xg).cpu().numpy()
        y_n = y.numpy()
        pt = (pt * std + mean) * 100
        pc = (pc * std + mean) * 100
        y_n = (y_n * std + mean) * 100

        B = pt.shape[0]
        n_samples += B
        sum_err_t += np.abs(pt - y_n).sum(axis=(0, 1))
        sum_err_c += np.abs(pc - y_n).sum(axis=(0, 1))

        for b in range(B):
            for i in range(cfg.pred_days):
                t, p_t, p_c = y_n[b, i], pt[b, i], pc[b, i]
                daily_rmse_t[i] += np.sqrt(np.mean((t - p_t)**2))
                daily_mae_t[i]  += np.mean(np.abs(t - p_t))
                daily_rmse_c[i] += np.sqrt(np.mean((t - p_c)**2))
                daily_mae_c[i]  += np.mean(np.abs(t - p_c))
                daily_pcc_t[i]  += pearsonr(t.flat, p_t.flat)[0]
                daily_pcc_c[i]  += pearsonr(t.flat, p_c.flat)[0]

daily_rmse_t /= n_samples; daily_mae_t /= n_samples; daily_pcc_t /= n_samples
daily_rmse_c /= n_samples; daily_mae_c /= n_samples; daily_pcc_c /= n_samples
mean_err_map_t = sum_err_t / (n_samples * cfg.pred_days)
mean_err_map_c = sum_err_c / (n_samples * cfg.pred_days)

# ======================
# Figure 1: 逐日 RMSE/MAE/PCC 对比
# ======================
days = np.arange(1, cfg.pred_days + 1)
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].plot(days, daily_rmse_t, 'o-', color='tab:blue', lw=2, label='TSTA_UNet')
axes[0].plot(days, daily_rmse_c, 's-', color='tab:orange', lw=2, label='ConvLSTM')
axes[0].set_title('Daily RMSE', fontweight='bold'); axes[0].set_xlabel('Day'); axes[0].set_ylabel('cm')
axes[0].set_xticks(days); axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(days, daily_mae_t, 'o-', color='tab:blue', lw=2, label='TSTA_UNet')
axes[1].plot(days, daily_mae_c, 's-', color='tab:orange', lw=2, label='ConvLSTM')
axes[1].set_title('Daily MAE', fontweight='bold'); axes[1].set_xlabel('Day'); axes[1].set_ylabel('cm')
axes[1].set_xticks(days); axes[1].legend(); axes[1].grid(alpha=0.3)

axes[2].plot(days, daily_pcc_t, 'o-', color='tab:blue', lw=2, label='TSTA_UNet')
axes[2].plot(days, daily_pcc_c, 's-', color='tab:orange', lw=2, label='ConvLSTM')
axes[2].set_title('Daily PCC', fontweight='bold'); axes[2].set_xlabel('Day'); axes[2].set_ylabel('Correlation')
axes[2].set_xticks(days); axes[2].legend(); axes[2].grid(alpha=0.3)

plt.suptitle("Full Test Set — TSTA_UNet vs ConvLSTM", fontweight='bold', fontsize=14)
plt.tight_layout()
plt.savefig(f"{save_dir}/full_daily_metrics.png", dpi=300)
plt.close()

# ======================
# Figure 2: 空间误差分布图
# ======================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
vm = max(mean_err_map_t.max(), mean_err_map_c.max())

im0 = axes[0].imshow(mean_err_map_t, cmap='hot', vmin=0, vmax=vm, origin='lower')
axes[0].set_title(f"TSTA_UNet Mean |Error|\nMean={mean_err_map_t.mean():.2f}cm", fontweight='bold')
axes[0].axis('off'); plt.colorbar(im0, ax=axes[0], fraction=0.046)

im1 = axes[1].imshow(mean_err_map_c, cmap='hot', vmin=0, vmax=vm, origin='lower')
axes[1].set_title(f"ConvLSTM Mean |Error|\nMean={mean_err_map_c.mean():.2f}cm", fontweight='bold')
axes[1].axis('off'); plt.colorbar(im1, ax=axes[1], fraction=0.046)

diff_map = mean_err_map_t - mean_err_map_c
vm2 = max(abs(diff_map.min()), abs(diff_map.max()))
im2 = axes[2].imshow(diff_map, cmap='RdBu_r', vmin=-vm2, vmax=vm2, origin='lower')
axes[2].set_title("TSTA Error - ConvLSTM Error\nBlue=TSTA better", fontweight='bold')
axes[2].axis('off'); plt.colorbar(im2, ax=axes[2], fraction=0.046)

plt.tight_layout()
plt.savefig(f"{save_dir}/spatial_error_map.png", dpi=300)
plt.close()

# ======================
# Figure 3: 散点图 (Pred vs True)
# ======================
test_loader_single = DataLoader(test_ds, batch_size=1, shuffle=True)
x_s, y_s = next(iter(test_loader_single))
xg_s = x_s.unsqueeze(2).to(device)
with torch.no_grad():
    pt_s = tsta(xg_s).cpu().numpy()
    pc_s = convlstm(xg_s).cpu().numpy()
y_s = y_s.numpy()
pt_s = (pt_s * std + mean) * 100
pc_s = (pc_s * std + mean) * 100
y_s = (y_s * std + mean) * 100

# Sample day 7
d = 6
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, pred, title, c in zip(
    axes,
    [pt_s[0, d].flatten(), pc_s[0, d].flatten(), (pt_s[0, d] - pc_s[0, d]).flatten()],
    ["TSTA_UNet", "ConvLSTM", "TSTA - ConvLSTM"],
    ['tab:blue', 'tab:orange', 'tab:green']
):
    ax.scatter(y_s[0, d].flatten(), pred, s=1, alpha=0.3, color=c)
    ax.plot([y_s[0,d].min(), y_s[0,d].max()], [y_s[0,d].min(), y_s[0,d].max()], 'k--', lw=1)
    ax.set_xlabel('True SLA (cm)'); ax.set_ylabel('Pred SLA (cm)')
    ax.set_title(title, fontweight='bold'); ax.grid(alpha=0.3)

plt.suptitle(f"Day {d+1} Scatter Plot", fontweight='bold', fontsize=14)
plt.tight_layout()
plt.savefig(f"{save_dir}/scatter_day{d+1}.png", dpi=300)
plt.close()

# ======================
# Figure 4: 多天样本预测对比
# ======================
true_14d = y_s[0]
pt14 = pt_s[0]
pc14 = pc_s[0]
vmin = min(true_14d.min(), pt14.min(), pc14.min())
vmax = max(true_14d.max(), pt14.max(), pc14.max())
show_days = [0, 2, 5, 9, 13]

fig, axes = plt.subplots(4, len(show_days), figsize=(3*len(show_days), 11))

for col, d in enumerate(show_days):
    axes[0, col].imshow(true_14d[d], cmap='jet', vmin=vmin, vmax=vmax, origin='lower')
    axes[0, col].set_title(f"GT Day {d+1}"); axes[0, col].axis('off')

    axes[1, col].imshow(pt14[d], cmap='jet', vmin=vmin, vmax=vmax, origin='lower')
    e_t = np.sqrt(np.mean((pt14[d]-true_14d[d])**2))
    axes[1, col].set_title(f"TSTA Day {d+1} RMSE={e_t:.1f}"); axes[1, col].axis('off')

    axes[2, col].imshow(pc14[d], cmap='jet', vmin=vmin, vmax=vmax, origin='lower')
    e_c = np.sqrt(np.mean((pc14[d]-true_14d[d])**2))
    axes[2, col].set_title(f"ConvLSTM Day {d+1} RMSE={e_c:.1f}"); axes[2, col].axis('off')

    diff = np.abs(pt14[d]-true_14d[d]) - np.abs(pc14[d]-true_14d[d])
    vm = max(abs(diff.min()), abs(diff.max()))
    im = axes[3, col].imshow(diff, cmap='RdBu_r', vmin=-vm, vmax=vm, origin='lower')
    axes[3, col].set_title("|Err_T|-|Err_C| Blue=TSTA+"); axes[3, col].axis('off')
    plt.colorbar(im, ax=axes[3, col], fraction=0.046)

plt.suptitle("Sample Prediction Comparison", fontweight='bold', fontsize=14)
plt.tight_layout()
plt.savefig(f"{save_dir}/sample_comparison.png", dpi=300)
plt.close()

# ======================
# Figure 5: 误差直方图
# ======================
err_t = (pt14 - true_14d).flatten()
err_c = (pc14 - true_14d).flatten()
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].hist(err_t, bins=100, density=True, alpha=0.6, color='tab:blue', label=f'TSTA (std={err_t.std():.2f})')
axes[0].hist(err_c, bins=100, density=True, alpha=0.6, color='tab:orange', label=f'ConvLSTM (std={err_c.std():.2f})')
axes[0].axvline(0, color='k', ls='--', lw=1)
axes[0].set_xlabel('Error (cm)'); axes[0].set_ylabel('Density')
axes[0].set_title('Error Distribution', fontweight='bold'); axes[0].legend()

axes[1].hist(err_t, bins=100, density=True, alpha=0.6, color='tab:blue', label='TSTA', histtype='step', lw=2)
axes[1].hist(err_c, bins=100, density=True, alpha=0.6, color='tab:orange', label='ConvLSTM', histtype='step', lw=2)
axes[1].set_xlim(-20, 20)
axes[1].axvline(0, color='k', ls='--', lw=1)
axes[1].set_xlabel('Error (cm)'); axes[1].set_ylabel('Density')
axes[1].set_title('Error Distribution (Zoom ±20cm)', fontweight='bold'); axes[1].legend()

plt.tight_layout()
plt.savefig(f"{save_dir}/error_histogram.png", dpi=300)
plt.close()

# ======================
# 打印汇总表
# ======================
print("\n" + "=" * 70)
print(f"{'Metric':<15} {'TSTA_UNet':>15} {'ConvLSTM':>15} {'Better':>15}")
print("-" * 70)
print(f"{'Mean RMSE':<15} {daily_rmse_t.mean():>15.2f} {daily_rmse_c.mean():>15.2f} {'TSTA' if daily_rmse_t.mean() < daily_rmse_c.mean() else 'ConvLSTM':>15}")
print(f"{'Mean MAE':<15} {daily_mae_t.mean():>15.2f} {daily_mae_c.mean():>15.2f} {'TSTA' if daily_mae_t.mean() < daily_mae_c.mean() else 'ConvLSTM':>15}")
print(f"{'Mean PCC':<15} {daily_pcc_t.mean():>15.4f} {daily_pcc_c.mean():>15.4f} {'TSTA' if daily_pcc_t.mean() > daily_pcc_c.mean() else 'ConvLSTM':>15}")
print(f"{'Day14 RMSE':<15} {daily_rmse_t[-1]:>15.2f} {daily_rmse_c[-1]:>15.2f} {'TSTA' if daily_rmse_t[-1] < daily_rmse_c[-1] else 'ConvLSTM':>15}")
print(f"{'Day14 PCC':<15} {daily_pcc_t[-1]:>15.4f} {daily_pcc_c[-1]:>15.4f} {'TSTA' if daily_pcc_t[-1] > daily_pcc_c[-1] else 'ConvLSTM':>15}")
print(f"{'SpatialErr':<15} {mean_err_map_t.mean():>15.2f} {mean_err_map_c.mean():>15.2f} {'TSTA' if mean_err_map_t.mean() < mean_err_map_c.mean() else 'ConvLSTM':>15}")
print("=" * 70)

print(f"\nAll figures saved to {save_dir}/")
