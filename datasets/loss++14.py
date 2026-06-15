
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import DataLoader
from scipy.stats import pearsonr
import torch.nn.functional as F

from datasets.sla_dataset import SLADataset
from model.model import TSTA_UNet
from config import Config

# ======================
# 基础配置
# ======================
cfg = Config()

device = "cuda" if torch.cuda.is_available() else "cpu"

model_path = os.path.join(
    cfg.checkpoint_dir,
    "best_model.pth"
)

# ======================
# 加载 MDT（测试集）
# ======================
mdt_test = np.load("/home/lab/zhangxm/tzjzllllll/wtpdmt/test_mdt.npy")  # [H, W]
mdt_tensor = torch.from_numpy(mdt_test).float().to(device)
print(f"MDT loaded: shape={mdt_test.shape}, "
      f"range=[{mdt_test.min():.4f},{mdt_test.max():.4f}] m")

save_dir = "results_real_ratio"
os.makedirs(save_dir, exist_ok=True)

plt.rcParams['figure.dpi'] = 300

# ======================
# Sobel Gradient
# ======================
def sobel_gradient(img):

    sobel_x = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=np.float32)

    sobel_y = np.array([
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1]
    ], dtype=np.float32)

    img_tensor = torch.tensor(
        img,
        dtype=torch.float32
    ).unsqueeze(0).unsqueeze(0)

    weight_x = torch.tensor(
        sobel_x
    ).unsqueeze(0).unsqueeze(0)

    weight_y = torch.tensor(
        sobel_y
    ).unsqueeze(0).unsqueeze(0)

    gx = F.conv2d(
        img_tensor,
        weight_x,
        padding=1
    ).squeeze().numpy()

    gy = F.conv2d(
        img_tensor,
        weight_y,
        padding=1
    ).squeeze().numpy()

    grad = np.sqrt(gx**2 + gy**2)

    return grad


# ======================
# 加载标准化参数
# ======================
mean, std = np.load(
    os.path.join(cfg.data_dir, "norm.npy")
)

print(f"mean = {mean * 100:.2f} cm")
print(f"std  = {std * 100:.2f} cm")

# ======================
# 加载模型
# ======================
model = TSTA_UNet(base=8).to(device)

model.load_state_dict(
    torch.load(
        model_path,
        map_location=device,
        weights_only=True
    ),
    strict=False
)

model.eval()

# ======================
# 测试数据
# ======================
test_dataset = SLADataset(cfg.test_path)

test_loader = DataLoader(
    test_dataset,
    batch_size=4,
    shuffle=False
)

# =========================================================
# 整个测试集评估
# =========================================================

# 先用一个 batch 推断实际预测天数，再预分配数组
with torch.no_grad():
    _x_probe, _ = next(iter(test_loader))
    forecast_days = model(_x_probe.to(device)).shape[1]
    del _x_probe

daily_rmse = np.zeros(forecast_days)
daily_mae = np.zeros(forecast_days)
daily_pcc = np.zeros(forecast_days)
daily_grad = np.zeros(forecast_days)

# MDT 物理约束：累计所有预测 SLA，计算时间均值偏差
sum_pred_sla = 0.0   # 累加所有预测帧 [H, W]
sum_true_sla = 0.0   # 累加所有真实帧 [H, W]
num_frames = 0        # 总帧数

num_samples = 0

print(f"\n🚀 Start Testing... (forecast_days={forecast_days})")

with torch.no_grad():

    for x, y in tqdm(test_loader, desc="Testing"):

        x = x.to(device)

        pred = model(x).cpu().numpy()

        y = y.numpy()

        # ======================
        # 反标准化
        # ======================
        pred = pred * std + mean
        y = y * std + mean

        # ======================
        # m -> cm
        # ======================
        pred = pred * 100
        y = y * 100

        batch_size_current = pred.shape[0]

        # 累加所有帧用于 MDT 偏差评估
        sum_pred_sla += pred.sum(axis=(0, 1))  # sum over batch and pred_days → [H, W]
        sum_true_sla += y.sum(axis=(0, 1))
        num_frames += batch_size_current * forecast_days

        for b in range(batch_size_current):

            pred_7d = pred[b]
            true_7d = y[b]

            # ======================
            # 逐日指标
            # ======================
            for i in range(forecast_days):

                t = true_7d[i]
                p = pred_7d[i]

                # RMSE
                rmse = np.sqrt(
                    np.mean((t - p) ** 2)
                )

                # MAE
                mae = np.mean(
                    np.abs(t - p)
                )

                # PCC
                pcc, _ = pearsonr(
                    t.flatten(),
                    p.flatten()
                )

                # Gradient Loss
                grad_t = sobel_gradient(t)
                grad_p = sobel_gradient(p)

                grad_loss = np.mean(
                    np.abs(grad_t - grad_p)
                )

                daily_rmse[i] += rmse
                daily_mae[i] += mae
                daily_pcc[i] += pcc
                daily_grad[i] += grad_loss

            num_samples += 1

# ======================
# 平均
# ======================
daily_rmse /= num_samples
daily_mae /= num_samples
daily_pcc /= num_samples
daily_grad /= num_samples

# ======================
# 输出结果
# ======================
print("\n📊 Average Test Metrics")
print("-" * 80)

for i in range(forecast_days):

    print(
        f"Day {i+1:>2d} | "
        f"RMSE = {daily_rmse[i]:6.2f} cm | "
        f"MAE = {daily_mae[i]:6.2f} cm | "
        f"PCC = {daily_pcc[i]:.4f} | "
        f"Grad = {daily_grad[i]:.4f}"
    )

# ======================
# Overall Mean
# ======================
mean_rmse = daily_rmse.mean()
mean_mae = daily_mae.mean()
mean_pcc = daily_pcc.mean()
mean_grad = daily_grad.mean()

print("\n🌍 Overall Test Metrics")
print("-" * 80)

print(f"Mean RMSE = {mean_rmse:.2f} cm")
print(f"Mean MAE  = {mean_mae:.2f} cm")
print(f"Mean PCC  = {mean_pcc:.4f}")
print(f"Mean Grad = {mean_grad:.4f}")

# ======================
# MDT 物理一致性评估
# ======================
mean_pred_sla = sum_pred_sla / num_frames   # <SLA_pred> over test set [H, W]
mean_true_sla = sum_true_sla / num_frames   # <SLA_true> over test set [H, W]

mdt_bias_pred = np.abs(mean_pred_sla).mean()  # 预测偏差 (应该趋近于0)
mdt_bias_true = np.abs(mean_true_sla).mean()  # 真实偏差 (理论上也接近0)
mdt_rmse_pred = np.sqrt((mean_pred_sla ** 2).mean())  # RMSE of bias

print("\n🔬 MDT Physics Consistency")
print("-" * 80)
print(f"Mean |<SLA_pred>| = {mdt_bias_pred * 100:.4f} cm  (should → 0)")
print(f"Mean |<SLA_true>| = {mdt_bias_true * 100:.4f} cm  (reference)")
print(f"RMSE <SLA_pred>  = {mdt_rmse_pred * 100:.4f} cm")

# =========================================================
# 随机取一个样本可视化
# =========================================================
x, y = next(iter(test_loader))

with torch.no_grad():

    pred = model(x.to(device)).cpu().numpy()

y = y.numpy()

# ======================
# 反标准化
# ======================
pred = pred * std + mean
y = y * std + mean

# ======================
# m -> cm
# ======================
pred = pred * 100
y = y * 100

true_7d = y[0]
pred_7d = pred[0]

# ======================
# 查看范围
# ======================
print("\n📌 Example SLA Range (unit: cm)")
print(f"True min : {true_7d.min():.2f} cm")
print(f"True max : {true_7d.max():.2f} cm")
print(f"Pred min : {pred_7d.min():.2f} cm")
print(f"Pred max : {pred_7d.max():.2f} cm")

# =========================================================
# 可视化
# =========================================================
H, W = true_7d[0].shape
aspect_ratio = H / W

# 自动调整宽度
if forecast_days > 10:
    figsize_width = 2.5 * forecast_days
else:
    figsize_width = 3 * forecast_days

fig, axes = plt.subplots(
    3,
    forecast_days,
    figsize=(figsize_width, 6)
)

# ======================
# SLA 范围
# ======================
vmin = true_7d.min()
vmax = true_7d.max()

# ======================
# Gradient Error 范围
# ======================
err_max = 10

for i in range(forecast_days):

    # ======================
    # Ground Truth
    # ======================
    im_true = axes[0, i].imshow(
        true_7d[i],
        cmap='jet',
        vmin=vmin,
        vmax=vmax,
        origin='lower'
    )

    axes[0, i].set_title(
        f"Day {i+1}\nGround Truth",
        fontsize=10,
        fontweight='bold'
    )

    axes[0, i].axis('off')
    axes[0, i].set_aspect(aspect_ratio)

    # ======================
    # Prediction
    # ======================
    im_pred = axes[1, i].imshow(
        pred_7d[i],
        cmap='jet',
        vmin=vmin,
        vmax=vmax,
        origin='lower'
    )

    axes[1, i].set_title(
        f"Day {i+1}\nPrediction",
        fontsize=10,
        fontweight='bold'
    )

    axes[1, i].axis('off')
    axes[1, i].set_aspect(aspect_ratio)

    # ======================
    # Gradient Error
    # ======================
    grad_true = sobel_gradient(
        true_7d[i]
    )

    grad_pred = sobel_gradient(
        pred_7d[i]
    )

    grad_err = np.abs(
        grad_true - grad_pred
    )

    im_err = axes[2, i].imshow(
        grad_err,
        cmap='coolwarm',
        vmin=0,
        vmax=err_max,
        origin='lower'
    )

    sample_pcc, _ = pearsonr(
        true_7d[i].flatten(),
        pred_7d[i].flatten()
    )

    sample_grad = np.mean(grad_err)

    axes[2, i].set_title(
        f"PCC={sample_pcc:.3f}\nGrad={sample_grad:.3f}",
        fontsize=9,
        fontweight='bold'
    )

    axes[2, i].axis('off')
    axes[2, i].set_aspect(aspect_ratio)

# ======================
# 子图间距
# ======================
plt.subplots_adjust(
    bottom=0.20,
    wspace=0.05,
    hspace=0.15
)

# ======================
# SLA 色条
# ======================
cbar1_ax = fig.add_axes(
    [0.25, 0.12, 0.25, 0.02]
)

cbar1 = fig.colorbar(
    plt.cm.ScalarMappable(
        norm=plt.Normalize(vmin, vmax),
        cmap='jet'
    ),
    cax=cbar1_ax,
    orientation='horizontal'
)

cbar1.set_label(
    'Sea Level Anomaly (cm)',
    fontsize=11,
    fontweight='bold'
)

# ======================
# Gradient Error 色条
# ======================
cbar2_ax = fig.add_axes(
    [0.58, 0.12, 0.25, 0.02]
)

cbar2 = fig.colorbar(
    im_err,
    cax=cbar2_ax,
    orientation='horizontal'
)

cbar2.set_label(
    'Gradient Error',
    fontsize=11,
    fontweight='bold'
)

# ======================
# 总标题
# ======================
plt.suptitle(
    f'{forecast_days}-Day SLA Forecast',
    fontsize=16,
    fontweight='bold'
)

# ======================
# 保存主图
# ======================
plt.savefig(
    f"{save_dir}/{forecast_days}day_forecast.png",
    bbox_inches='tight'
)

plt.close()

# =========================================================
# Figure 1
# RMSE + MAE
# =========================================================
plt.figure(figsize=(8, 5))

days = np.arange(1, forecast_days + 1)

# RMSE
plt.plot(
    days,
    daily_rmse,
    marker='o',
    linewidth=2,
    label='RMSE (cm)'
)

# MAE
plt.plot(
    days,
    daily_mae,
    marker='s',
    linewidth=2,
    label='MAE (cm)'
)

plt.xticks(days)

plt.xlabel(
    'Forecast Day',
    fontsize=12,
    fontweight='bold'
)

plt.ylabel(
    'Error (cm)',
    fontsize=12,
    fontweight='bold'
)

plt.title(
    'Forecast Errors',
    fontsize=14,
    fontweight='bold'
)

plt.grid(alpha=0.3)

plt.legend(
    fontsize=10,
    frameon=True
)

plt.tight_layout()

plt.savefig(
    f"{save_dir}/rmse_mae.png",
    bbox_inches='tight'
)

plt.close()

# =========================================================
# Figure 2
# PCC + Gradient Loss
# =========================================================
fig, ax1 = plt.subplots(figsize=(8, 5))

# PCC
line1 = ax1.plot(
    days,
    daily_pcc,
    marker='^',
    linewidth=2,
    label='PCC'
)

ax1.set_xlabel(
    'Forecast Day',
    fontsize=12,
    fontweight='bold'
)

ax1.set_ylabel(
    'Pearson Correlation Coefficient',
    fontsize=12,
    fontweight='bold'
)

ax1.set_xticks(days)

ax1.grid(alpha=0.3)

# 第二坐标轴
ax2 = ax1.twinx()

line2 = ax2.plot(
    days,
    daily_grad,
    marker='d',
    linewidth=2,
    linestyle='--',
    label='Gradient Loss'
)

ax2.set_ylabel(
    'Gradient Loss',
    fontsize=12,
    fontweight='bold'
)

# 合并图例
lines = line1 + line2
labels = [l.get_label() for l in lines]

ax1.legend(
    lines,
    labels,
    loc='upper left',
    fontsize=10,
    frameon=True
)

plt.title(
    'Structure Preservation Metrics',
    fontsize=14,
    fontweight='bold'
)

plt.tight_layout()

plt.savefig(
    f"{save_dir}/pcc_gradient.png",
    bbox_inches='tight'
)

plt.close()

# =========================================================
# Loss 曲线
# =========================================================
log_path = os.path.join(
    cfg.checkpoint_dir,
    "train_loss_log.txt"
)

if os.path.exists(log_path):

    data = np.loadtxt(
        log_path,
        delimiter=',',
        skiprows=1
    )

    epochs = data[:, 0]
    train_loss = data[:, 4]   # Train_Loss（总损失）
    val_loss = data[:, 5]     # Val_Loss

    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        train_loss,
        marker='o',
        linewidth=2,
        label='Train Loss'
    )

    plt.plot(
        epochs,
        val_loss,
        marker='s',
        linewidth=2,
        label='Val Loss'
    )

    plt.xlabel(
        'Epoch',
        fontsize=12,
        fontweight='bold'
    )

    plt.ylabel(
        'Loss',
        fontsize=12,
        fontweight='bold'
    )

    plt.title(
        'Training Loss Curve',
        fontsize=14,
        fontweight='bold'
    )

    plt.grid(alpha=0.3)

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        f"{save_dir}/loss_curve.png",
        bbox_inches='tight'
    )

    plt.close()

    print("✅ Loss curve saved!")

print("\n✅ Visualization saved successfully!")
print(f"📁 Save directory: {save_dir}")

