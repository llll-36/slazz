"""统一对比评测 — 加载所有模型，同一测试集，输出对比表+图"""
import os, sys
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from torch.utils.data import DataLoader
from scipy.stats import pearsonr
import matplotlib.pyplot as plt

from datasets.sla_dataset import SLADataset
from models import get_model, MODELS
from config import Config

cfg = Config()
device = "cuda" if torch.cuda.is_available() else "cpu"

# 各模型的 checkpoint 目录（按实际路径改）
CHECKPOINT_DIRS = {
    "tsta_unet": os.path.join(cfg.root, "slazz/outputs/checkpoints/"),
    "convlstm":  os.path.join(cfg.root, "slazz/outputs/convlstm/"),
    "predrnn":   os.path.join(cfg.root, "slazz/outputs/predrnn/"),
    "tctn":      os.path.join(cfg.root, "slazz/outputs/tctn/"),
    "swinlstm":  os.path.join(cfg.root, "slazz/outputs/swinlstm/"),
    "uniocean":  os.path.join(cfg.root, "slazz/outputs/uniocean/"),
}


def sobel_gradient(img):
    """Sobel gradient magnitude"""
    sobel_x = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32)
    sobel_y = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=torch.float32)
    t = torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0)
    gx = F.conv2d(t, sobel_x.view(1,1,3,3), padding=1).squeeze().numpy()
    gy = F.conv2d(t, sobel_y.view(1,1,3,3), padding=1).squeeze().numpy()
    return np.sqrt(gx**2 + gy**2)


def evaluate_model(model, loader):
    """跑测试集，返回每日指标"""
    with torch.no_grad():
        _x, _ = next(iter(loader))
        forecast_days = model(_x.unsqueeze(2).to(device)).shape[1]

    rmse_d, mae_d, pcc_d, grad_d = np.zeros(forecast_days), np.zeros(forecast_days), np.zeros(forecast_days), np.zeros(forecast_days)
    sum_pred = 0.0
    n_samples, n_frames = 0, 0

    with torch.no_grad():
        for x, y in tqdm(loader, desc=f"Eval {model.__class__.__name__}"):
            x = x.unsqueeze(2).to(device)
            pred = model(x).cpu().numpy()
            y_np = y.numpy()

            pred = pred * cfg.norm_std + cfg.norm_mean
            y_np = y_np * cfg.norm_std + cfg.norm_mean

            B = pred.shape[0]
            n_frames += B * forecast_days
            n_samples += B
            sum_pred += pred.sum(axis=(0, 1))

            for b in range(B):
                for i in range(forecast_days):
                    t, p = y_np[b, i], pred[b, i]
                    rmse_d[i] += np.sqrt(np.mean((t-p)**2))
                    mae_d[i] += np.mean(np.abs(t-p))
                    pcc_d[i] += pearsonr(t.flat, p.flat)[0]
                    grad_d[i] += np.mean(np.abs(sobel_gradient(t) - sobel_gradient(p)))

    rmse_d /= n_samples
    mae_d /= n_samples
    pcc_d /= n_samples
    grad_d /= n_samples
    mdt_bias = np.abs(sum_pred / n_frames).mean()  # m

    return {
        "rmse": rmse_d, "mae": mae_d, "pcc": pcc_d,
        "grad": grad_d, "mdt_bias": mdt_bias,
        "mean_rmse": rmse_d.mean(), "mean_mae": mae_d.mean(),
        "mean_pcc": pcc_d.mean(), "mean_grad": grad_d.mean(),
    }


def main():
    # Load norm params
    norm = np.load(cfg.norm_path)
    cfg.norm_mean, cfg.norm_std = float(norm[0]), float(norm[1])
    print(f"Norm: mean={cfg.norm_mean*100:.1f}cm std={cfg.norm_std*100:.1f}cm")

    test_ds = SLADataset(cfg.test_path)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    results = {}
    params_count = {}

    for name in ["tsta_unet", "convlstm", "predrnn", "tctn", "swinlstm", "uniocean"]:
        ckpt = os.path.join(CHECKPOINT_DIRS[name], "best_model.pth")
        if not os.path.exists(ckpt):
            print(f"[{name}] Checkpoint not found: {ckpt}, skip")
            continue

        model = get_model(name, obs_len=cfg.input_days, pred_len=cfg.pred_days, base=cfg.base).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True), strict=False)
        model.eval()

        params_count[name] = sum(p.numel() for p in model.parameters())
        results[name] = evaluate_model(model, test_loader)
        print(f"  [{name}] RMSE={results[name]['mean_rmse']*100:.2f}cm "
              f"MAE={results[name]['mean_mae']*100:.2f}cm "
              f"PCC={results[name]['mean_pcc']:.4f} "
              f"MDT_bias={results[name]['mdt_bias']*100:.4f}cm")

    if not results:
        print("No models found!")
        return

    # ===========================
    # 汇总表格
    # ===========================
    print("\n" + "=" * 90)
    print(f"{'Model':<12} {'RMSE(cm)':>10} {'MAE(cm)':>10} {'PCC':>8} {'Grad':>8} {'MDTbias(cm)':>12} {'Params':>12}")
    print("-" * 90)
    for name in results:
        r = results[name]
        print(f"{name:<12} {r['mean_rmse']*100:>10.2f} {r['mean_mae']*100:>10.2f} "
              f"{r['mean_pcc']:>8.4f} {r['mean_grad']:>8.4f} {r['mdt_bias']*100:>12.4f} "
              f"{params_count[name]:>12,}")

    # ===========================
    # 逐日误差对比图
    # ===========================
    forecast_days = len(results[list(results.keys())[0]]["rmse"])
    days = np.arange(1, forecast_days + 1)
    colors = {"tsta_unet": "tab:blue", "convlstm": "tab:orange", "predrnn": "tab:green",
              "tctn": "tab:red", "swinlstm": "tab:purple", "uniocean": "tab:brown"}

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for name, r in results.items():
        axes[0,0].plot(days, r["rmse"]*100, 'o-', color=colors.get(name), label=name, linewidth=2)
        axes[0,1].plot(days, r["mae"]*100, 's-', color=colors.get(name), label=name, linewidth=2)
        axes[1,0].plot(days, r["pcc"], '^-', color=colors.get(name), label=name, linewidth=2)
        axes[1,1].plot(days, r["grad"], 'd-', color=colors.get(name), label=name, linewidth=2)

    for ax, title, ylabel in zip(
        [axes[0,0], axes[0,1], axes[1,0], axes[1,1]],
        ["RMSE", "MAE", "PCC", "Gradient Loss"],
        ["cm", "cm", "Correlation", "Gradient Error"]
    ):
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel("Forecast Day"); ax.set_ylabel(ylabel)
        ax.set_xticks(days); ax.grid(alpha=0.3); ax.legend(fontsize=8)

    plt.suptitle(f"{forecast_days}-Day SLA Forecast — Model Comparison", fontsize=14, fontweight='bold')
    plt.tight_layout()
    os.makedirs("results_comparison", exist_ok=True)
    plt.savefig("results_comparison/comparison_curves.png", dpi=300)
    plt.close()
    print("\nSaved: results_comparison/comparison_curves.png")

    # ===========================
    # 柱状图总览
    # ===========================
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    names = list(results.keys())
    bar_metrics = [
        ("RMSE (cm)", [results[n]["mean_rmse"]*100 for n in names]),
        ("MAE (cm)", [results[n]["mean_mae"]*100 for n in names]),
        ("PCC", [results[n]["mean_pcc"] for n in names]),
        ("MDT Bias (cm)", [results[n]["mdt_bias"]*100 for n in names]),
    ]
    for ax, (label, values) in zip(axes, bar_metrics):
        bars = ax.bar(names, values, color=[colors.get(n, "gray") for n in names])
        ax.set_title(label, fontweight='bold')
        ax.tick_params(axis='x', rotation=30)
        ax.grid(axis='y', alpha=0.3)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(values)*0.01,
                    f"{v:.2f}", ha='center', fontsize=7)

    plt.suptitle("Model Comparison Summary", fontweight='bold')
    plt.tight_layout()
    plt.savefig("results_comparison/comparison_bars.png", dpi=300)
    plt.close()
    print("Saved: results_comparison/comparison_bars.png")
    print("\nDone!")


if __name__ == "__main__":
    main()
