# 代码审查记录 — SLA 时序预测

**审查时间**: 2026-06-01  
**审查范围**: train.py / config.py / model/model.py / datasets/sla_dataset.py / datasets/loss++14.py

---

## 1. ✅ 已修复 — 测试阶段 Total Loss 汇报

**位置**: `train.py` 测试循环  
**问题**: `avg_total = (total_mse + 0.05 * total_grad) / test_batches` 混合了两种不同量纲的损失，论文中无意义且可能误用。  
**修复**: 移除 `total_loss` / `avg_total`，测试阶段仅汇报纯 RMSE 和纯 Grad Loss，二者物理含义独立可解释。

---

## 2. ⚠️ 高优先级 — 训练/评估梯度计算不一致

**位置**: `train.py:64-92` vs `loss++14.py:35-76`

| 环节 | 边界填充 | 损失/指标 |
|------|---------|----------|
| 训练 GradientLoss | `F.pad(mode='replicate')` | Charbonnier(Δgx) + Charbonnier(Δgy) |
| 评估 sobel_gradient | `F.conv2d(padding=1)` → 零填充 | abs(√(gx²+gy²) - √(gx'²+gy'²)) |

**影响**: 训练优化的目标和评估的指标数学上不等价，评估梯度误差会被人为放大（零填充引入虚假梯度）。

**建议**: 评估脚本复用 `GradientLoss` 类，或将 `GradientLoss` 抽取为公共模块，保持训练/评估一致。

---

## 3. ⚠️ 高优先级 — `strict=False` 静默跳过权重不匹配

**位置**: `loss++14.py:100`  
**问题**: `model.load_state_dict(..., strict=False)` 如果模型结构与保存的权重不匹配（例如改了架构），会静默跳过，训练白跑。  
**建议**: 改为 `strict=True`，确保权重完全匹配。

---

## 4. ▲ 中优先级 — `__init__` 返回类型错误

**位置**: `config.py:4`  
**问题**: `def __init__(self) -> object:` — `__init__` 应返回 `None`。  
**建议**: 改为 `def __init__(self) -> None:` 或不写返回类型。

---

## 5. ▲ 中优先级 — 评估脚本模型参数依赖默认值

**位置**: `loss++14.py:92`  
**问题**: `TSTA_UNet(base=8)` 未显式传入 `pred_len` / `obs_len`，如果 config 中修改了预测长度，评估结果维度会不匹配且不报错。  
**建议**: 显式传入 `TSTA_UNet(base=cfg.base, obs_len=cfg.input_days, pred_len=cfg.pred_days)`。

---

## 6. ▼ 低优先级 — TTA softmax 后加 epsilon

**位置**: `model/model.py:46-47`  
**问题**: `softmax` 输出已经 ≥0 且和为1，在 softmax 后加 `1e-8` 再除以 sum，逻辑冗余。数值影响极小但不够干净。  
**建议**: 删除 `+ 1e-8`，或改到除法之前加。

---

## 7. ▼ 低优先级 — 变量命名误导

**位置**: `loss++14.py:161-162`  
**问题**: 变量名 `pred_7d` / `true_7d` 实际对应14天预测，不是7天。

---

## 8. ▼ 低优先级 — 评估 DataLoader 配置不一致

**位置**: `loss++14.py:110-114`  
**问题**: 缺少 `num_workers` / `pin_memory` / `persistent_workers`，与训练配置不一致，推理速度偏慢。
