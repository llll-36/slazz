# MDT 物理约束 — 改动说明

## 改动概览

| 文件 | 改动内容 |
|------|----------|
| `train.py` | 训练/验证中加入 MDT 物理约束 loss |
| `datasets/loss++14.py` | 测试评估中加入 MDT 一致性指标 |
| `generate_mdt.py` | 从裁剪数据生成固定 MDT 空间场 |

## 物理原理

$$
ADT = MDT + SLA \quad\Rightarrow\quad \langle SLA \rangle = 0
$$

MDT（Mean Dynamic Topography）是 ADT 的时间平均。因此 SLA 的时间均值在每一点都应趋近于零。如果模型预测的 SLA 出现系统性偏差，说明模型学偏了。

## 训练改动

**Total Loss**:

```
Loss = MSE + 0.05 × GradientLoss + 0.01 × MDTLoss
```

其中 MDT Loss:

$$
\mathcal{L}_{MDT} = \frac{1}{H \times W} \sum_{i,j} \left( \frac{1}{B \times T} \sum_{b,t} \hat{y}_{b,t,i,j} \right)^2
$$

即惩罚预测 SLA 在 batch+time 维度上的均值偏离零。

**改动点**:
- 第 123 行: 加载 `train_mdt.npy`（虽然当前 loss 未直接用 MDT 值，但预留了 tensor）
- 第 328 行: 计算 MDT physics loss
- 第 332 行: 总 loss 加 `0.01 * mdt_loss`
- 第 380 行: 验证集同样加入 MDT loss
- 日志新增 MDT 列

## 测试改动 (`loss++14.py`)

新增 MDT 物理一致性评估指标:

| 指标 | 含义 | 理想值 |
|------|------|--------|
| `Mean \|<SLA_pred>\|` | 预测 SLA 的逐像素时间均值绝对值 | → 0 |
| `RMSE <SLA_pred>` | 预测 SLA 时间均值的 RMSE | → 0 |
| `Mean \|<SLA_true>\|` | 真实 SLA 时间均值的绝对值（参考） | → 0 |

## MDT 数据生成 (`generate_mdt.py`)

- 输入: `slawtp/slatrain`, `slawtp/slaval`, `slawtp/slatest`
- 公式: $MDT = (ADT - SLA)$ 对时间取平均
- 输出: `wtpdmt/train_mdt.npy`, `val_mdt.npy`, `test_mdt.npy`
- 三个数据集独立计算，互不泄露

## 运行流程

```bash
# 1. 生成 MDT
python generate_mdt.py

# 2. 训练（已包含 MDT 约束）
python train.py

# 3. 测试（含 MDT 一致性评估）
python datasets/loss++14.py
```

## 文件依赖

```
slazz/
├── train.py              → 加载 wtpdmt/train_mdt.npy
├── datasets/loss++14.py  → 加载 wtpdmt/test_mdt.npy
├── generate_mdt.py       → 生成 MDT 到 wtpdmt/
└── config.py             → 全局路径/超参配置
```
