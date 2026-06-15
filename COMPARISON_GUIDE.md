# 模型对比运行指南

## 前提

确保以下文件已上传到服务器：

```
slazz/
├── models/
│   ├── __init__.py           ← 必须最新版（importlib.util 版本）
│   ├── model_convlstm.py
│   ├── model_predrnn.py
│   ├── model_tctn.py
│   ├── model_swinlstm.py
│   └── model_union_ocean.py
├── train_all.py              ← 必须最新版（含 MDT 约束）
├── compare.py
└── config.py
```

## 一、上传文件到服务器

在 Windows 终端执行（替换 `<IP>` 为目标服务器 IP）：

```bash
scp -r "D:/PycharmProjects/slazz/models/" zhangxm@<IP>:/home/lab/zhangxm/tzjzllllll/slazz/
scp "D:/PycharmProjects/slazz/train_all.py" zhangxm@<IP>:/home/lab/zhangxm/tzjzllllll/slazz/
scp "D:/PycharmProjects/slazz/compare.py" zhangxm@<IP>:/home/lab/zhangxm/tzjzllllll/slazz/
```

## 二、创建各模型的输出目录

```bash
mkdir -p /home/lab/zhangxm/tzjzllllll/slazz/outputs/convlstm
mkdir -p /home/lab/zhangxm/tzjzllllll/slazz/outputs/predrnn
mkdir -p /home/lab/zhangxm/tzjzllllll/slazz/outputs/tctn
mkdir -p /home/lab/zhangxm/tzjzllllll/slazz/outputs/swinlstm
mkdir -p /home/lab/zhangxm/tzjzllllll/slazz/outputs/uniocean
```

## 三、逐个训练对比模型

```bash
# ConvLSTM
/opt/anaconda3/bin/python3 /home/lab/zhangxm/tzjzllllll/slazz/train_all.py \
  --model convlstm \
  --checkpoint_dir /home/lab/zhangxm/tzjzllllll/slazz/outputs/convlstm/

# PredRNN
/opt/anaconda3/bin/python3 /home/lab/zhangxm/tzjzllllll/slazz/train_all.py \
  --model predrnn \
  --checkpoint_dir /home/lab/zhangxm/tzjzllllll/slazz/outputs/predrnn/

# TCTN
/opt/anaconda3/bin/python3 /home/lab/zhangxm/tzjzllllll/slazz/train_all.py \
  --model tctn \
  --checkpoint_dir /home/lab/zhangxm/tzjzllllll/slazz/outputs/tctn/

# SwinLSTM
/opt/anaconda3/bin/python3 /home/lab/zhangxm/tzjzllllll/slazz/train_all.py \
  --model swinlstm \
  --checkpoint_dir /home/lab/zhangxm/tzjzllllll/slazz/outputs/swinlstm/

# UniOcean
/opt/anaconda3/bin/python3 /home/lab/zhangxm/tzjzllllll/slazz/train_all.py \
  --model uniocean \
  --checkpoint_dir /home/lab/zhangxm/tzjzllllll/slazz/outputs/uniocean/
```

完成后检查每个目录下都有 `best_model.pth`：

```bash
ls /home/lab/zhangxm/tzjzllllll/slazz/outputs/*/best_model.pth
```

## 四、跑统一评测

评测前需要确认 `compare.py` 里的 `CHECKPOINT_DIRS` 与上面的 `--checkpoint_dir` 一致：

```python
CHECKPOINT_DIRS = {
    "tsta_unet": "/home/lab/zhangxm/tzjzllllll/slazz/outputs/checkpoints/",
    "convlstm":  "/home/lab/zhangxm/tzjzllllll/slazz/outputs/convlstm/",
    "predrnn":   "/home/lab/zhangxm/tzjzllllll/slazz/outputs/predrnn/",
    "tctn":      "/home/lab/zhangxm/tzjzllllll/slazz/outputs/tctn/",
    "swinlstm":  "/home/lab/zhangxm/tzjzllllll/slazz/outputs/swinlstm/",
    "uniocean":  "/home/lab/zhangxm/tzjzllllll/slazz/outputs/uniocean/",
}
```

```bash
/opt/anaconda3/bin/python3 /home/lab/zhangxm/tzjzllllll/slazz/compare.py
```

输出：
- 终端打印对比表格（RMSE / MAE / PCC / Grad / MDT Bias / 参数量）
- `results_comparison/comparison_curves.png` — 逐日指标曲线

## 五、超参统一保证（在 config.py 中）

| 参数 | 值 |
|------|-----|
| input_days | 28 |
| pred_days | 14 |
| batch_size | 8 |
| base | 8 |
| lr | 1e-4 |
| optimizer | Adam + ReduceLROnPlateau |
| loss | MSE + 0.05×Grad + 0.1×MDT |
| 早停 | 5轮不降 |

## 六、对比指标说明

| 指标 | 含义 | 越小越好? |
|------|------|-----------|
| RMSE | 均方根误差 (cm) | ↓ |
| MAE | 平均绝对误差 (cm) | ↓ |
| PCC | Pearson 相关系数 | ↑ |
| Grad Loss | 梯度结构误差 | ↓ |
| MDT Bias | SLA 逐像素时间均值偏差 (cm) | ↓ |
| Params | 参数量 | — |
