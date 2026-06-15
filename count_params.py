"""统计所有模型参数量"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import MODELS, get_model

print(f"{'Model':<14} {'Params':>12} {'Trainable':>12} {'Size(MB)':>10}")
print("-" * 52)

for name in MODELS:
    model = get_model(name, obs_len=28, pred_len=14, base=8)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    size_mb = total * 4 / 1024 / 1024  # float32 = 4 bytes
    print(f"{name:<14} {total:>12,} {trainable:>12,} {size_mb:>8.2f} MB")

print("-" * 52)
