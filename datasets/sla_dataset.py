
import numpy as np
import torch
from torch.utils.data import Dataset
from config import Config

cfg = Config()


class SLADataset(Dataset):
    def __init__(self, npy_path):
        print(f"📦 [I/O 优化] 正在一次性将数据载入物理内存: {npy_path} ...")

        # 1. 一次性读取原始 NumPy
        raw_data = np.load(npy_path)

        # 2. 转换为 Float32 连续张量，并放入共享内存
        # 显式调用 share_memory_() 后，多进程 worker 直接访问同一块物理内存，无需序列化复制
        self.data = torch.from_numpy(raw_data).float().contiguous()
        self.data.share_memory_()

        print(f"✅ 载入完成！数据形状: {self.data.shape}，已成功常驻共享内存。")

    def __len__(self):
        return (
                len(self.data)
                - cfg.input_days
                - cfg.pred_days
        )

    def __getitem__(self, idx):
        # 3. 💥 极其高效的纯内存切片。不创建新张量，也不复制数据，只进行指针偏移
        x = self.data[idx: idx + cfg.input_days]
        y = self.data[idx + cfg.input_days: idx + cfg.input_days + cfg.pred_days]

        # 4. 🚀 直接返回已经连续的内存张量，完美触发 pin_memory=True 的最高车速
        return x, y