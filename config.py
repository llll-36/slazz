import os

class Config:
    def __init__(self) -> object:
        # ======================
        # 你的项目根目录
        # ======================
        self.root = "/home/lab/zhangxm/tzjzllllll"


        # ======================
        # 最终数据路径
        # ======================
        self.data_dir = os.path.join(self.root, "slawtpdatanpy")

        self.train_path = os.path.join(self.data_dir, "train.npy")
        self.val_path   = os.path.join(self.data_dir, "val.npy")   # 验证集
        self.test_path  = os.path.join(self.data_dir, "test.npy")
        self.norm_path  = os.path.join(self.data_dir, "norm.npy")

        # ======================
        # 模型输出
        # ======================
        self.checkpoint_dir = os.path.join(self.root, "slazz/outputs/checkpoints/")
        self.fig_dir = os.path.join(self.root, "slazz/outputs/figs/")

        # ======================
        # 训练参数
        # ======================
        self.device = "cuda"
        self.lr =  1e-4
        self.batch_size = 8
        self.epochs = 30
        self.base = 8
        # ======================
        # 时序预测参数
        # ======================
        self.input_days = 28
        self.pred_days = 14

        # 自动创建文件夹
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.fig_dir, exist_ok=True)