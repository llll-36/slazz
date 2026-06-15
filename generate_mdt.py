"""
功能：分别从西太平洋的训练集、验证集、测试集生成各自固定的 MDT 纯数值矩阵 (.npy)
保存路径：/home/lab/zhangxm/tzjzllllll/wtpdmt/
"""
import os
import numpy as np
import xarray as xr
from glob import glob

# ===================== 路径配置 =====================
# 你的西太平洋裁剪数据总根目录
base_cropped_dir = "/home/lab/zhangxm/tzjzllllll/slawtp"

# 统一输出的目录
output_dir = "/home/lab/zhangxm/tzjzllllll/wtpdmt"
os.makedirs(output_dir, exist_ok=True)

# 定义三个数据集对应的子文件夹名称
dataset_tasks = {
    "train": "slatrain",
    "val": "slaval",
    "test": "slatest"
}
# ===================================================

print("=" * 60)
print(f"🚀 开始批量处理 [训练 / 验证 / 测试] 三个数据集的 MDT 提取任务...")
print(f"📂 目标输出总目录: {output_dir}")
print("=" * 60)

# 循环处理每一个数据集
for task_name, sub_folder in dataset_tasks.items():
    target_dir = os.path.join(base_cropped_dir, sub_folder)
    output_npy_path = os.path.join(output_dir, f"{task_name}_mdt.npy")

    print(f"\n🎬 [任务] 开始计算 {task_name.upper()} 集的固定 MDT...")

    # 递归查找该集下的所有 .nc 文件
    nc_files = sorted(glob(os.path.join(target_dir, "**", "*.nc"), recursive=True))

    if len(nc_files) == 0:
        print(f"⚠️  警告: 在路径 {target_dir} 下未找到任何 .nc 文件，跳过此任务。")
        continue

    print(f"📦 扫描到 {len(nc_files)} 个 .nc 文件，开始通过 (ADT - SLA) 流式累加...")

    sum_mdt = None
    count = 0

    # 流式累加计算
    for idx, fp in enumerate(nc_files, 1):
        try:
            with xr.open_dataset(fp, engine="netcdf4") as ds:
                # MDT = ADT - SLA, 消掉时间维 → 2D (lat, lon)
                current = (ds["adt"] - ds["sla"]).mean(dim="time")

                if sum_mdt is None:
                    # 首次初始化，使用 float64 确保大批量累加的数学精度
                    sum_mdt = current.values.astype(np.float64)
                else:
                    # 纯 Numpy 矩阵原位累加，彻底规避 Xarray 内存泄露
                    sum_mdt += current.values.astype(np.float64)

                count += 1

            if idx % 100 == 0 or idx == len(nc_files):
                print(f"  -> [{idx}/{len(nc_files)}] 已成功累加 {count} 个物理场...")

        except Exception as e:
            print(f"  ❌ 文件 {fp} 处理失败已跳过，原因：{e}")

    if count == 0:
        print(f"⚠️  {task_name.upper()} 集未成功处理任何文件。")
        continue

    # 计算均值并转换为 float32 格式，完美契合深度学习框架
    final_mdt_np = (sum_mdt / count).astype(np.float32)

    # 一行代码，安全保存为纯数值 npy 文件
    np.save(output_npy_path, final_mdt_np)

    print(f"💾 纯数值矩阵已安全保存至: {output_npy_path}")
    print(f"📊 矩阵形状 (Shape): {final_mdt_np.shape} | 累计参与平均文件数: {count}")
    print(f"📈 物理值范围: [{final_mdt_np.min():.4f}, {final_mdt_np.max():.4f}] m")

print("\n" + "=" * 60)
print("🎉 所有任务全部圆满完成！你已成功构建了完整的物理约束流水线地基！")
print("=" * 60)