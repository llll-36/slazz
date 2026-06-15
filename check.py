import os
import numpy as np
from netCDF4 import Dataset


def check_eddy_input_nc(file_path, lon_name='lon', lat_name='lat', sla_name='sla', u_name='u', v_name='v'):
    """
    检查输入的 NC 文件是否符合 py-eddy-tracker 的输入硬性标准
    """
    print("=" * 70)
    print(f" 开始检查文件: {os.path.basename(file_path)}")
    print("=" * 70)

    if not os.path.exists(file_path):
        print(f"❌ 错误: 文件不存在 -> {file_path}")
        return

    with Dataset(file_path, 'r') as nc:
        # 1. 检查必备变量是否存在
        required_vars = [lon_name, lat_name, sla_name, u_name, v_name]
        missing_vars = [v for v in required_vars if v not in nc.variables]

        if missing_vars:
            print(f"❌ 错误: 文件中缺少 py-eddy-tracker 识别所需的关键变量: {missing_vars}")
            print("💡 提示: 如果只有 sla，请先通过地转流公式计算出 u 和 v 并写入该 NC 文件中。")
            return
        else:
            print("✅ 变量完整性检查通过！(包含 lon, lat, sla, u, v)")

        print("-" * 50)

        # 2. 读取变量并检查形状
        lon = nc.variables[lon_name][:]
        lat = nc.variables[lat_name][:]
        sla = nc.variables[sla_name][:]
        u = nc.variables[u_name][:]
        v = nc.variables[v_name][:]

        print(f" 维度信息:")
        print(f"   -> {lon_name} 形状: {lon.shape}")
        print(f"   -> {lat_name} 形状: {lat.shape}")
        print(f"   -> {sla_name} 形状: {sla.shape}")
        print(f"   -> {u_name} 形状: {u.shape}")
        print(f"   -> {v_name} 形状: {v.shape}")

        # 验证二维形状匹配
        # py-eddy-tracker 期望 sla/u/v 的二维形状必须与 (lon, lat) 或 (lat, lon) 完美对应
        expected_shapes = {(lon.shape[0], lat.shape[0]), (lat.shape[0], lon.shape[0])}

        # 如果带有时间维，取最后一层二维数据
        if len(sla.shape) == 3:
            print("ℹ️ 提示: 检测到数据包含时间维，检查将针对第一帧进行。")
            sla_2d = sla[0, :, :]
            u_2d = u[0, :, :]
            v_2d = v[0, :, :]
        else:
            sla_2d = sla
            u_2d = u
            v_2d = v

        if sla_2d.shape not in expected_shapes:
            print(f"❌ 错误: 物理场形状 {sla_2d.shape} 与经纬度构成的网格形状不匹配！")
            return
        else:
            print("✅ 空间网格形状匹配检查通过！")

        print("-" * 50)

        # 3. 核心物理量范围与单位常识检查（防止量纲错误）
        print(" 物理量数值范围与单位预估:")

        # 检查 SLA
        sla_min, sla_max = np.nanmin(sla_2d), np.nanmax(sla_2d)
        print(f"   -> {sla_name} 范围: [{sla_min:.4f}, {sla_max:.4f}]")
        if np.abs(sla_max) > 10.0:
            print(f"   ⚠️ 警告: {sla_name} 的绝对值超过了 10。你的单位是不是【厘米】？")
            print("         py-eddy-tracker 要求高度单位必须是【米(m)】，请检查是否需要除以 100。")
        else:
            print(f"   ──> {sla_name} 单位基本符合【米(m)】标准。")

        # 检查 U 和 V
        u_min, u_max = np.nanmin(u_2d), np.nanmax(u_2d)
        v_min, v_max = np.nanmin(v_2d), np.nanmax(v_2d)
        print(f"   -> {u_name} 范围: [{u_min:.4f}, {u_max:.4f}]")
        print(f"   -> {v_name} 范围: [{v_min:.4f}, {v_max:.4f}]")

        if np.max([np.abs(u_max), np.abs(v_max)]) > 5.0:
            print(
                f"   ⚠️ 警告: 流速极大值超过了 5 m/s，请核对地转流计算公式中的系数（如地球半径、重力加速度或科氏参数 f）是否计算错误。")
        else:
            print("   ──> 流速单位基本符合【米每秒(m/s)】标准。")

        print("-" * 50)

        # 4. 掩膜(Mask)与无效值检查
        # 物理海洋数据通常用 Masked Array 表达陆地
        if isinstance(sla_2d, np.ma.MaskedArray):
            mask_count = np.sum(sla_2d.mask)
            print(f"✅ 检测到标准的 Masked Array 陆地掩膜。")
            print(f"   -> 陆地/无效格点数: {mask_count} 个")
        else:
            nan_count = np.isnan(sla_2d).sum()
            print(f"⚠️ 警告: 数据不是标准的 Masked Array 格式。")
            print(f"   -> 包含真正的 NaN 数量: {nan_count} 个")
            print("   💡 提示: 如果有陆地，建议在后处理时使用 np.ma.masked_invalid() 将其转换为掩膜矩阵，")
            print("         或者在实例化 GridDataset 时设置 nan_masking=True。")

    print("=" * 70)
    print("🎉 检查结束！如果上面没有出现 [❌ 错误]，说明你的 NC 文件可以直接喂给程序。")
    print("=" * 70)


# ==================== 使用示例 ====================
if __name__ == "__main__":
    # 替换成你真实的深度学习预测出来的或者后处理完的 nc 文件路径
    your_nc_file = "/home/lab/zhangxm/tzjzllllll/slazz/outputs/predicted_daily_nc/wtp_pred_20220129.nc"

    # 如果你的变量名叫 LON, LAT, SSH, U_geo, V_geo，可以在这里修改映射
    check_eddy_input_nc(
        file_path=your_nc_file,
        lon_name='longitude',  # 根据你实际的 nc 变量名改写
        lat_name='latitude',
        sla_name='sla',
        u_name='u',
        v_name='v'
    )