import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from io import StringIO

# 设置页面配置
st.set_page_config(page_title="落球法粘滞系数实验平台", layout="wide")
st.title("🟡 模拟落球法测液体粘滞系数实验平台")
st.markdown("本软件模拟小球在粘性液体中下落的过程，通过测量下落时间计算液体粘滞系数，并自动分析实验误差。")

# 初始化会话状态中的随机种子控制，确保每次点击"一键模拟"都生成新的随机数据
if "simulate_clicked" not in st.session_state:
    st.session_state.simulate_clicked = False

# 侧边栏：实验参数设置
with st.sidebar:
    st.header("⚙️ 实验参数设置")
    
    # 液体参数
    st.subheader("液体参数")
    liquid_density = st.number_input("液体密度 ρ_l (kg/m³)", min_value=500.0, max_value=2000.0, value=1260.0, step=10.0,
                                     help="典型值：甘油1260，水1000，机油900")
    # 预设液体快捷选择
    liquid_preset = st.selectbox("快速选择常见液体", ["自定义", "甘油 (20°C)", "水 (20°C)", "机油 (20°C)"])
    if liquid_preset == "甘油 (20°C)":
        liquid_density = 1260.0
        st.session_state['eta_true'] = 1.49
    elif liquid_preset == "水 (20°C)":
        liquid_density = 1000.0
        st.session_state['eta_true'] = 0.001
    elif liquid_preset == "机油 (20°C)":
        liquid_density = 900.0
        st.session_state['eta_true'] = 0.5

    # 小球参数
    st.subheader("小球参数")
    ball_density = st.number_input("小球密度 ρ_s (kg/m³)", min_value=1000.0, max_value=20000.0, value=7800.0, step=100.0,
                                   help="典型值：钢球7800，铝球2700")
    ball_diameter_mm = st.number_input("小球直径 d (mm)", min_value=0.5, max_value=20.0, value=2.0, step=0.5,
                                       help="小球直径，单位毫米")
    ball_diameter = ball_diameter_mm / 1000.0  # 转换为米

    # 实验几何参数
    st.subheader("实验几何参数")
    distance_cm = st.number_input("下落距离 L (cm)", min_value=5.0, max_value=100.0, value=20.0, step=5.0,
                                  help="小球匀速下落的距离，单位厘米")
    distance = distance_cm / 100.0  # 转换为米
    g = st.number_input("重力加速度 g (m/s²)", value=9.8, step=0.1, format="%.2f")

    # 液体粘滞系数真值（理论值或参考值，用于计算误差）
    st.subheader("粘滞系数真值")
    eta_true = st.number_input("液体粘滞系数 η_true (Pa·s)", min_value=0.0001, max_value=10.0, value=1.49, step=0.01,
                               format="%.4f", help="该液体的标准粘滞系数，用于计算测量误差。选择预设液体时会自动更新。")
    
    # 模拟测量参数
    st.subheader("模拟测量设置")
    num_measurements = st.slider("模拟测量次数", min_value=3, max_value=30, value=10, step=1,
                                 help="进行多少次独立的下落时间测量")
    error_percent = st.slider("计时随机误差 (%)", min_value=0.0, max_value=10.0, value=2.0, step=0.5,
                              help="模拟计时器引入的随机误差百分比（正态分布）")
    
    # 高级选项（可选修正）
    with st.expander("高级选项（修正公式）"):
        use_correction = st.checkbox("考虑壁效应修正（简化版）", value=False)
        container_diameter_mm = st.number_input("容器内径 D (mm)", min_value=20.0, max_value=200.0, value=60.0, step=5.0,
                                                disabled=not use_correction, help="如果考虑壁效应，需要输入容器直径")

# 主界面区域
# 显示当前实验参数汇总
col1, col2 = st.columns(2)
with col1:
    st.info(f"**液体密度**: {liquid_density} kg/m³ | **小球密度**: {ball_density} kg/m³\n\n"
            f"**小球直径**: {ball_diameter_mm} mm | **下落距离**: {distance_cm} cm\n\n"
            f"**重力加速度**: {g} m/s² | **粘滞系数真值**: {eta_true} Pa·s")
with col2:
    st.info(f"**模拟测量次数**: {num_measurements} 次 | **计时随机误差**: ±{error_percent}%")

# 核心计算函数：根据真值计算理论下落时间，并生成带误差的模拟测量数据
def simulate_measurements(eta_true, rho_s, rho_l, d, L, g, num, error_pct, use_wall_corr=False, D=None):
    """
    模拟实验测量数据
    返回: 理论时间, 测量时间列表, 计算得到的粘滞系数列表
    """
    # 密度差
    delta_rho = rho_s - rho_l
    if delta_rho <= 0:
        st.error("小球密度必须大于液体密度！请调整参数。")
        return None, None, None
    
    # 理论速度 v = (delta_rho * g * d^2) / (18 * eta_true)   (斯托克斯公式)
    # 理论时间 t_true = L / v
    v_theory = (delta_rho * g * d**2) / (18 * eta_true)
    t_true = L / v_theory
    
    # 如果考虑壁效应，采用修正因子 (1 + 2.4 * d/D) 对速度进行修正，等价于对粘滞系数进行修正
    # 公式 η_corrected = η_true * (1 + 2.4 * d/D) 近似，使得测量时间会相应变化
    # 为了模拟更真实，在理论时间上增加壁效应影响（如果启用）
    if use_wall_corr and D is not None and D > 0:
        wall_factor = 1 + 2.4 * (d / D)   # 壁效应修正因子，实际粘滞系数测量值需要乘以该因子
        # 我们模拟：存在壁效应时，实际测量的有效粘滞系数变高，下落时间变长
        # 为了简单模拟，将理论时间乘以 wall_factor
        t_true = t_true * wall_factor
    
    # 生成带误差的测量时间（正态分布，均值为t_true，标准差为 t_true * error_pct/100）
    sigma = t_true * (error_pct / 100.0)
    times_measured = np.random.normal(loc=t_true, scale=sigma, size=num)
    # 确保所有时间为正数（极小概率负值时取绝对值）
    times_measured = np.abs(times_measured)
    
    # 根据测量时间反推粘滞系数: η_i = (delta_rho * g * d^2 * t_i) / (18 * L)
    eta_measured_list = (delta_rho * g * d**2 * times_measured) / (18 * L)
    
    return t_true, times_measured, eta_measured_list

# 一键模拟实验按钮
if st.button("🚀 一键模拟实验", type="primary", use_container_width=True):
    # 重置随机种子（基于当前时间，但保证每次点击不同）
    np.random.seed()
    st.session_state.simulate_clicked = True
    
    # 获取参数
    rho_l = liquid_density
    rho_s = ball_density
    d = ball_diameter
    L = distance
    eta_true_val = eta_true
    N = num_measurements
    err_pct = error_percent
    use_corr = use_correction
    D_m = container_diameter_mm / 1000.0 if use_corr else None
    
    # 运行模拟
    t_true, times, etas = simulate_measurements(eta_true_val, rho_s, rho_l, d, L, g, N, err_pct, use_corr, D_m)
    
    if t_true is None:
        st.stop()
    
    # 计算统计量
    eta_mean = np.mean(etas)
    eta_std = np.std(etas, ddof=1)   # 样本标准差
    absolute_errors = np.abs(etas - eta_true_val)
    relative_errors = absolute_errors / eta_true_val * 100
    mean_absolute_error = np.mean(absolute_errors)
    mean_relative_error = np.mean(relative_errors)
    
    # 实验平均值的相对误差（相对于真值）
    mean_value_error_percent = abs(eta_mean - eta_true_val) / eta_true_val * 100
    
    # ========== 显示实验结果 ==========
    st.header("📊 模拟实验结果")
    
    # 结果卡片
    col_res1, col_res2, col_res3, col_res4 = st.columns(4)
    with col_res1:
        st.metric("理论粘滞系数 (真值)", f"{eta_true_val:.4f} Pa·s")
    with col_res2:
        st.metric("实验平均粘滞系数", f"{eta_mean:.4f} Pa·s", delta=f"{eta_mean - eta_true_val:+.4f}")
    with col_res3:
        st.metric("平均绝对误差", f"{mean_absolute_error:.4f} Pa·s")
    with col_res4:
        st.metric("平均相对误差", f"{mean_relative_error:.2f}%")
    
    # 补充信息：理论下落时间与实际平均测量时间
    col_info1, col_info2 = st.columns(2)
    with col_info1:
        st.write(f"📏 **理论下落时间**: {t_true:.3f} 秒")
        st.write(f"⏱️ **实际平均测量时间**: {np.mean(times):.3f} ± {np.std(times, ddof=1):.3f} 秒")
    with col_info2:
        st.write(f"🔬 **测量值标准差**: {eta_std:.4f} Pa·s")
        st.write(f"📉 **实验平均值相对真值误差**: {mean_value_error_percent:.2f}%")
    
    # 详细数据表格
    st.subheader("📋 每次测量详细数据")
    df_data = pd.DataFrame({
        "测量序号": np.arange(1, N+1),
        "下落时间 (s)": times,
        "计算粘滞系数 (Pa·s)": etas,
        "绝对误差 (Pa·s)": absolute_errors,
        "相对误差 (%)": relative_errors
    })
    df_data = df_data.round(4)
    st.dataframe(df_data, use_container_width=True, height=400)
    
    # 导出数据按钮
    csv = df_data.to_csv(index=False).encode('utf-8')
    st.download_button("📥 下载实验数据为CSV", csv, "fa
