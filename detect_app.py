import streamlit as st
import os
import zipfile
import tempfile
import shutil
import csv
import gc
import torch
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from scipy.interpolate import make_interp_spline
from ultralytics import YOLO

# 页面配置
st.set_page_config(page_title="数码管数字批量识别工具", layout="wide")

# ================= 侧边栏设置 =================
st.sidebar.title("⚙️ 设置面板")

# 1. 板块切换
app_mode = st.sidebar.radio("选择功能板块", ["🔍 识别板块", "📊 合并与绘图板块"])

st.sidebar.markdown("---")

# 2. 阈值设置
st.sidebar.subheader("识别参数")
infer_conf = st.sidebar.slider(
    "模型推理置信度阈值", 
    min_value=0.0, max_value=1.0, value=0.25, step=0.05,
    help="YOLO 检测框的最小置信度，低于此值的数字框会被直接丢弃。"
)

# 将 slider 改为 number_input，支持手动输入任意精度（如 0.63）
filter_conf = st.sidebar.number_input(
    "结果筛选置信度阈值",
    min_value=0.0, max_value=1.0, value=0.50, step=0.01, format="%.2f",
    help="一张图片中所有数字框的平均置信度若低于此值，该图片的结果将被直接舍弃（CSV中不出现该行）。"
)

@st.cache_resource
def load_model():
    return YOLO("best.pt")

# ================= 板块一：识别板块 =================
if app_mode == "🔍 识别板块":
    st.title("数码管数字批量识别工具")
    st.markdown("上传包含数码管图片的 ZIP 压缩包 ，系统将自动识别所有图片中的数字组合并生成 CSV 结果。")
    st.markdown("---")
    
    uploaded_zip = st.file_uploader("上传一个压缩包（≤200 张图）", type=["zip"], key="zip_upload")

    if uploaded_zip is not None:
        # 使用 session_state 记录处理状态，防止刷新页面重复推理
        if "current_zip" not in st.session_state or st.session_state.current_zip != uploaded_zip.name:
            st.session_state.current_zip = uploaded_zip.name
            st.session_state.zip_result_df = None
            
            model = load_model()
            work_dir = tempfile.mkdtemp()
            try:
                zip_path = os.path.join(work_dir, uploaded_zip.name)
                with open(zip_path, "wb") as f:
                    f.write(uploaded_zip.getbuffer())

                extract_dir = os.path.join(work_dir, "imgs")
                os.makedirs(extract_dir, exist_ok=True)
                with zipfile.ZipFile(zip_path, "r") as zf:
                    zf.extractall(extract_dir)

                def sort_key(name):
                    stem = os.path.splitext(name)[0]
                    return int(stem) if stem.isdigit() else 0

                image_files = sorted(
                    [f for f in os.listdir(extract_dir)
                     if f.lower().endswith((".jpg", ".jpeg", ".png"))],
                    key=sort_key,
                )

                if not image_files:
                    st.error("压缩包内没有找到图片。")
                else:
                    result_rows = []
                    progress = st.progress(0.0)
                    status = st.empty()

                    for i, img_file in enumerate(image_files):
                        img_path = os.path.join(extract_dir, img_file)
                        time_str = os.path.splitext(img_file)[0]

                        results = model(img_path, conf=infer_conf)
                        r = results[0]
                        boxes = r.boxes

                        if len(boxes) > 0:
                            items = []
                            for box in boxes:
                                cls_id = int(box.cls[0])
                                cls_name = model.names[cls_id]
                                conf = float(box.conf[0])
                                x1 = float(box.xyxy[0][0])
                                items.append((x1, cls_name, conf))

                            items.sort(key=lambda t: t[0])
                            emf_str = "".join(t[1] for t in items)
                            avg_conf = sum(t[2] for t in items) / len(items)

                            if avg_conf >= filter_conf:
                                result_rows.append([time_str, emf_str, round(avg_conf, 4)])

                        progress.progress((i + 1) / len(image_files))
                        status.text(f"正在自动识别：已处理 {i + 1}/{len(image_files)} 张图片")

                        del results, r
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                    # 将结果存入 session_state，这样点击下载后状态不会丢失
                    df = pd.DataFrame(result_rows, columns=["time", "EMF", "Confidence Level"])
                    st.session_state.zip_result_df = df
                    status.text("✅ 识别完成！")
            finally:
                shutil.rmtree(work_dir, ignore_errors=True)

        # 从 session_state 读取数据并提供下载（只要不删除文件，按钮一直在）
        if st.session_state.get("zip_result_df") is not None:
            csv_bytes = st.session_state.zip_result_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "⬇️ 下载识别结果 CSV",
                data=csv_bytes,
                file_name="detection_result.csv",
                mime="text/csv",
            )

# ================= 板块二：合并与绘图板块 =================
elif app_mode == "📊 合并与绘图板块":
    st.title("📊 合并 CSV 与 曲线绘制")
    st.markdown("上传同一个视频切分出的多个 CSV 结果文件，系统将自动按时间顺序合并、去重，并绘制 100-1000 范围内的平滑电势曲线。")
    st.markdown("---")
    
    col1, col2 = st.columns([1, 2])
    with col1:
        temp_input = st.text_input("输出文件名（温度，纯数字，如 25.00）", value="25.00")
    
    csv_files = st.file_uploader(
        "上传该视频所有 zip 识别得到的 CSV",
        type=["csv"],
        accept_multiple_files=True,
        key="csv_merge",
    )

    if csv_files:
        # 用文件名组合作为判断是否是新上传的依据
        file_names = [f.name for f in csv_files]
        file_id = "_".join(sorted(file_names))
        
        if "current_csvs" not in st.session_state or st.session_state.current_csvs != file_id:
            st.session_state.current_csvs = file_id
            
            frames = []
            for f in csv_files:
                try:
                    df = pd.read_csv(f)
                    df.columns = [c.strip() for c in df.columns]
                    if "time" in df.columns and "EMF" in df.columns:
                        frames.append(df)
                except Exception as e:
                    st.warning(f"文件 {f.name} 读取失败: {e}")

            if frames:
                merged = pd.concat(frames, ignore_index=True)
                def to_int(x):
                    try: return int(float(x))
                    except: return 0
                
                merged["_sort"] = merged["time"].apply(to_int)
                merged = merged.sort_values("_sort").drop(columns=["_sort"]).reset_index(drop=True)
                merged = merged.drop_duplicates(subset=["time"], keep="first")
                merged["EMF"] = pd.to_numeric(merged["EMF"], errors='coerce')
                # ================= 新增过滤代码 =================
                # 确保 Confidence Level 也是数字格式
                merged["Confidence Level"] = pd.to_numeric(merged["Confidence Level"], errors='coerce')
                
                # 按照侧边栏设定的 filter_conf 过滤掉低于阈值的行，并防止空值通过
                merged = merged[merged["Confidence Level"] >= filter_conf]
                merged = merged.dropna(subset=["Confidence Level"])
                # ================================================
                
                # 存入 session_state 保持状态
                st.session_state.merged_df = merged

                # 存入 session_state 保持状态
                st.session_state.merged_df = merged
            else:
                st.session_state.merged_df = None

        # 从 session_state 读取并渲染
        if st.session_state.get("merged_df") is not None:
            merged = st.session_state.merged_df
            out_name = f"{temp_input.strip()}.csv"
            csv_bytes = merged.to_csv(index=False).encode("utf-8-sig")
            
            st.success(f"✅ 合并完成：共 {len(merged)} 行数据。")
            
            # 下载按钮（状态会被保留）
            st.download_button(
                "⬇️ 下载合并后的完整 CSV",
                data=csv_bytes,
                file_name=out_name,
                mime="text/csv",
            )
            
            st.markdown("---")
            st.subheader("📈 电势 - 时间 曲线图")
            
            # 1. 过滤异常值（100 - 1000）
            plot_df = merged.dropna(subset=["EMF"]).copy()
            plot_df = plot_df[(plot_df["EMF"] >= 100) & (plot_df["EMF"] <= 1000)]
            
            if len(plot_df) > 0:
                x_data = plot_df["time"].values
                y_data = plot_df["EMF"].values
                
                # 计算真实纵坐标范围（上下各留 5% 的余量，让波动更明显）
                y_min, y_max = y_data.min(), y_data.max()
                margin = (y_max - y_min) * 0.05 if y_max != y_min else 10
                
                fig = go.Figure()

                # 2. 平滑曲线与点（如果数据点大于 3 个，使用样条插值绘制极平滑曲线）
                if len(x_data) > 3:
                    try:
                        # 生成平滑的 x 序列
                        x_smooth = np.linspace(x_data.min(), x_data.max(), len(x_data) * 10)
                        # 三次样条插值
                        spline = make_interp_spline(x_data, y_data, k=3)
                        y_smooth = spline(x_smooth)
                        
                        # 添加平滑线
                        fig.add_trace(go.Scatter(
                            x=x_smooth, y=y_smooth, mode='lines',
                            name='平滑曲线', line=dict(color='#1f77b4', width=2)
                        ))
                        # 添加原始数据点（小圆点）
                        fig.add_trace(go.Scatter(
                            x=x_data, y=y_data, mode='markers',
                            name='实际数据点', marker=dict(color='#1f77b4', size=4)
                        ))
                    except Exception:
                        # 如果插值失败，退回到普通折线
                        fig.add_trace(go.Scatter(x=x_data, y=y_data, mode='lines+markers', marker=dict(size=4)))
                else:
                    fig.add_trace(go.Scatter(x=x_data, y=y_data, mode='lines+markers', marker=dict(size=5)))

                # 3. 锁定纵坐标范围到实际数据的上下限（这会让波动看起来非常明显）
                fig.update_layout(
                    yaxis=dict(
                        range=[y_min - margin, y_max + margin],
                        title="电势 (EMF)"
                    ),
                    xaxis=dict(title="时间 (Time)"),
                    margin=dict(l=40, r=40, t=20, b=40),
                    height=400,
                    hovermode="x unified"
                )
                
                # 渲染 plotly 图表
                st.plotly_chart(fig, use_container_width=True)
                
                with st.expander("查看用于绘图的过滤后数据"):
                    st.dataframe(plot_df[["time", "EMF"]])
            else:
                st.warning("⚠️ 合并后的数据中，没有符合 100 ~ 1000 范围的有效电势值，无法绘图。")
