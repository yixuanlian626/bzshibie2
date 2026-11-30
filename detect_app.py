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

filter_conf = st.sidebar.slider(
    "结果筛选置信度阈值", 
    min_value=0.0, max_value=1.0, value=0.50, step=0.05,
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
            
            # 增加状态提示，告诉用户现在在干嘛
            status = st.empty()
            status.info("📦 正在读取压缩包并分配内存...")
            progress = st.progress(0.0)
            
            result_rows = []
            
            try:
                # 直接用内存加载 ZIP，不再写入磁盘，省去解压和删文件的 IO 时间
                with zipfile.ZipFile(uploaded_zip, 'r') as zf:
                    # 过滤出图片文件
                    image_files = [name for name in zf.namelist() if name.lower().endswith(('.jpg', '.jpeg', '.png'))]
                    
                    def sort_key(name):
                        stem = os.path.splitext(os.path.basename(name))[0]
                        return int(stem) if stem.isdigit() else 0
                    
                    image_files.sort(key=sort_key)
                    
                    if not image_files:
                        st.error("压缩包内没有找到图片。")
                    else:
                        status.info(f"🚀 准备就绪，共 {len(image_files)} 张图片。开始识别...")
                        
                        for i, img_name in enumerate(image_files):
                            time_str = os.path.splitext(os.path.basename(img_name))[0]
                            
                            # 从内存中读取单张图片的字节流
                            img_bytes = zf.read(img_name)
                            
                            # 直接传入字节流进行推理（极速，免去了保存到本地再读取的步骤）
                            results = model(img_bytes, conf=infer_conf, imgsz=640, verbose=False)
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
                            status.info(f"正在自动识别：已处理 {i + 1}/{len(image_files)} 张图片")

                            del results, r, img_bytes
                            gc.collect()
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()

                        # 将结果存入 session_state，这样点击下载后状态不会丢失
                        df = pd.DataFrame(result_rows, columns=["time", "EMF", "Confidence Level"])
                        st.session_state.zip_result_df = df
                        status.success("✅ 识别完成！")
            except Exception as e:
                st.error(f"处理过程中出现错误: {e}")

        # 从 session_state 读取数据并提供下载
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
