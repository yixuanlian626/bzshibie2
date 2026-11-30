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
from scipy.ndimage import uniform_filter1d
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
        # 避免侧边栏调整参数导致重复识别，使用 session_state 记录当前文件
        if "current_zip" not in st.session_state or st.session_state.current_zip != uploaded_zip.name:
            st.session_state.current_zip = uploaded_zip.name
            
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
                    csv_path = os.path.join(work_dir, "result.csv")
                    progress = st.progress(0.0)
                    status = st.empty()

                    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
                        writer = csv.writer(f)
                        writer.writerow(["time", "EMF", "Confidence Level"])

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
                                    writer.writerow([time_str, emf_str, round(avg_conf, 4)])

                            progress.progress((i + 1) / len(image_files))
                            status.text(f"正在自动识别：已处理 {i + 1}/{len(image_files)} 张图片")

                            del results, r
                            gc.collect()
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()

                    status.text("✅ 识别完成！")
                    with open(csv_path, "rb") as f:
                        st.download_button(
                            "⬇️ 下载识别结果 CSV",
                            data=f,
                            file_name="detection_result.csv",
                            mime="text/csv",
                        )
            finally:
                shutil.rmtree(work_dir, ignore_errors=True)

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

    # 只要上传了文件，直接执行合并和绘图
    if csv_files:
        frames = []
        for f in csv_files:
            try:
                df = pd.read_csv(f)
                df.columns = [c.strip() for c in df.columns]
                # 确保需要的列存在
                if "time" in df.columns and "EMF" in df.columns:
                    frames.append(df)
            except Exception as e:
                st.warning(f"文件 {f.name} 读取失败: {e}")

        if frames:
            merged = pd.concat(frames, ignore_index=True)

            # 转换 time 为数字用于排序
            def to_int(x):
                try:
                    return int(float(x))
                except Exception:
                    return 0

            merged["_sort"] = merged["time"].apply(to_int)
            merged = merged.sort_values("_sort").drop(columns=["_sort"]).reset_index(drop=True)
            merged = merged.drop_duplicates(subset=["time"], keep="first")

            # 转换 EMF 为数字，无效数据变为 NaN
            merged["EMF"] = pd.to_numeric(merged["EMF"], errors='coerce')

            # 生成输出文件供下载
            out_name = f"{temp_input.strip()}.csv"
            csv_bytes = merged.to_csv(index=False).encode("utf-8-sig")
            
            st.success(f"✅ 合并完成：共 {len(merged)} 行数据。")
            st.download_button(
                "⬇️ 下载合并后的完整 CSV",
                data=csv_bytes,
                file_name=out_name,
                mime="text/csv",
            )
            
            st.markdown("---")
            st.subheader("📈 电势 - 时间 曲线图")
            st.markdown("仅展示电势值在 **100 ~ 1000** 之间的正常数据，并已进行平滑处理。")
            
            # 过滤异常值
            plot_df = merged.dropna(subset=["EMF"]).copy()
            plot_df = plot_df[(plot_df["EMF"] >= 100) & (plot_df["EMF"] <= 1000)]
            
            if len(plot_df) > 0:
                # 对数据进行平滑处理（窗口大小可以根据实际数据量调整，这里设窗口为 5）
                # uniform_filter1d 计算滑动平均，适用于时间序列去噪
                plot_df["Smoothed_EMF"] = uniform_filter1d(plot_df["EMF"], size=5)
                
                # 绘图所需的数据格式
                chart_data = plot_df.set_index("time")[["Smoothed_EMF"]]
                chart_data.columns = ["平滑后电势 (EMF)"]
                
                # 使用 Streamlit 原生折线图渲染，流畅且自适应
                st.line_chart(chart_data, height=400, use_container_width=True)
                
                with st.expander("查看用于绘图的过滤和平滑后数据"):
                    st.dataframe(plot_df[["time", "EMF", "Smoothed_EMF"]])
            else:
                st.warning("⚠️ 合并后的数据中，没有符合 100 ~ 1000 范围的有效电势值，无法绘图。")
