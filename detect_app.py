import streamlit as st
import os
import zipfile
import tempfile
import shutil
import csv
import gc
import torch
import pandas as pd
from ultralytics import YOLO

# 页面配置需要放在最前面
st.set_page_config(page_title="数字识别与数据合并", layout="wide")

# ================= 侧边栏设置 =================
st.sidebar.title("⚙️ 设置面板")

# 1. 板块切换
app_mode = st.sidebar.radio("选择功能板块", ["🔍 识别板块", "📊 合并板块"])

st.sidebar.markdown("---")

# 2. 阈值设置
st.sidebar.subheader("识别参数")
# 模型推理阈值：传给 YOLO 模型
infer_conf = st.sidebar.slider(
    "模型推理置信度阈值", 
    min_value=0.0, max_value=1.0, value=0.25, step=0.05,
    help="YOLO 检测框的最小置信度，低于此值的数字框会被直接丢弃。"
)

# 结果筛选阈值：用于过滤整行数据
filter_conf = st.sidebar.slider(
    "结果筛选置信度阈值", 
    min_value=0.0, max_value=1.0, value=0.50, step=0.05,
    help="一张图片中所有数字框的平均置信度若低于此值，该图片的结果将被直接舍弃（CSV中不出现该行）。"
)


@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()

# ================= 板块一：识别板块 =================
if app_mode == "🔍 识别板块":
    st.title("🔍 上传压缩包识别")
    
    uploaded_zip = st.file_uploader("上传一个压缩包（≤200 张图）", type=["zip"], key="zip_upload")

    if uploaded_zip is not None and st.button("开始识别"):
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

                        # 将推理阈值传给模型
                        results = model(img_path, conf=infer_conf)
                        r = results[0]
                        boxes = r.boxes

                        # 处理检测逻辑
                        if len(boxes) == 0:
                            # 没有检测到任何框，直接跳过，不写入CSV
                            pass
                        else:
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

                            # 检查平均置信度是否满足筛选阈值
                            if avg_conf >= filter_conf:
                                writer.writerow([time_str, emf_str, round(avg_conf, 4)])
                            else:
                                # 低于阈值，舍去该行
                                pass

                        progress.progress((i + 1) / len(image_files))
                        status.text(f"已处理 {i + 1}/{len(image_files)}")

                        del results, r
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                status.text("识别完成")
                with open(csv_path, "rb") as f:
                    st.download_button(
                        "⬇️ 下载识别结果 CSV",
                        data=f,
                        file_name="detection_result.csv",
                        mime="text/csv",
                    )
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

# ================= 板块二：合并板块 =================
elif app_mode == "📊 合并板块":
    st.title("📊 合并多个 CSV")
    
    temp_input = st.text_input("输出文件名（温度，纯数字，如 25.00）", value="25.00")
    csv_files = st.file_uploader(
        "上传该视频所有 zip 识别得到的 CSV",
        type=["csv"],
        accept_multiple_files=True,
        key="csv_merge",
    )

    if csv_files and st.button("合并 CSV"):
        frames = []
        for f in csv_files:
            df = pd.read_csv(f)
            df.columns = [c.strip() for c in df.columns]
            frames.append(df)

        merged = pd.concat(frames, ignore_index=True)

        def to_int(x):
            try:
                return int(float(x))
            except Exception:
                return 0

        merged["_sort"] = merged["time"].apply(to_int)
        merged = merged.sort_values("_sort").drop(columns=["_sort"]).reset_index(drop=True)
        merged = merged.drop_duplicates(subset=["time"], keep="first")

        out_name = f"{temp_input.strip()}.csv"
        st.success(f"合并完成：{len(merged)} 行，文件名 {out_name}")
        st.dataframe(merged.head(20))

        csv_bytes = merged.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "⬇️ 下载合并后的 CSV",
            data=csv_bytes,
            file_name=out_name,
            mime="text/csv",
        )
