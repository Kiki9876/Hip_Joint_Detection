import streamlit as st
from PIL import Image
import numpy as np
from streamlit_drawable_canvas import st_canvas
from model_utils import predict_landmarks, draw_landmarks_and_line_on_image, classify_quadrant_ihdi
import base64
import io
import json
import os
import sqlite3
from datetime import datetime

# 網頁標題以及簡介
st.set_page_config(page_title="小兒髖關節影像診斷系統", layout="centered")
st.title("小兒髖關節影像診斷系統")
st.caption("本系統可分析髖關節影像並判斷是否為發育不良")

# 初始化狀態（使用 session_state 避免重設） 
default_keys = ["image", "landmarks", "image_marked", "ai_left", "ai_right",
                "analysis_done", "selected_index", "canvas_edit_key", "filename",
                "image_bytes", "age_months", "prev_age", "edit_mode"]
for key in default_keys:
    if key not in st.session_state:
        if key in ["analysis_done", "edit_mode"]:
            st.session_state[key] = False
        elif key == "canvas_edit_key":
            st.session_state[key] = 0
        elif key in ["age_months", "prev_age"]:
            st.session_state[key] = 12
        else:
            st.session_state[key] = None

# 初始化 SQLite 資料庫
DB_PATH = "hip_analysis.db"
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT,
            timestamp TEXT,
            age_months INTEGER,
            ai_left REAL,
            ai_right REAL,
            quadrant_left TEXT,
            quadrant_right TEXT,
            landmarks TEXT
        )
    """)
    conn.commit()
    conn.close()
init_db()

# 儲存分析結果進 DB
def save_to_db(filename, age_months, ai_left, ai_right, q_left, q_right, landmarks):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        INSERT INTO results 
        (filename, timestamp, age_months, ai_left, ai_right, quadrant_left, quadrant_right, landmarks)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        filename,
        datetime.now().isoformat(),
        age_months,
        ai_left,
        ai_right,
        q_left,
        q_right,
        json.dumps([list(map(float, p)) for p in landmarks])

    ))
    conn.commit()
    conn.close()

# 還原圖片(切頁後回來)
if "image" not in st.session_state and "image_bytes" in st.session_state:
    st.session_state.image = Image.open(io.BytesIO(st.session_state.image_bytes)).convert("RGB")

# 上傳圖片
st.header("1. 上傳 X 光影像")
uploaded_file = st.file_uploader("請上傳 X 光圖片（支援 JPG、PNG）", type=["jpg", "jpeg", "png"])
if uploaded_file:
    st.session_state.filename = uploaded_file.name
    st.session_state.image_bytes = uploaded_file.getvalue()
    st.session_state.image = Image.open(uploaded_file).convert("RGB")

# 顯示圖片
if st.session_state.image is not None:
    st.image(st.session_state.image, caption="原始圖片預覽", use_column_width=True)

# 年齡輸入
st.number_input("請輸入病患年齡（月）", min_value=0, max_value=240, key="age_months")

# 如果分析過且年齡有變化 → 自動儲存
if st.session_state.analysis_done:
   if st.session_state.age_months != st.session_state.prev_age:
        left_q, right_q = classify_quadrant_ihdi(st.session_state.landmarks)
        filename = st.session_state.get("filename", "unknown.jpg")
        save_to_db(
            filename=filename,
            age_months=st.session_state.age_months,
            ai_left=st.session_state.ai_left,
            ai_right=st.session_state.ai_right,
            q_left=left_q,
            q_right=right_q,
            landmarks=st.session_state.landmarks
        )
        st.success("年齡修改後已自動儲存分析結果")
        st.session_state.prev_age = st.session_state.age_months

# 分析按鈕
if st.session_state.image and st.button("開始分析"):
    with st.spinner("模型預測中，請稍候..."):
        landmarks = predict_landmarks(st.session_state.image)
        image_marked, ai_left, ai_right = draw_landmarks_and_line_on_image(st.session_state.image, landmarks)
        st.session_state.landmarks = landmarks
        st.session_state.image_marked = image_marked
        st.session_state.ai_left = ai_left
        st.session_state.ai_right = ai_right
        st.session_state.analysis_done = True
        st.session_state.selected_index = None
        st.session_state.edit_mode = False
        left_q, right_q = classify_quadrant_ihdi(st.session_state.landmarks)
        filename = st.session_state.get("filename", "unknown.jpg")
        save_to_db(
                    filename=filename,
                    age_months=st.session_state.age_months,
                    ai_left=st.session_state.ai_left,
                    ai_right=st.session_state.ai_right,
                    q_left=left_q,
                    q_right=right_q,
                    landmarks=st.session_state.landmarks
                )
        st.success("分析結果已儲存至資料庫 hip_analysis.db")

# 分析與顯示結果
if st.session_state.analysis_done:
    st.header("2. 模型預測與分析結果")
    image_slot = st.empty()
    image_slot.image(st.session_state.image_marked, caption="預測點與線", use_column_width=True)

    st.metric("Acetabular Index (left)", f"{st.session_state.ai_left:.2f}°")
    st.metric("Acetabular Index (right)", f"{st.session_state.ai_right:.2f}°")

    def get_ai_threshold(age_months):
        if age_months < 6:
            return 30
        elif age_months < 24:
            return 25
        else:
            return 20

    threshold = get_ai_threshold(st.session_state.age_months)

    st.markdown(f"**AI 左側角度：** {st.session_state.ai_left:.1f}°")
    st.markdown(f"**AI 右側角度：** {st.session_state.ai_right:.1f}°")

    if st.session_state.ai_left < threshold and st.session_state.ai_right < threshold:
        st.success("✅ AI 左右角度皆正常")
    elif st.session_state.ai_left >= threshold and st.session_state.ai_right >= threshold:
        st.error("❌ 雙側 AI 異常，疑似發育不良")
    elif st.session_state.ai_left >= threshold:
        st.warning("⚠️ 左側發育不良，建議追蹤")
    else:
        st.warning("⚠️ 右側發育不良，建議追蹤")

    left_q, right_q = classify_quadrant_ihdi(st.session_state.landmarks)
    st.markdown(f"**左側象限：** {left_q}")
    st.markdown(f"**右側象限：** {right_q}")

    # 風險說明
    st.markdown("""
    ### 關於四象限與長期風險：

    根據 [International Hip Dysplasia Institute](https://hipdysplasia.org/) 所述：

    > **THA incidence on 50 y/o:**  
    > II: 23%  
    > III: 39%  
    > IV: nil  

    此為股骨頭落於不同象限時，追蹤至 50 歲後接受人工髖關節手術（THA）的發生機率。
    資料來源：<https://www.pedibone.com/score>
    """)

    # 點位修改模式
    if st.button("啟用點位修改模式"):
        st.session_state.edit_mode = True
    
    # 點位修改功能 
    if st.session_state.edit_mode:
        st.subheader("🖊 點一下要改的點 → 點新位置")

        img_obj = st.session_state.image_marked
        if isinstance(img_obj, np.ndarray):
            if img_obj.dtype != np.uint8:
                img_obj = (img_obj * 255).astype(np.uint8)
            img_obj = Image.fromarray(img_obj)

        orig_w, orig_h = img_obj.size
        max_w = 800
        scale = max_w / orig_w if orig_w > max_w else 1.0
        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)

        resized_img = img_obj.resize((new_w, new_h), resample=Image.LANCZOS)

        canvas_result = st_canvas(
            fill_color="rgba(255, 0, 0, 1)",
            stroke_width=6,
            stroke_color="#ff0000",
            background_image=resized_img,
            update_streamlit=True,
            height=new_h,
            width=new_w,
            drawing_mode="point",
            key=f"canvas_edit_{st.session_state.canvas_edit_key}" 
        )

        # 點擊判定邏輯
        clicked_points = []
        if canvas_result.json_data and "objects" in canvas_result.json_data:
            for obj in canvas_result.json_data["objects"]:
                if obj["type"] == "circle":
                    x = obj["left"] + obj["radius"]
                    y = obj["top"] + obj["radius"]
                    clicked_points.append((x, y))

        if len(clicked_points) >= 1:
            if st.session_state.selected_index is None:
                clicked_scaled = np.array(clicked_points[0]) / scale
                distances = [np.linalg.norm(clicked_scaled - pt) for pt in st.session_state.landmarks]
                min_distance = min(distances)
                min_idx = int(np.argmin(distances))

                if min_distance < 25:  # 單位為像素，依圖片解析度可調大或小
                    st.session_state.selected_index = min_idx
                    st.info(f"請點選新的位置替換第 {min_idx + 1} 點")
                else:
                    st.warning("⚠️ 沒有點中任何預測點，請再點一次更接近的地方")


            elif len(clicked_points) >= 2:
                # 執行替換
                new_pos = clicked_points[1]
                restored_pos = np.array(new_pos) / scale  # 還原為原圖座標
                st.session_state.landmarks[st.session_state.selected_index] = restored_pos
                st.success(f"已更新第 {st.session_state.selected_index + 1} 點的位置")
                st.session_state.selected_index = None
                st.session_state.canvas_edit_key += 1
                # 重新產生新圖與角度
                new_img, new_ai_left, new_ai_right = draw_landmarks_and_line_on_image(
                    st.session_state.image, st.session_state.landmarks
                )

                # 更新 session_state 內容
                st.session_state.image_marked = new_img
                st.session_state.ai_left = new_ai_left
                st.session_state.ai_right = new_ai_right

                # 更新圖（覆蓋 placeholder）
                image_slot.image(new_img, caption="已更新點位與線段", use_column_width=True)
                filename = st.session_state.get("filename", "unknown.jpg")
                # 寫入 SQLite 資料庫
                save_to_db(
                    filename=filename,
                    age_months=st.session_state.age_months,
                    ai_left=st.session_state.ai_left,
                    ai_right=st.session_state.ai_right,
                    q_left=left_q,
                    q_right=right_q,
                    landmarks=st.session_state.landmarks
                )
                st.success("分析結果已儲存至資料庫 hip_analysis.db")

    # 匯出分析結果為 JSON
    if st.session_state.filename and st.session_state.image_marked is not None:
        export_data = {
            "filename": st.session_state.filename,
            "age_months": st.session_state.age_months,
            "ai_left": st.session_state.ai_left,
            "ai_right": st.session_state.ai_right,
            "quadrant_left": left_q,
            "quadrant_right": right_q,
            "landmarks": [list(map(float, p)) for p in st.session_state.landmarks]
        }
        json_str = json.dumps(export_data, indent=2)
        json_bytes = io.BytesIO(json_str.encode("utf-8"))

        base_filename = os.path.splitext(st.session_state.filename)[0]  # 去掉 .jpg / .png 副檔名
        st.download_button(
            label="匯出分析結果（JSON）",
            data=json_bytes,
            file_name=f"{base_filename}_result.json",
            mime="application/json"
        )
        

st.markdown("---")
st.caption("🔒 本系統僅供學術與展示用途，請勿作為實際診斷依據。")
