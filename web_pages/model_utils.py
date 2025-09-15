import numpy as np
from PIL import Image
import sqlite3
import os
import cv2

DB_PATH = "hip_records.db"
INPUT_SIZE = (224, 224)

# 載入模型
from model_build import build_efficientnetv2s_baseline
model = build_efficientnetv2s_baseline()

# === 圖片前處理 ===
def preprocessed_image(pil_image):
    image_gray = np.array(pil_image.convert("L"))  # 灰階
    image_resized = cv2.resize(image_gray, INPUT_SIZE) / 255.0
    image_rgb = np.stack([image_resized] * 3, axis=-1)
    image_input = np.expand_dims(image_rgb, axis=0).astype(np.float32)
    return image_input
# === 圖片前處理 + 預測 + 還原點位 ===
def predict_landmarks(pil_image):
    """
    接收 PIL 圖片，轉為灰階 → Resize → RGB 三通道 → 輸出 12 個點位
    回傳標註點位的像素座標 (12, 2)
    """
    original_w, original_h = pil_image.size
    image_input = preprocessed_image(pil_image)

    preds = model.predict(image_input)[0]  # 預測 shape: (24,)
    landmarks_224 = preds.reshape(-1, 2)

    # === 還原到原始圖大小 ===
    scale_x = original_w / 224
    scale_y = original_h / 224
    landmarks_scaled = np.array([
        [x * scale_x, y * scale_y] for x, y in landmarks_224
    ]).astype(int)

    return landmarks_scaled


# === 標註在圖片上 ===
def draw_landmarks_and_line_on_image(pil_image, landmarks):
    image_np = np.array(pil_image.convert("RGB"))
    W, H = pil_image.size
    # 標點
    for i, (x, y) in enumerate(landmarks):
        cv2.circle(image_np, (x, y), 6, (0, 0, 255), -1)
        cv2.putText(image_np, str(i + 1), (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    
    #  H 線
    h_pr_s, h_pr_e = extend_line(landmarks[2], landmarks[6], factor=1, at='both')
    cv2.line(image_np, h_pr_s, h_pr_e, (0, 255, 255),2)
    # roof 線
    start_ext_13, end_13 = draw_extended_line(image_np, landmarks[0], landmarks[2], factor=2.0, at='start', color=(255, 0, 255))
    start_79, end_ext_79 = draw_extended_line(image_np, landmarks[6], landmarks[8], factor=2.0, at='end', color=(255, 0, 255))
    # P 線
    pr1_s, pr1_e = get_perpendicular_pts(landmarks[0], landmarks[2], landmarks[6], (W, H))
    pr9_s, pr9_e = get_perpendicular_pts(landmarks[8], landmarks[2], landmarks[6], (W, H))
    cv2.line(image_np, tuple(pr1_s), tuple(pr1_e), (255,255,0), 2, cv2.LINE_AA)
    cv2.line(image_np, tuple(pr9_s), tuple(pr9_e), (255,255,0), 2, cv2.LINE_AA)
    # diagonal line
    draw_angle_bisector_half(image_np, h_pr_s,h_pr_e, pr1_s,pr1_e, side='left')
    draw_angle_bisector_half(image_np, h_pr_s,h_pr_e, pr9_s,pr9_e, side='right')

    # calculate ai angle
    ai_left, ai_right = calculate_ai_angle(start_ext_13, end_13, start_79, end_ext_79, h_pr_s, h_pr_e)

    # 畫上圖例
    legend_x, legend_y = 30, 40
    line_spacing = 50
    font_scale = 1.4
    thickness = 3
    line_length = 20
    # 畫白底背景
    cv2.rectangle(image_np, (legend_x - 15, legend_y - 40),
              (legend_x + 400, legend_y + line_spacing * 5), (255, 255, 255), -1)
        
    # 畫圖例內容
    cv2.circle(image_np, (legend_x, legend_y), 6, (0, 0, 255), -1)
    cv2.putText(image_np, "Predicted Point", (legend_x + 30, legend_y + 8), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness)

    cv2.line(image_np, (legend_x - 5, legend_y + line_spacing), (legend_x + line_length, legend_y + line_spacing), (0, 255, 255), 3)
    cv2.putText(image_np, "H-Line", (legend_x + 30, legend_y + line_spacing + 5), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness)
    
    cv2.line(image_np, (legend_x - 5, legend_y + line_spacing*2), (legend_x + line_length, legend_y + line_spacing*2), (255, 0, 255), 3)
    cv2.putText(image_np, "Roof Line", (legend_x + 30, legend_y + line_spacing*2 + 5), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness)
    
    cv2.line(image_np, (legend_x - 5, legend_y + line_spacing*3), (legend_x + line_length, legend_y + line_spacing*3), (255, 255, 0), 3)
    cv2.putText(image_np, "P-Line", (legend_x + 30, legend_y + line_spacing*3 + 5), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness)
    
    cv2.line(image_np, (legend_x - 5, legend_y + line_spacing*4), (legend_x + line_length, legend_y + line_spacing*4), (255, 165, 0), 3)
    cv2.putText(image_np, "Diagonal Line", (legend_x + 30, legend_y + line_spacing*4 + 5), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness)
        
    return Image.fromarray(image_np), ai_left, ai_right

def calculate_ai_angle(start_ext_13, end_13, start_79, end_ext_79, h_pr_s, h_pr_e):
    ai_left = angle_between_lines(start_ext_13, end_13, h_pr_s, h_pr_e)
    ai_right = angle_between_lines(start_79, end_ext_79, h_pr_s, h_pr_e)
    return ai_left, ai_right

def classify_quadrant_ihdi(points):
    """
    根據 IHDI 分類圖，判斷左右 H-point 各自落在哪個象限。
    
    參數
    -------
    points : array-like, shape=(12, 2)
        依序為 1~12 點的 (x, y) 影像座標（x 向右、y 向下）。
    
    回傳
    -------
    left_q , right_q : str
        左、右股骨頭中心所在象限，字元 'I' ~ 'IV'
        
    實作方式
    -------
    將股骨頭中心點（H-point）投影到以 H-line 為水平、P-line 為垂直的局部座標系中，並依其位置判斷其落在哪個象限（I~IV）。
    
    """
    pts = np.asarray(points, dtype=float)
    if pts.shape != (12, 2):
        raise ValueError("`points` 必須是 (12, 2) 的座標陣列")

    # ---- 取出關鍵點 --------------------------------------------------------
    p1  = pts[0]      # 左 P-line 基準
    p3  = pts[2]      # H-line 起點
    p4  = pts[3]      # 左股骨頭
    p6  = pts[5]
    p7  = pts[6]      # H-line 終點
    p9  = pts[8]      # 右 P-line 基準
    p10 = pts[9]      # 右股骨頭
    p12 = pts[11]

    # ---- 基準座標系：x 軸沿 H-line，y 軸向下 ------------------------------
    v_h = p7 - p3
    u_h = v_h / np.linalg.norm(v_h)                     # 單位 H 向量

    # 兩種垂直方向：順時針 / 逆時針 90°
    v_p1 = np.array([ v_h[1], -v_h[0]])
    v_p2 = np.array([-v_h[1],  v_h[0]])
    v_p  = v_p1 if v_p1[1] > v_p2[1] else v_p2          # y 分量大的朝「下」
    u_p  = v_p / np.linalg.norm(v_p)                    # 單位「下」向量

    # H-line 與 P-line 交點（作為原點）
    def proj_on_h(pt):                                  # 投影到 H-line
        t = np.dot(pt - p3, u_h)
        return p3 + t * u_h

    o_r = proj_on_h(p9)                                 # 右側原點
    o_l = proj_on_h(p1)                                 # 左側原點

    # H-points
    h_r = (p10 + p12) / 2.0
    h_l = (p4  + p6 ) / 2.0

    # 轉成局部 (x, y)
    def to_xy(p, o):
        vec = p - o
        return np.dot(vec, u_h), np.dot(vec, u_p)

    x_r, y_r = to_xy(h_r, o_r)
    x_l, y_l = to_xy(h_l, o_l)
    x_l = -x_l            # 左側鏡射：使遠離脊椎方向為 x 正

    # ---- 象限規則（以右側為基準） -----------------------------------------
    def quad(x, y):
        # IV：在 H-line 上方／接近上方
        if y <= 0 and x >= 0:
            return 'IV'
        # I：H-line 下 + P-line 左
        if y > 0 and x < 0:
            return 'I'
        # II / III：H-line 下 + P-line 右，依對角線分界
        if y > 0 and x >= 0:
            return 'II' if y > x else 'III'
        # 其他極少見邊界情況 → 歸為 none
        return 'none'

    return quad(x_l, y_l), quad(x_r, y_r)

def extend_line(pA, pB, factor=1.0, at='both'):
    """
    返回延伸後的 (start, end) 兩點座標 tuple。
    - factor: 延伸倍數（相對於 A–B 長度）。
    - at: 'start', 'end', or 'both'
    """
    A = np.array(pA, dtype=np.float32)
    B = np.array(pB, dtype=np.float32)
    v = B - A
    L = np.linalg.norm(v)
    u = v/L if L>0 else v
    pts = []
    if at in ('start','both'):
        P0 = A - factor*L*u
        pts.append(tuple(P0.astype(int)))
    else:
        pts.append(tuple(A.astype(int)))
    if at in ('end','both'):
        P1 = B + factor*L*u
        pts.append(tuple(P1.astype(int)))
    else:
        pts.append(tuple(B.astype(int)))
    return tuple(pts)

def draw_extended_line(img, p1, p2, factor=2.0, at='start',
                       color=(64,0,128), thickness=2, line_type=cv2.LINE_AA):
    """
    在 img 上畫一條通過 p1→p2 的線，並在 p1 或 p2 端延伸 factor 倍長度。

    Args:
      img      : 要畫在上面的圖片
      p1, p2   : 兩個端點 (x,y)
      factor   : 延伸長度 = 原長度 * factor
      at       : 'start' 在 p1 端延伸；'end' 在 p2 端延伸
      color    : 線條顏色
      thickness: 線寬
      line_type: cv2.LINE_AA, cv2.LINE_8...
    Returns:
      (ext_start, ext_end): 實際畫出的線段端點 tuple
    """
    p1 = np.array(p1, dtype=np.float32)
    p2 = np.array(p2, dtype=np.float32)
    v  = p2 - p1
    L  = np.linalg.norm(v)
    if L > 0:
        u = v / L
    else:
        u = np.zeros_like(v)
    if at == 'start':
        ext_start = (p1 - factor * L * u).astype(np.int32)
        ext_end   = p2.astype(np.int32)
    else:  # at == 'end'
        ext_start = p1.astype(np.int32)
        ext_end   = (p2 + factor * L * u).astype(np.int32)
    cv2.line(img, tuple(ext_start), tuple(ext_end), color, thickness, line_type)
    return tuple(ext_start), tuple(ext_end)

def get_perpendicular_pts(pt, line_p1, line_p2, length=800):
    """
    回傳一條經過 pt 且垂直於 line_p1–line_p2 的固定長度線段
    """
    dx, dy = line_p2[0] - line_p1[0], line_p2[1] - line_p1[1]
    if dx == dy == 0:
        return pt, pt  # 無方向，回傳原點
    # 原線方向 (dx, dy)，垂直方向是 (-dy, dx)
    perp = np.array([-dy, dx], dtype=np.float32)
    perp = perp / np.linalg.norm(perp)  # 單位向量
    p1 = np.array(pt) + perp * length / 2
    p2 = np.array(pt) - perp * length / 2
    return tuple(p1.astype(int)), tuple(p2.astype(int))


def draw_angle_bisector_half(img, h_p1, h_p2, p_p1, p_p2,
                             length=400, color=(255,165,0), thickness=2,
                             side='right'):
    """
    只畫從 H–P 交點向「下」延伸，且根據 side 選擇左下或右下那一條半平分線。
    side='right'→右下, side='left'→左下。
    """
    I = line_intersection(h_p1, h_p2, p_p1, p_p2)
    if I is None: return

    # 計算兩方向向量並單位化
    vh = (np.array(h_p2)-np.array(h_p1)).astype(np.float32)
    vp = (np.array(p_p2)-np.array(p_p1)).astype(np.float32)
    vh /= np.linalg.norm(vh)
    vp /= np.linalg.norm(vp)
    b1 = vh + vp
    b2 = vh - vp
    b1 /= np.linalg.norm(b1)
    b2 /= np.linalg.norm(b2)

    # --- 方向選擇（更穩定） ---
    candidates = [ b1, b2, -b1, -b2 ]
    candidates = [v / np.linalg.norm(v) for v in candidates if np.linalg.norm(v) != 0]

    chosen = None
    for v in candidates:
        angle = np.degrees(np.arctan2(v[1], v[0]))
        # 根據象限選角度：左下約135度，右下約45度
        if side == 'left' and 100 <= angle <= 170:
            chosen = v; break
        if side == 'right' and 10 <= angle <= 80:
            chosen = v; break

    if chosen is None and candidates:
        chosen = candidates[0]  # fallback

    p_start = tuple(I.astype(int))
    p_end   = tuple((I + chosen*length).astype(int))
    cv2.line(img, p_start, p_end, color, thickness, cv2.LINE_AA)

def line_intersection(p1, p2, q1, q2):
    """
    回傳兩條線延伸的交點（不要求在線段範圍內）
    線段1: p1 → p2，線段2: q1 → q2
    """
    p1, p2, q1, q2 = [np.array(p, dtype=np.float32) for p in (p1, p2, q1, q2)]
    r = p2 - p1
    s = q2 - q1
    r_cross_s = np.cross(r, s)

    if np.isclose(r_cross_s, 0):
        return None  # 平行或重合

    t = np.cross((q1 - p1), s) / r_cross_s
    intersection = p1 + t * r
    return intersection



def angle_between_lines(d1, d2, p1, p2):
    """
    計算通過 d1→d2 的線段和 p1→p2 的線段的夾角（度數）。
    d1, d2, p1, p2 都是 (x, y) 座標 tuple 或 numpy array。
    """
    v = np.array(d2, dtype=np.float32) - np.array(d1, dtype=np.float32)
    w = np.array(p2, dtype=np.float32) - np.array(p1, dtype=np.float32)
    # 內積與長度
    dot = np.dot(v, w)
    norm_v = np.linalg.norm(v)
    norm_w = np.linalg.norm(w)
    # 防止浮點誤差越界
    cos_theta = np.clip(dot / (norm_v * norm_w), -1.0, 1.0)
    theta = np.degrees(np.arccos(cos_theta))
    return min(theta, 180 - theta)