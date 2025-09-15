# =====================================
# 兒童髖關節影像偵測模型訓練
# 使用 EfficientNetB0 進行 12 個關鍵點回歸任務
# =====================================

# ===== [必要環境安裝區段] ==================================
# 安裝必要套件（僅需於 Colab 中執行一次）
!pip install -q tensorflow efficientnet

# ===== [基本套件引入] =====================================
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
import numpy as np
import pandas as pd
import cv2
import os
import matplotlib.pyplot as plt
import random
import math
from sklearn.model_selection import train_test_split

# ===== [路徑設定與參數定義] ==================================
# --- 資料與影像參數 ---
resolution = 224
images_path = "/content/drive/MyDrive/xray_IHDI/images"
labels_folder_path = "/content/drive/MyDrive/xray_IHDI/annotations"

# --- 影像直方圖等化參數 ---

use_hist_eq = False # 是否啟用等化
hist_method = "clahe" # "clahe" 或 "he"
clahe_clip = 2.0 
clahe_tile = (8, 8) 

# --- 資料增強參數 ---
# 給單一變換訓練使用
single_shift_ratio = 0.03
single_rotate_angle = 20

# 給複合變換使用
combine_rotate_range = 10
combine_shift_range = 0.02

# --- 訓練超參數 ---
batch_size = 8
first_lr = 5e-3
fine_tune_lr = 1e-4
epochs_none = 10
epochs_rotate = 10
epochs_shift = 10
epochs_both = 15
epochs_finetune = 15

# ===== [資料切分與資料集準備] ===============================
image_filenames = os.listdir(images_path)
train_val_files, test_files = train_test_split(image_filenames, test_size=0.1, random_state=42)
train_files, val_files = train_test_split(train_val_files, test_size=0.15, random_state=42)

# ===== [模型建立] ===========================================
def build_efficientnet_model():
  base_model = EfficientNetB0(input_shape=(resolution, resolution, 3), include_top=False, weights='imagenet')
  base_model.trainable = True
  x = tf.keras.layers.GlobalAveragePooling2D()(base_model.output)
  x = tf.keras.layers.Dense(2048, activation='relu')(x)
  outputs = tf.keras.layers.Dense(24, activation='linear')(x)
  model = tf.keras.models.Model(inputs=base_model.input, outputs=outputs)
  return model

# ===== [直方圖等化] ========

def apply_hist_eq(img_uint8, method="clahe", clip=2.0, tile=(8,8)):
  if method == "he":
    return cv2.equalizeHist(img_uint8)
  clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=tile)
  return clahe.apply(img_uint8)

# ===== [資料前處理與增強函式] ================================
# 讀入影像並轉成模型需要的格式
def load_image(image_name, target_size=(resolution, resolution)):
  image_path = os.path.join(images_path, image_name)
  # 本資料集中圖片雖為灰階，但實際儲存為RGB（3通道相同），因此可直接用 IMREAD_GRAYSCALE 讀成單通道灰階，減少記憶體與運算成本
  image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
  original_size = (image.shape[1], image.shape[0])
  if use_hist_eq:
    image = apply_hist_eq(image, method=hist_method, clip=clahe_clip, tile=clahe_tile)

  image = cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
  image = image.astype(np.float32) / 255.0
  image = np.stack([image] * 3, axis=-1)
  return image, original_size

  image = cv2.resize(image, target_size) / 255.0
  image = np.stack([image] * 3, axis=-1)
  return image, original_size

# 讀入對應的 CSV 標註點，並轉成一維 float 座標陣列
def load_labels(image_name):
  label_path = os.path.join(labels_folder_path, image_name.replace('.jpg', '.csv'))
  labels_df = pd.read_csv(label_path, header=None)
  labels = []
  for item in labels_df.values.flatten():
      x, y = map(float, item.strip('()').split(','))
      labels.extend([x, y])
  return np.array(labels)

# 將原圖座標等比例縮放至模型輸入尺寸
def preprocess_labels(labels, original_size, target_size=(resolution, resolution)):
  x_ratio = target_size[0] / original_size[0]
  y_ratio = target_size[1] / original_size[1]
  return labels * np.array([x_ratio, y_ratio] * (len(labels) // 2))

# 根據隨機旋轉與平移參數，對座標做變換
def transform_labels(labels, transform_params, target_size):
  labels = labels.reshape(-1, 2).astype(np.float64)
  center_x = target_size[0] / 2
  center_y = target_size[1] / 2

  angle = transform_params.get('theta', 0)
  if angle != 0:
      radians = np.deg2rad(-angle)
      cos_theta, sin_theta = np.cos(radians), np.sin(radians)
      labels[:, 0] -= center_x
      labels[:, 1] -= center_y
      rotated_x = labels[:, 0] * cos_theta - labels[:, 1] * sin_theta
      rotated_y = labels[:, 0] * sin_theta + labels[:, 1] * cos_theta
      labels[:, 0] = rotated_x + center_x
      labels[:, 1] = rotated_y + center_y

  labels[:, 0] -= transform_params.get('tx', 0)
  labels[:, 1] -= transform_params.get('ty', 0)
  labels[:, 0] = np.clip(labels[:, 0], 0, target_size[0] - 1)
  labels[:, 1] = np.clip(labels[:, 1], 0, target_size[1] - 1)

  return labels.flatten()

# 生成訓練用的資料batch，含圖像與標註增強
def data_generator(filenames, batch_size=8, target_size=(resolution,resolution), shuffle=False, mode='rotate'):
  datagen = ImageDataGenerator(
      rotation_range=combine_rotate_range,
      width_shift_range=combine_shift_range,
      height_shift_range=combine_shift_range,
      fill_mode='nearest'
  )
  while True:
      if shuffle:
          random.shuffle(filenames)
      batch_images = []
      batch_labels = []
      for filename in filenames:
          labels = load_labels(filename)
          image, original_size = load_image(filename, target_size)
          transform_params = datagen.get_random_transform(target_size)

          if mode == 'shift':
              transform_params['theta'] = 0
              transform_params['tx'] = np.random.uniform(-single_shift_ratio, single_shift_ratio) * original_size[0]
              transform_params['ty'] = np.random.uniform(-single_shift_ratio, single_shift_ratio) * original_size[1]
          elif mode == 'rotate':
              transform_params['tx'] = 0
              transform_params['ty'] = 0
              transform_params['theta'] = np.random.uniform(-single_rotate_angle, single_rotate_angle)
          elif mode == 'none':
              transform_params['tx'] = 0
              transform_params['ty'] = 0
              transform_params['theta'] = 0

          image = datagen.apply_transform(image, transform_params)
          labels = preprocess_labels(labels, original_size, target_size)
          labels = transform_labels(labels, transform_params, target_size)
          labels = np.array(labels, dtype=np.float32).reshape(1, 24)
          original_size_array = np.array(original_size, dtype=np.float32).reshape(1, 2)
          labels_with_size = np.concatenate([labels, original_size_array], axis=1)
          batch_images.append(image)
          batch_labels.append(labels_with_size)

          if len(batch_images) == batch_size:
              yield np.array(batch_images, dtype=np.float32), np.array(batch_labels, dtype=np.float32).reshape(-1, 26)
              batch_images, batch_labels = [], []

      if len(batch_images) > 0:
          yield np.array(batch_images, dtype=np.float32), np.array(batch_labels, dtype=np.float32).reshape(-1, 26)
          batch_images, batch_labels = [], []

# ===== [自訂loss function] ====================================
def center_alignment_loss(y_true, y_pred, img_sizes):
    """
    計算左右兩側（各6個點）的重心，並比較預測與真實重心的相對誤差
    相對誤差的計算方式為：delta(x)除以圖片寬度、delta(y)除以圖片高度，再使用L2節距計算整體誤差

    輸入:
      y_true: shape = (batch_size, 12, 2)  真實關鍵點座標
      y_pred: shape = (batch_size, 12, 2)  預測關鍵點座標
      img_sizes: shape = (batch_size, 2)  圖片原始尺寸 (width, height)
    """
    true_center_left = tf.reduce_mean(y_true[:, :6, :], axis=1)
    true_center_right = tf.reduce_mean(y_true[:, 6:, :], axis=1)
    pred_center_left = tf.reduce_mean(y_pred[:, :6, :], axis=1)
    pred_center_right = tf.reduce_mean(y_pred[:, 6:, :], axis=1)

    delta_left = true_center_left - pred_center_left
    delta_right = true_center_right - pred_center_right

    norm_left = tf.sqrt(tf.square(delta_left[:, 0] / img_sizes[:, 0]) + tf.square(delta_left[:, 1] / img_sizes[:, 1]))
    norm_right = tf.sqrt(tf.square(delta_right[:, 0] / img_sizes[:, 0]) + tf.square(delta_right[:, 1] / img_sizes[:, 1]))

    return tf.reduce_mean(norm_left) + tf.reduce_mean(norm_right)

@tf.function
def combined_loss(y_true, y_pred, weight_abs=0.5, weight_rel=1.0, weight_center=0.3):
    """
    combined_loss：包含絕對位置誤差（Huber Loss）以及相對位置誤差（相對於圖片原始尺寸）

    輸入:
      y_true: shape = (batch_size, 26) —— 前 24 維為關鍵點座標，後 2 維為圖片寬高
      y_pred: shape = (batch_size, 24) —— 預測 12 個點的 (x, y)
    """
    # 從 y_true 中拆分出關鍵點和圖片寬高
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    img_sizes = y_true[:, -2:]
    y_true_points = y_true[:, :24]
    # 將關鍵點修改為 (batch_size, 12, 2)
    y_true_points = tf.reshape(y_true_points, (-1, 12, 2))
    y_pred_points = tf.reshape(y_pred, (-1, 12, 2))
    # 計算絕對位置誤差
    abs_loss = tf.keras.losses.Huber()(y_true_points, y_pred_points)
    # 計算相對位置誤差
    img_sizes_reshaped = tf.reshape(img_sizes, (-1, 1, 2))
    y_true_norm = y_true_points / img_sizes_reshaped
    y_pred_norm = y_pred_points / img_sizes_reshaped
    rel_loss = tf.reduce_mean(tf.abs(y_true_norm - y_pred_norm))
    # 計算左右重心相對誤差
    center_loss = center_alignment_loss(y_true_points, y_pred_points, img_sizes)

    return weight_abs * abs_loss + weight_rel * rel_loss + weight_center * center_loss

def make_combined_loss(weight_abs=1.0, weight_rel=0.5, weight_center=0.0):
    def loss_fn(y_true, y_pred):
        return combined_loss( y_true, y_pred,
                    weight_abs=weight_abs,
                    weight_rel=weight_rel,
                    weight_center=weight_center)
    return loss_fn

# 自訂MAE, MSE(只計算關鍵點的x,y座標)
def custom_mae(y_true, y_pred):
    y_true_points = y_true[:, :24]
    return tf.keras.losses.MeanAbsoluteError()(y_true_points, y_pred)

def custom_mse(y_true, y_pred):
    y_true_points = y_true[:, :24]
    return tf.keras.losses.MeanSquaredError()(y_true_points, y_pred)

# ===== [建立train_dataset和val_dataset] ===============================
def create_tf_dataset(filenames, batch_size=8, shuffle=False, mode='rotate'):
    """
    參數:
        filenames: 圖像檔名列表
        batch_size: 每個批次大小
        shuffle: 是否打亂資料
        mode: 增強模式（'rotate', 'shift', 'none'）

    回傳:
        tf.data.Dataset 物件，會自動產生 (image_batch, label_batch)
    """
    dataset = tf.data.Dataset.from_generator(
        lambda: data_generator(filenames, batch_size, target_size=(resolution, resolution), shuffle=shuffle, mode=mode),
        output_signature=(
            tf.TensorSpec(shape=(None, resolution, resolution, 3), dtype=tf.float32),
            tf.TensorSpec(shape=(None, 26), dtype=tf.float32)
        )
    )
    return dataset

train_dataset_none = create_tf_dataset(train_files, batch_size=batch_size, shuffle=True, mode='none')
val_dataset_none = create_tf_dataset(val_files, batch_size=batch_size, shuffle=False, mode='none')

train_dataset_shift = create_tf_dataset(train_files, batch_size=batch_size, shuffle=True, mode='shift')
val_dataset_shift = create_tf_dataset(val_files, batch_size=batch_size, shuffle=False, mode='shift')

train_dataset_rotate = create_tf_dataset(train_files, batch_size=batch_size, shuffle=True, mode='rotate')
val_dataset_rotate = create_tf_dataset(val_files, batch_size=batch_size, shuffle=False, mode='rotate')

train_dataset_both = create_tf_dataset(train_files, batch_size=batch_size, shuffle=True, mode='both')
val_dataset_both = create_tf_dataset(val_files, batch_size=batch_size, shuffle=False, mode='both')

# ===== [畫出test_dataset的預測點，以及計算avg_error] ===============================
def evaluate_test(model, test_filenames, display=True):
    """
    評估測試集中的所有圖片，計算預測與真實關鍵點的平均像素誤差，並以表格方式輸出結果並顯示每張圖片並在圖片上標記平均誤差。

    參數:
        model: 已訓練好的模型，輸出 shape 為 (1, 24)（代表 12 個 (x,y) 點）
        test_filenames: 測試集圖片的檔案名稱列表
        display: 如果為True，則顯示每張圖片預測結果與誤差標記

    Returns:
        pandas.DataFrame: 包含每張圖片名稱與平均像素誤差的表格，以及所有圖片的平均誤差資訊
    """
    results = []

    for image_name in test_filenames:
        # 載入圖與標籤
        image, original_size = load_image(image_name)
        true_labels = load_labels(image_name).reshape(-1, 2)  # shape:(12, 2)

        # 模型預測
        input_image = np.expand_dims(image, axis=0)  # shape:(1,resolution,resolution,3)
        predictions = model.predict(input_image)     # 預測輸出 shape: (1,24)
        predicted_points = predictions.reshape(-1, 2)  # 轉為 (12,2)

        # 將預測點從模型尺寸 (resolution,resolution) 還原到原始尺寸
        predicted_points[:, 0] *= original_size[0] / resolution
        predicted_points[:, 1] *= original_size[1] / resolution

        # 計算每個點的歐氏距離誤差，並取平均值
        errors = np.linalg.norm(predicted_points - true_labels, axis=1)
        avg_error = np.mean(errors)

        results.append({
            "Image": image_name,
            "Avg Pixel Error": avg_error
        })

        if display:
            # 讀取原始彩色圖片來顯示（因為 load_image 用的是灰階）
            orig_img_path = os.path.join(images_path, image_name)
            original_image = cv2.imread(orig_img_path)
            original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)

            # 畫出真實標籤（綠色）和預測標籤（紅色）
            for (x, y) in true_labels:
                cv2.circle(original_image, (int(round(x)), int(round(y))), radius=4, color=(0, 255, 0), thickness=-1)
            for (x, y) in predicted_points:
                cv2.circle(original_image, (int(round(x)), int(round(y))), radius=4, color=(255, 0, 0), thickness=-1)

            # 在圖片上標記平均誤差
            cv2.putText(original_image, f"Avg Error: {avg_error:.2f}px",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2, cv2.LINE_AA)
            plt.figure(figsize=(6,6))
            plt.imshow(original_image)
            plt.title(f"{image_name} (Avg Error: {avg_error:.2f}px)")
            plt.axis("off")
            plt.show()

    # 建立表格並計算整個測試集的平均誤差
    df = pd.DataFrame(results)
    overall_avg_error = df["Avg Pixel Error"].mean()
    print("Test Set Performance:")
    print(df)
    print(f"\nOverall Avg Pixel Error: {overall_avg_error:.2f} pixels")

    return df

def plot_average_error_bar(df_results):
    """
    繪製每張測試圖片的平均像素誤差長條圖。

    df_results: DataFrame，必須包含 "Image" 與 "Avg Pixel Error" 兩個欄位
    """
    plt.figure(figsize=(14, 6))
    plt.bar(df_results['Image'], df_results['Avg Pixel Error'], color='skyblue')
    plt.title('Average Pixel Error per Test Image')
    plt.xlabel('Image')
    plt.ylabel('Avg Pixel Error (px)')
    plt.xticks(rotation=60, ha='right')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()

# ===== [建立模型 + 編譯 + 訓練 + Callbacks 設定] ===============================
model = build_efficientnet_model()
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=first_lr),
              loss=make_combined_loss(1.0, 1.0, 0.2),
              metrics=[custom_mae, custom_mse])

callbacks = [
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.7, patience=5, min_lr=1e-6, verbose=1),
    tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=12, restore_best_weights=True)
]

# 訓練模型在不同資料增強下
history_none = model.fit(train_dataset_none,
             epochs=epochs_none,
             steps_per_epoch=math.ceil(len(train_files) / batch_size),
             validation_data=val_dataset_none,
             validation_steps=math.ceil(len(val_files) / batch_size),
             callbacks=callbacks,
             verbose=1)
# [非必要] 計算test)dataset的avg_error
df_results = evaluate_test(model, test_files, display=False)
plot_average_error_bar(df_results)

history_shift = model.fit(train_dataset_shift,
              epochs=epochs_shift,
              steps_per_epoch=math.ceil(len(train_files) / batch_size),
              validation_data=val_dataset_shift,
              validation_steps=math.ceil(len(val_files) / batch_size),
              callbacks=callbacks,
              verbose=1)
# [非必要] 計算test)dataset的avg_error
df_results = evaluate_test(model, test_files, display=False)
plot_average_error_bar(df_results)

history_rotate = model.fit(train_dataset_rotate,
              epochs=epochs_rotate,
              steps_per_epoch=math.ceil(len(train_files) / batch_size),
              validation_data=val_dataset_rotate,
              validation_steps=math.ceil(len(val_files) / batch_size),
              callbacks=callbacks,
              verbose=1)
# [非必要] 計算test)dataset的avg_error
df_results = evaluate_test(model, test_files, display=False)
plot_average_error_bar(df_results)

history_both = model.fit(train_dataset_both,
             epochs=epochs_both,
             steps_per_epoch=math.ceil(len(train_files) / batch_size),
             validation_data=val_dataset_both,
             validation_steps=math.ceil(len(val_files) / batch_size),
             callbacks=callbacks,
             verbose=1)
# [非必要] 計算test)dataset的avg_error
df_results = evaluate_test(model, test_files, display=False)
plot_average_error_bar(df_results)

# 微調模型（在資料增強 both 模式下）
for layer in model.layers[-3:]:
    if not isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = True

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=fine_tune_lr),
              loss=make_combined_loss(0.5, 1.0, 0.3),
              metrics=[custom_mae, custom_mse])


history_fine_tune = model.fit(train_dataset_both,
                epochs=epochs_finetune,
                steps_per_epoch=math.ceil(len(train_files) / batch_size),
                validation_data=val_dataset_both,
                validation_steps=math.ceil(len(val_files) / batch_size),
                callbacks=callbacks,
                verbose=1)

df_results = evaluate_test(model, test_files, display=False)
plot_average_error_bar(df_results)

# ===== [非必要] 畫出train_MAE, val_MAE還有train_MSE, val_MSE圖(數值取log) ===========================
histories = [history_none, history_shift, history_rotate, history_both, history_fine_tune]

# 計算每個階段的 epoch 長度
phase_lengths = [len(h.history['custom_mae']) for h in histories]
epochs_total = np.arange(1, sum(phase_lengths) + 1)
phase_dividers = np.cumsum(phase_lengths)[:-1]  # 不包含最後一段的結束點

# 合併所有 history 的 MAE/MSE 並取 log
log_mae_train = np.log(np.concatenate([h.history['custom_mae'] for h in histories]))
log_mae_val   = np.log(np.concatenate([h.history['val_custom_mae'] for h in histories]))
log_mse_train = np.log(np.concatenate([h.history['custom_mse'] for h in histories]))
log_mse_val   = np.log(np.concatenate([h.history['val_custom_mse'] for h in histories]))

# 繪圖
plt.figure(figsize=(14, 6))

# 左圖：log(MAE)
plt.subplot(1, 2, 1)
plt.plot(epochs_total, log_mae_train, label='Training log(MAE)')
plt.plot(epochs_total, log_mae_val, label='Validation log(MAE)')
for x in phase_dividers:
    plt.axvline(x=x, color='red', linestyle='--', label='Phase Divider' if x == phase_dividers[0] else None)
plt.xlabel('Epochs')
plt.ylabel('log(MAE)')
plt.title('Training vs. Validation log(MAE)')
plt.legend()

# 右圖：log(MSE)
plt.subplot(1, 2, 2)
plt.plot(epochs_total, log_mse_train, label='Training log(MSE)')
plt.plot(epochs_total, log_mse_val, label='Validation log(MSE)')
for x in phase_dividers:
    plt.axvline(x=x, color='red', linestyle='--', label='Phase Divider' if x == phase_dividers[0] else None)
plt.xlabel('Epochs')
plt.ylabel('log(MSE)')
plt.title('Training vs. Validation log(MSE)')
plt.legend()

plt.tight_layout()
plt.show()

# ===== [非必要] 模型儲存 ================================
model.save_weights("/content/drive/MyDrive/model.weights.h5")