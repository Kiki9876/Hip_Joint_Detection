import efficientnet.tfkeras as efn
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetV2S
#modify model name
modelb0_path = "efficientnetb0_keypoint.weights.h5" 
modelv2s_path = "efficientnetv2s_keypoint.weights.h5"
resolution = 224
POINTS_COUNT = 12
def build_efficientnetb0_model():
    base_model = efn.EfficientNetB0(input_shape=(resolution, resolution, 3), include_top=False, weights='imagenet')
    base_model.trainable = True
    global_avg_pool = tf.keras.layers.GlobalAveragePooling2D()(base_model.output)
    dense_1 = tf.keras.layers.Dense(2048, activation='relu')(global_avg_pool)
    output_layer = tf.keras.layers.Dense(24, activation='linear')(dense_1)
    model = tf.keras.models.Model(inputs=base_model.input, outputs=output_layer)
    model.load_weights(modelb0_path)
    return model
def build_efficientnetv2s_baseline(input_shape=(resolution, resolution, 1), num_keypoints=POINTS_COUNT):
    inputs = layers.Input(shape=input_shape)
    #x = layers.Concatenate()([inputs, inputs, inputs])
    base_model = EfficientNetV2S(include_top=False, input_shape=(resolution, resolution, 3), weights='imagenet', pooling='avg')
    x = base_model(inputs)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dense(num_keypoints * 2)(x)
    model = models.Model(inputs=inputs, outputs=x)
    model.load_weights(modelv2s_path)
    return model
