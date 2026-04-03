import tensorflow as tf
import numpy as np
import cv2
from tensorflow.keras.applications.resnet50 import preprocess_input

model = tf.keras.models.load_model("model/resnet_pneumonia.h5")

IMG_SIZE = 224

def predict_image(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = preprocess_input(img)
    img = np.reshape(img, (1, IMG_SIZE, IMG_SIZE, 3))
    pred = model.predict(img)[0][0]
    return "PNEUMONIA" if pred > 0.5 else "NORMAL"

print(predict_image("sample.jpg"))
