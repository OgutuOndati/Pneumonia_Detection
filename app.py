import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
from tensorflow.keras.applications.resnet50 import preprocess_input
from gradcam import get_gradcam_heatmap

model = tf.keras.models.load_model("model/resnet_pneumonia.h5")

IMG_SIZE = 224

st.title("Pneumonia Detection AI + GradCAM")

file = st.file_uploader("Upload X-ray", type=["jpg","png"])

if file:
    image = Image.open(file)
    st.image(image)

    img = np.array(image)
    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_input = preprocess_input(img_resized)
    img_input = np.reshape(img_input, (1, IMG_SIZE, IMG_SIZE, 3))

    pred = model.predict(img_input)[0][0]
    st.write("Prediction:", "PNEUMONIA" if pred > 0.5 else "NORMAL")

    heatmap = get_gradcam_heatmap(model, img_input)
    heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(img_resized, 0.6, heatmap, 0.4, 0)
    st.image(overlay)
