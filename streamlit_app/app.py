import io
from pathlib import Path
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.efficientnet import preprocess_input
import cv2
from ultralytics import YOLO

# ======================================================
# PATH CONFIGURATION
# ======================================================
ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"

CLASSIFIER_PATH = MODELS_DIR / "best_overall.h5"   # EfficientNet classifier
YOLO_PATH = MODELS_DIR / "yolo_best.pt"            # YOLO best model


st.set_page_config(
    page_title="Aerial Object Analysis",
    page_icon="🛩️",
    layout="centered"
)

# ======================================================
# HEADER
# ======================================================
st.markdown("""
<div style="background: linear-gradient(90deg,#0f2027,#203a43,#2c5364);
padding:18px;border-radius:10px;text-align:center;color:white;font-size:27px;font-weight:bold;">
🛩️ Aerial Object Classification + Detection
</div>
""", unsafe_allow_html=True)

st.write("Upload an image once — the app will run **Classification + YOLO Detection together**.")
st.write("")


# ======================================================
# LOAD MODELS (CACHED)
# ======================================================
@st.cache_resource
def load_classifier():
    return tf.keras.models.load_model(CLASSIFIER_PATH, compile=False)

@st.cache_resource
def load_yolo():
    return YOLO(str(YOLO_PATH))

classifier = load_classifier()
yolo_model = load_yolo()


# ======================================================
# PREPROCESSING FOR EfficientNet-B0
# ======================================================
def preprocess_image(image: Image.Image, target_size=(224, 224)):
    image = image.convert("RGB")
    image = image.resize(target_size)
    arr = img_to_array(image)
    arr = preprocess_input(arr)
    return np.expand_dims(arr, axis=0)


# ======================================================
# GRAD-CAM FOR EfficientNetB0
# ======================================================
def generate_gradcam(model, img_array):
    try:
        last_conv_layer = model.get_layer("top_conv")
    except:
        return None

    grad_model = tf.keras.models.Model(
        [model.inputs],
        [last_conv_layer.output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)
    if grads is None:
        return None

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_mean(conv_outputs * pooled_grads, axis=-1)
    heatmap = np.maximum(heatmap, 0)

    if np.max(heatmap) == 0:
        return None

    heatmap /= np.max(heatmap)
    return heatmap


# ======================================================
# STREAMLIT FRONTEND
# ======================================================
uploaded_file = st.file_uploader("Upload aerial image", type=["jpg", "jpeg", "png"])

if uploaded_file:

    pil_image = Image.open(uploaded_file)
    st.image(pil_image, caption="Uploaded Image", use_column_width=True)

    img_array = preprocess_image(pil_image)

    # ======================================================
    # CLASSIFICATION
    # ======================================================
    st.subheader("🔎 Classification (Bird / Drone)")

    prob = classifier.predict(img_array)[0][0]

    label = "Drone" if prob >= 0.5 else "Bird"
    confidence = prob if label == "Drone" else 1 - prob

    st.markdown(f"### 🏷️ Class: **{label}**")
    st.markdown(f"### 📊 Confidence: **{confidence * 100:.2f}%**")

    # ======================================================
    # GRAD-CAM HEATMAP
    # ======================================================
    st.subheader("🔥 Model Attention (Grad-CAM)")

    heatmap = generate_gradcam(classifier, img_array)
    if heatmap is not None:
        heatmap_resized = cv2.resize(heatmap, (pil_image.size[0], pil_image.size[1]))
        heatmap_resized = np.uint8(255 * heatmap_resized)
        heatmap_color = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)

        original_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        overlay = cv2.addWeighted(heatmap_color, 0.45, original_bgr, 0.55, 0)
        overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

        st.image(overlay, caption="Grad-CAM Heatmap", use_column_width=True)
    else:
        st.warning("⚠️ Grad-CAM could not be computed.")

    # ======================================================
    # YOLO OBJECT DETECTION
    # ======================================================
    st.subheader("🟦 Object Detection (YOLOv8)")

    results = yolo_model(pil_image)
    result_img = results[0].plot()  # draw bounding boxes

    st.image(result_img, caption="YOLO Detection Result", use_column_width=True)


# Footer
st.markdown("---")
st.info("""
**Models Used:**  
- EfficientNetB0 (best_overall.h5) — Classification  
- YOLOv8n (yolo_best.pt) — Object Detection  
""")
