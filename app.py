import json
import urllib.request
from pathlib import Path

import matplotlib
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow.keras import layers

HERE = Path(__file__).parent
IMG_SIZE = (224, 224)
MODEL_URL = "https://github.com/Ynisha21/plant-app/releases/download/v1/efficientnetb0_best.keras"
LOW_CONFIDENCE = 0.70  # below this the app asks the user to check the result

st.set_page_config(page_title="Leaf disease checker", page_icon="🌿")


@st.cache_resource
def load_files():
    path = HERE / "efficientnetb0_best.keras"
    if not path.exists():  # too big to upload from the browser, so fetch it from the release
        part = HERE / "download.part"
        urllib.request.urlretrieve(MODEL_URL, part)
        part.rename(path)
    model = tf.keras.models.load_model(path)
    names = json.loads((HERE / "class_names.json").read_text())
    advice = json.loads((HERE / "advice.json").read_text())
    return model, names, advice


def prepare(photo):
    """Same resizing as in the training notebook."""
    img = ImageOps.exif_transpose(Image.open(photo)).convert("RGB")
    x = tf.image.resize(np.array(img), IMG_SIZE)
    return tf.cast(tf.cast(tf.clip_by_value(x, 0, 255), tf.uint8), tf.float32)


def predict_with_gradcam(model, img):
    base = next(l for l in model.layers if isinstance(l, tf.keras.Model))
    gap = next(l for l in model.layers if isinstance(l, layers.GlobalAveragePooling2D))
    with tf.GradientTape() as tape:
        conv = base(img[None], training=False)
        tape.watch(conv)
        probs = model.layers[-1](gap(conv))
        idx = int(tf.argmax(probs[0]))
        score = probs[:, idx]
    weights = tf.reduce_mean(tape.gradient(score, conv), axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv * weights[:, None, None, :], axis=-1))[0]
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    cam = tf.image.resize(cam[..., None], IMG_SIZE).numpy()[..., 0]
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    overlay = np.clip(0.6 * img.numpy() / 255 + 0.4 * heat, 0, 1)
    return probs[0].numpy(), overlay


st.title("🌿 Leaf disease checker")
st.write("Upload a clear photo of one tomato, potato or bell pepper leaf on a plain background.")

photo = st.file_uploader("Leaf photo", type=["jpg", "jpeg", "png"])
if photo:
    model, names, advice = load_files()
    img = prepare(photo)
    with st.spinner("Checking the leaf"):
        probs, overlay = predict_with_gradcam(model, img)
    top = probs.argsort()[::-1][:3]
    info = advice[names[top[0]]]

    left, right = st.columns(2)
    left.image(img.numpy().astype("uint8"), caption="Your photo", use_container_width=True)
    right.image(overlay, caption="Red areas influenced the result most", use_container_width=True)

    st.subheader(info["display_name"])
    st.metric("Confidence", f"{probs[top[0]]:.0%}")
    if probs[top[0]] < LOW_CONFIDENCE:
        st.warning("The model is not sure. Retake the photo in good light or ask an expert.")
    st.info(info["advice"])

    st.write("Other possibilities")
    for i in top[1:]:
        st.write(f"- {advice[names[i]]['display_name']}: {probs[i]:.1%}")

st.caption("This is a student project, not a confirmed diagnosis.")
