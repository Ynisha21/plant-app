import html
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

st.set_page_config(page_title="Leaf disease checker", page_icon="🌿", layout="wide")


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


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@400;500;700&display=swap');
.stApp {background: radial-gradient(circle at 10% 10%,#2f6b2a 0,transparent 45%),
  radial-gradient(circle at 90% 25%,#b7d77a 0,transparent 40%),
  radial-gradient(circle at 60% 95%,#1f5130 0,transparent 55%),#6f9e55; background-attachment: fixed;}
.stApp, .stApp p, .stApp li, .stApp label {font-family:'DM Sans',sans-serif; color:#10331f;}
header[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:1180px; padding-top:2.5rem;}
.glass, div[class*="st-key-card"] {background:rgba(244,250,238,.82); border:1px solid rgba(255,255,255,.7);
  border-radius:22px; padding:22px; backdrop-filter:blur(14px); box-shadow:0 18px 40px rgba(10,40,15,.25);}
.nav {display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; margin-bottom:18px;}
.brand {font-size:1.6rem; font-weight:700;}
.pill {display:inline-block; padding:5px 14px; border-radius:99px; background:#dcefd2; font-weight:500;}
.hero {font-family:'DM Serif Display',serif; font-size:clamp(2.3rem,5vw,3.6rem); line-height:1.1; margin:14px 0;}
.hero em {color:#2e7d32;}
.bad {background:#fde3df; color:#b3261e;}
.name {font-family:'DM Serif Display',serif; font-size:2.2rem; margin:10px 0;}
.bar {height:10px; background:#d5dfd0; border-radius:99px; overflow:hidden;}
.bar div {height:100%; background:linear-gradient(90deg,#2e7d32,#7cb342);}
[data-testid="stFileUploaderDropzone"] {background:#fff; border:2px dashed #2e7d32; border-radius:16px;}
.stDownloadButton button {background:#1f6b35; border-radius:99px; width:100%;}
.stDownloadButton button p {color:#fff;}
img {border-radius:16px;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def card(body):
    st.markdown(f'<div class="glass">{body}</div>', unsafe_allow_html=True)


card('<div class="nav"><span class="brand">🌿 LeafCheck</span>'
     '<span class="pill">Tomato · Potato · Bell pepper</span></div>')
st.write("")
left, right = st.columns(2, gap="large")

with left:
    with st.container(key="card_upload"):
        st.markdown('<span class="pill">AI powered leaf check</span>'
                    '<div class="hero">Is your leaf <em>healthy?</em></div>'
                    "<p>Upload one clear leaf on a plain background.</p>", unsafe_allow_html=True)
        photo = st.file_uploader("Leaf photo", type=["jpg", "jpeg", "png"])
        if photo:
            st.image(photo, width="stretch")

with right:
    if not photo:
        card("<h3>Your result will appear here</h3><p>1. Upload a leaf photo<br>"
             "2. See the disease and confidence<br>3. Read the suggested action</p>")
    else:
        model, names, advice = load_files()
        with st.spinner("Checking the leaf"):
            probs, overlay = predict_with_gradcam(model, prepare(photo))
        top = probs.argsort()[::-1][:3]
        info = advice[names[top[0]]]
        conf = float(probs[top[0]])
        crop, _, disease = info["display_name"].partition(" - ")
        healthy = disease.lower() == "healthy"
        badge = ('<span class="pill">✓ Looks healthy</span>' if healthy
                 else '<span class="pill bad">⚠ Disease detected</span>')
        with st.container(key="card_result"):
            st.markdown(f'{badge}<div class="name">{html.escape(disease)}</div>'
                        f'<p>{html.escape(crop)} leaf · Confidence <b>{conf:.0%}</b></p>'
                        f'<div class="bar"><div style="width:{conf:.0%}"></div></div>',
                        unsafe_allow_html=True)
            if conf < LOW_CONFIDENCE:
                st.warning("The model is not sure. Retake the photo in good light or ask an expert.")
            tab1, tab2, tab3 = st.tabs(["What to do", "Heatmap", "Other possibilities"])
            tab1.write(info["advice"])
            tab2.image(overlay, caption="Red areas influenced the result most", width="stretch")
            for i in top[1:]:
                tab3.progress(float(probs[i]), text=f"{advice[names[i]]['display_name']}: {probs[i]:.1%}")
            report = (f"Result: {info['display_name']}\nConfidence: {conf:.0%}\n"
                      f"Advice: {info['advice']}\nThis is not a confirmed diagnosis.\n")
            st.download_button("Download report", report, "leaf_report.txt")

st.write("")
card("<b>Healthy plant tips</b><br>✓ Water at the base, not on the leaves<br>"
     "✓ Leave space between plants for air<br>✓ Check leaves regularly<br><br>"
     "<small>Student project. Not a confirmed diagnosis.</small>")
