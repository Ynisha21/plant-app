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
LOW_CONFIDENCE = 0.70

st.set_page_config(page_title="LeafCheck", page_icon="🌿", layout="wide")

@st.cache_resource
def load_files():
    path = HERE / "efficientnetb0_best.keras"
    if not path.exists():
        part = HERE / "download.part"
        urllib.request.urlretrieve(MODEL_URL, part)
        part.rename(path)
    model = tf.keras.models.load_model(path)
    names = json.loads((HERE / "class_names.json").read_text())
    advice = json.loads((HERE / "advice.json").read_text())
    return model, names, advice

def prepare(photo):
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
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,wght@0,600;1,600&family=DM+Sans:wght@400;500;700&display=swap');
.stApp {background:
  radial-gradient(circle at 10% 0%, rgba(111,168,79,.35), transparent 40%),
  radial-gradient(circle at 95% 90%, rgba(18,61,40,.25), transparent 45%),
  linear-gradient(160deg,#eef3d8,#d7e8c3 55%,#b9d6a8);}
.stApp p,.stApp li,.stApp label {font-family:'DM Sans',sans-serif;color:#143524;}
header[data-testid="stHeader"] {background:transparent;}
[data-testid="stDecoration"] {display:none !important;}
.block-container {max-width:1150px;padding-top:1.2rem;}

div[role="radiogroup"] {gap:8px;flex-wrap:wrap;margin-bottom:18px;}
div[role="radiogroup"] label {background:#fffef8;border:1px solid #a9c795;border-radius:999px;
  padding:8px 18px;cursor:pointer;transition:.2s;}
div[role="radiogroup"] label:hover {transform:translateY(-2px);}
div[role="radiogroup"] label:has(input:checked) {background:#123d28;}
div[role="radiogroup"] label:has(input:checked) p {color:#f6f3e7 !important;}
div[role="radiogroup"] label > div:first-child,
div[role="radiogroup"] label > div:first-of-type {display:none !important;}
div[role="radiogroup"] input {position:absolute;opacity:0;width:0;height:0;}

.hero {background:radial-gradient(circle at 85% 20%,#6fa84f,transparent 45%),#123d28;border-radius:28px;
  padding:42px 44px;box-shadow:0 20px 45px rgba(18,61,40,.3);display:flex;gap:36px;align-items:center;}
.hero-text {flex:1.2;}
.hero h1,.hero p {color:#f6f3e7;}
.hero h1 {font-family:Fraunces,serif;font-size:clamp(2.2rem,5vw,3.8rem);line-height:1.05;margin:0 0 14px;}
.hero h1 em {color:#c5e88a;}
.badge {display:inline-block;background:rgba(197,232,138,.18);color:#c5e88a;border-radius:999px;
  padding:6px 14px;font-size:.85rem;margin-bottom:16px;}
.hero-img {flex:1;position:relative;min-width:260px;}
.hero-img img {width:100%;height:300px;object-fit:cover;border-radius:22px;}
.float {position:absolute;background:#fffef8;border-radius:14px;padding:10px 14px;
  box-shadow:0 12px 28px rgba(0,0,0,.25);font-size:.9rem;color:#143524;}
.float b {color:#1f6b35;}
.float1 {top:18px;left:-18px;}
.float2 {bottom:18px;right:-10px;}
@media (max-width:800px){.hero{flex-direction:column;padding:34px 24px;}.float1{left:8px;}.float2{right:8px;}}

.stButton button {border-radius:999px;padding:12px 28px;font-weight:700;font-size:1rem;}
.stButton button[kind="primary"] {background:#c5e88a;color:#123d28;border:none;}
.stButton button[kind="primary"]:hover {background:#d8f5a5;color:#123d28;}
.stButton button[kind="secondary"] {background:#fffef8;color:#123d28;border:1px solid #8fb573;}

.card {background:#fffef8;border:1px solid #c4d9ae;border-radius:18px;padding:20px;margin:8px 0;
  box-shadow:0 8px 22px rgba(20,53,36,.10);transition:.2s;height:100%;}
.card:hover {transform:translateY(-4px);box-shadow:0 14px 30px rgba(20,53,36,.16);}
.big {font-family:Fraunces,serif;font-size:2rem;color:#1f6b35;}
.step {width:34px;height:34px;border-radius:50%;background:#123d28;color:#c5e88a;
  display:flex;align-items:center;justify-content:center;font-weight:700;margin-bottom:10px;}
[data-testid="stFileUploaderDropzone"] {background:#fffef8;border:2px dashed #2e7d32;border-radius:16px;}
img {border-radius:16px;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

SCORES = """Pepper__bell___Bacterial_spot .974 .987 .980 149
Pepper__bell___healthy .995 .995 .995 221
Potato___Early_blight .974 .993 .983 150
Potato___Late_blight .892 .933 .912 150
Potato___healthy .719 1 .836 23
Tomato_Bacterial_spot .959 .878 .917 319
Tomato_Early_blight .911 .747 .821 150
Tomato_Late_blight .901 .892 .897 287
Tomato_Leaf_Mold .964 .923 .943 143
Tomato_Septoria_leaf_spot .917 .872 .894 266
Tomato_Spider_mites_Two_spotted_spider_mite .931 .861 .895 252
Tomato__Target_Spot .731 .905 .809 210
Tomato__Tomato_YellowLeaf__Curl_Virus .996 .965 .980 482
Tomato__Tomato_mosaic_virus .903 1 .949 56
Tomato_healthy .871 .992 .927 238"""

ADVICE = json.loads((HERE / "advice.json").read_text())
st.session_state.setdefault("history", [])

def card(body):
    st.markdown(f'<div class="card">{body}</div>', unsafe_allow_html=True)

def go(page):
    st.session_state.page = page

def cards(items):
    for col, (title, text) in zip(st.columns(len(items)), items):
        with col:
            card(f'<div class="big">{title}</div><p>{text}</p>')

page = st.radio("Menu", ["Dashboard", "Detect", "History", "Disease guide", "Evaluation", "About"],
                horizontal=True, key="page", label_visibility="collapsed")

if page == "Dashboard":
    st.markdown("""
    <div class="hero">
      <div class="hero-text">
        <span class="badge">🌿 AI leaf diagnosis</span>
        <h1>Know what your leaf<br>is <em>telling you.</em></h1>
        <p>Upload a photo. See the disease, how sure the model is, where it looked and what to do.</p>
        <p>🍅 Tomato &nbsp; 🥔 Potato &nbsp; 🫑 Pepper</p>
      </div>
      <div class="hero-img">
        <img src="https://images.unsplash.com/photo-1466781783364-36c955e42a7f?w=900&q=80">
        <div class="float float1">🍅 Tomato leaf<br><b>Early Blight · 94%</b></div>
        <div class="float float2">🌿 Scan result<br><b>Healthy ✓</b></div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.write("")
    b1, b2, _ = st.columns([1.2, 1.4, 3])
    with b1:
        st.button("🔍 Check a leaf", type="primary", on_click=go, args=("Detect",), use_container_width=True)
    with b2:
        st.button("📖 Browse diseases", on_click=go, args=("Disease guide",), use_container_width=True)

    cards([("🎯 92.2%", "<b>Test accuracy</b><br>on 3,096 unseen leaves"),
           ("🍃 15", "<b>Classes</b><br>tomato, potato and pepper"),
           ("📊 0.916", "<b>Macro F1 score</b><br>balanced across all diseases")])

    st.subheader("How it works")
    for col, (n, title, text) in zip(st.columns(3), [
            ("1", "📸 Upload a leaf", "One leaf, good light, plain background."),
            ("2", "🤖 AI scans it", "EfficientNetB0 checks all 15 classes."),
            ("3", "💊 Get treatment", "Disease, confidence and what to do next.")]):
        with col:
            card(f'<div class="step">{n}</div><b>{title}</b><p>{text}</p>')

elif page == "Detect":
    left, right = st.columns(2, gap="large")
    with left:
        source = st.radio("Photo from", ["Upload", "Camera"], horizontal=True)
        photo = (st.file_uploader("Leaf photo", type=["jpg", "jpeg", "png"]) if source == "Upload"
                 else st.camera_input("Take a photo of one leaf"))
        st.caption("Use one leaf, good light and a plain background.")
    with right:
        if not photo:
            card("<b>Your result will appear here.</b>")
        else:
            model, names, advice = load_files()
            with st.spinner("Checking the leaf"):
                probs, overlay = predict_with_gradcam(model, prepare(photo))
            top = probs.argsort()[::-1][:3]
            info = advice[names[top[0]]]
            conf = float(probs[top[0]])
            card(f'<div class="big">{html.escape(info["display_name"])}</div><p>Confidence <b>{conf:.0%}</b></p>')
            st.progress(conf)
            if conf < LOW_CONFIDENCE:
                st.warning("The model is not sure. Retake the photo or ask an expert.")
            row = {"File": photo.name, "Result": info["display_name"], "Confidence": f"{conf:.0%}"}
            if row not in st.session_state.history:
                st.session_state.history.append(row)
            t1, t2, t3 = st.tabs(["What to do", "Where it looked", "Other possibilities"])
            t1.write(info["advice"])
            t2.image(overlay, caption="Red areas influenced the result most", width="stretch")
            for i in top[1:]:
                t3.progress(float(probs[i]), text=f"{advice[names[i]]['display_name']}: {probs[i]:.1%}")
            st.download_button("Download report", "\n".join(f"{k}: {v}" for k, v in row.items())
                               + f"\nAdvice: {info['advice']}\nNot a confirmed diagnosis.", "leaf_report.txt")

elif page == "History":
    if st.session_state.history:
        st.dataframe(st.session_state.history, width="stretch")
        st.button("Clear history", on_click=st.session_state.history.clear)
    else:
        st.info("No checks yet. History is cleared when you refresh the page.")

elif page == "Disease guide":
    query = st.text_input("Search a crop or disease").lower()
    for item in ADVICE.values():
        if query in item["display_name"].lower():
            with st.expander(item["display_name"]):
                st.write(item["advice"])

elif page == "Evaluation":
    cards([("64.3%", "Baseline CNN accuracy"), ("92.2%", "EfficientNetB0 accuracy"),
           ("91.2–93.2%", "95% confidence interval")])
    rows = []
    for line in SCORES.splitlines():
        key, p, r, f, n = line.split()
        rows.append({"Class": ADVICE[key]["display_name"], "Precision": float(p),
                     "Recall": float(r), "F1": float(f), "Images": int(n)})
    st.subheader("F1 score per class")
    st.bar_chart(rows, x="Class", y="F1", horizontal=True, color="#2e7d32", height=480)
    st.dataframe(rows, width="stretch")

else:
    card("<b>How it works</b><p>EfficientNetB0 with transfer learning, trained on PlantVillage. "
         "Grad-CAM shows which areas influenced the result.</p>")
    card("<b>Limitations</b><p>Trained on clean, single-leaf photos, so field photos may be less accurate. "
         "Only 15 classes, classes are imbalanced, and there is no 'not a leaf' option.</p>")
    card("<b>Next steps</b><p>Collect field photos, add an unknown class, monitor low-confidence "
         "results and retrain each season.</p>")
