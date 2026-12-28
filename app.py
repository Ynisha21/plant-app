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

st.set_page_config(page_title="LeafCheck", page_icon="🌿", layout="wide")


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
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,wght@0,600;1,600&family=DM+Sans:wght@400;500;700&display=swap');
.stApp {background:linear-gradient(160deg,#f6f3e7,#e4f0dc 55%,#cfe5cd);}
.stApp p,.stApp li,.stApp label {font-family:'DM Sans',sans-serif;color:#143524;}
header[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:1150px;padding-top:2.5rem;}
.hero {background:radial-gradient(circle at 85% 20%,#6fa84f,transparent 45%),#123d28;border-radius:28px;padding:56px 44px;
  box-shadow:0 20px 45px rgba(18,61,40,.3);}
.hero h1,.hero p {color:#f6f3e7;}
.hero h1 {font-family:Fraunces,serif;font-size:clamp(2.2rem,5vw,3.8rem);}
.hero h1 em {color:#c5e88a;}
.card {background:#fffef8;border:1px solid #d9e4cf;border-radius:18px;padding:20px;margin:8px 0;
  box-shadow:0 8px 22px rgba(20,53,36,.08);}
.big {font-family:Fraunces,serif;font-size:2rem;color:#1f6b35;}
[data-testid="stFileUploaderDropzone"] {background:#fffef8;border:2px dashed #2e7d32;border-radius:16px;}
img {border-radius:16px;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# Real results from the training notebook (test set of 3,096 images)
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
    st.markdown('<div class="hero"><h1>Know what your leaf<br>is <em>telling you.</em></h1>'
                '<p>Upload a photo. See the disease, how sure the model is, where it looked and what to do.</p></div>',
                unsafe_allow_html=True)
    st.button("🔍 Check a leaf", type="primary", on_click=go, args=("Detect",))
    cards([("92.2%", "Test accuracy"), ("15", "Classes of tomato, potato and pepper"),
           ("0.916", "Macro F1 score")])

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
