"""Metrics, confusion matrix and Grad-CAM on the test set. Run after train.py: python evaluate.py"""
import argparse, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from tensorflow.keras import layers
from preprocess import IMG_SIZE, load_img, make_ds


def gradcam(model, img):
    base = next(l for l in model.layers if isinstance(l, tf.keras.Model))
    gap = next(l for l in model.layers if isinstance(l, layers.GlobalAveragePooling2D))
    with tf.GradientTape() as tape:
        conv = base(img[None], training=False)
        tape.watch(conv)
        preds = model.layers[-1](gap(conv))
        score = tf.reduce_max(preds, axis=1)
    w = tf.reduce_mean(tape.gradient(score, conv), axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv * w[:, None, None, :], axis=-1))[0]
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return tf.image.resize(cam[..., None], IMG_SIZE).numpy()[..., 0]


p = argparse.ArgumentParser()
p.add_argument("--out", default="outputs")
a = p.parse_args()
test = pd.read_csv(f"{a.out}/test.csv")
names = json.load(open(f"{a.out}/class_names.json"))
ids = list(range(len(names)))

for file in ("baseline_cnn", "efficientnetb0_best"):
    model = tf.keras.models.load_model(f"{a.out}/{file}.keras")
    pred = model.predict(make_ds(test), verbose=0).argmax(axis=1)
    report = classification_report(test.label, pred, labels=ids, target_names=names, digits=3, zero_division=0)
    print(file, report, sep="\n")
    open(f"{a.out}/{file}_report.txt", "w").write(report)

# model and pred now belong to EfficientNetB0
fig, ax = plt.subplots(figsize=(14, 14))
ConfusionMatrixDisplay.from_predictions(test.label, pred, labels=ids, display_labels=names,
                                        ax=ax, xticks_rotation=90, colorbar=False)
fig.tight_layout()
fig.savefig(f"{a.out}/confusion_matrix.png", dpi=150)

sample = test.sample(min(6, len(test)), random_state=42)
plt.figure(figsize=(12, 8))
for k, path in enumerate(sample.path):
    img = tf.cast(load_img(path, 0)[0], tf.float32)
    plt.subplot(2, 3, k + 1)
    plt.imshow(img.numpy() / 255)
    plt.imshow(gradcam(model, img), cmap="jet", alpha=0.4)
    plt.axis("off")
plt.tight_layout()
plt.savefig(f"{a.out}/gradcam.png", dpi=150)
