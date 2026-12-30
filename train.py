"""Train the baseline CNN and EfficientNetB0. Run after preprocess.py: python train.py"""
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models
from preprocess import SEED, make_ds


def fit(model, lr, epochs, path, data, weights, best=None):
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    ckpt = best or tf.keras.callbacks.ModelCheckpoint(path, monitor="val_accuracy", save_best_only=True)
    model.fit(data[0], validation_data=data[1], epochs=epochs, class_weight=weights, callbacks=[ckpt])
    return ckpt


p = argparse.ArgumentParser()
p.add_argument("--out", default="outputs")
p.add_argument("--base-epochs", type=int, default=5)
p.add_argument("--epochs", type=int, default=4, help="epochs for each transfer stage")
p.add_argument("--weights", default="imagenet")
a = p.parse_args()
tf.keras.utils.set_random_seed(SEED)

train = pd.read_csv(f"{a.out}/train.csv")
n = train.label.nunique()
cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(n), y=train.label.values)))
data = (make_ds(train, True), make_ds(pd.read_csv(f"{a.out}/val.csv")))

baseline = models.Sequential([
    layers.Input((224, 224, 3)), layers.Rescaling(1 / 255),
    layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
    layers.Conv2D(128, 3, activation="relu"), layers.MaxPooling2D(),
    layers.GlobalAveragePooling2D(), layers.Dropout(0.3),
    layers.Dense(n, activation="softmax")])
baseline.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                 loss="sparse_categorical_crossentropy", metrics=["accuracy"])
baseline.fit(data[0], validation_data=data[1], epochs=a.base_epochs, class_weight=cw)
baseline.save(f"{a.out}/baseline_cnn.keras")

base = tf.keras.applications.EfficientNetB0(
    include_top=False, weights=None if a.weights == "none" else a.weights, input_shape=(224, 224, 3))
base.trainable = False
inputs = layers.Input((224, 224, 3))
x = layers.GlobalAveragePooling2D()(base(inputs, training=False))
model = models.Model(inputs, layers.Dense(n, activation="softmax")(layers.Dropout(0.3)(x)))
path = f"{a.out}/efficientnetb0_best.keras"
best = fit(model, 1e-3, a.epochs, path, data, cw)  # stage 1: new top layer only

base.trainable = True  # stage 2: fine-tune the last 30 layers
for i, layer in enumerate(base.layers):
    layer.trainable = i >= len(base.layers) - 30 and not isinstance(layer, layers.BatchNormalization)
fit(model, 1e-5, a.epochs, path, data, cw, best)
