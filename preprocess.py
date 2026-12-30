"""Make the train/validation/test split and the image pipelines.
Run: python preprocess.py --data PlantVillage
"""
import argparse, json, os
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers

SEED, IMG_SIZE, BATCH = 42, (224, 224), 32


def make_split(data_dir, out):
    os.makedirs(out, exist_ok=True)
    names = sorted(d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d)))
    rows = [(os.path.join(data_dir, c, f), i, c)
            for i, c in enumerate(names)
            for f in sorted(os.listdir(os.path.join(data_dir, c)))
            if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    df = pd.DataFrame(rows, columns=["path", "label", "class"])
    train, rest = train_test_split(df, test_size=0.30, stratify=df.label, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest.label, random_state=SEED)
    for part, name in ((train, "train"), (val, "val"), (test, "test")):
        part.to_csv(f"{out}/{name}.csv", index=False)
    with open(f"{out}/class_names.json", "w") as f:
        json.dump(names, f)
    print("Train", len(train), "| Validation", len(val), "| Test", len(test))


def load_img(path, label):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    return tf.cast(tf.clip_by_value(img, 0, 255), tf.uint8), label


augment = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomBrightness(0.1, value_range=(0, 255)),
])


def make_ds(df, training=False):
    ds = tf.data.Dataset.from_tensor_slices((df.path.values, df.label.values))
    ds = ds.map(load_img, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if training:
        ds = ds.shuffle(2048, seed=SEED)
    ds = ds.batch(BATCH).map(lambda x, y: (tf.cast(x, tf.float32), y))
    if training:
        ds = ds.map(lambda x, y: (augment(x, training=True), y))
    return ds.prefetch(tf.data.AUTOTUNE)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="outputs")
    a = p.parse_args()
    make_split(a.data, a.out)
