from pathlib import Path
import numpy as np
import tensorflow as tf
from .preprocessing import load_image

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

def _read_numpy(path_tensor, image_size):
    return load_image(path_tensor.numpy().decode("utf-8"), image_size, True).astype(np.float32)

def build_dataset(directory, image_size=(224, 224), batch_size=32, training=False, seed=42):
    directory = Path(directory)
    paths, labels = [], []
    for label, name in enumerate(CLASS_NAMES):
        folder = directory / name
        if not folder.exists():
            raise FileNotFoundError(f"Missing class folder: {folder}")
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                paths.append(str(path)); labels.append(label)
    if not paths:
        raise ValueError(f"No images found in {directory}")
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
    def mapper(path, label):
        image = tf.py_function(lambda p: _read_numpy(p, image_size), [path], tf.float32)
        image.set_shape([image_size[0], image_size[1], 1])
        return image, tf.cast(label, tf.float32)
    ds = ds.map(mapper, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE), np.asarray(labels), np.asarray(paths)

def calculate_class_weights(labels):
    counts = np.bincount(labels, minlength=2)
    if np.any(counts == 0):
        raise ValueError("Both classes must be present.")
    return {i: float(len(labels) / (2 * count)) for i, count in enumerate(counts)}
