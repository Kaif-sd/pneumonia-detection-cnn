from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from django.conf import settings

from pneumonia_detection.preprocessing import preprocess_image


@lru_cache(maxsize=1)
def get_model(model_path):
    if not model_path or not Path(model_path).is_file():
        raise FileNotFoundError("Model checkpoint is unavailable. Configure MODEL_PATH.")
    import tensorflow as tf
    return tf.keras.models.load_model(model_path)


def predict_upload(uploaded_file, threshold=None):
    threshold = settings.PREDICTION_THRESHOLD if threshold is None else float(threshold)
    if not 0 < threshold < 1:
        raise ValueError("Threshold must be greater than 0 and less than 1.")
    uploaded_file.seek(0)
    raw = uploaded_file.read(settings.MAX_UPLOAD_BYTES + 1)
    if not raw:
        raise ValueError("The uploaded image is empty.")
    if len(raw) > settings.MAX_UPLOAD_BYTES:
        raise ValueError("The uploaded image exceeds the configured size limit.")
    decoded = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise ValueError("The uploaded file is not a valid image.")
    image = preprocess_image(decoded, (224, 224), True)
    model = get_model(settings.MODEL_PATH)
    probability = float(model.predict(image[None, ...], verbose=0).reshape(-1)[0])
    return {
        "label": "PNEUMONIA" if probability >= threshold else "NORMAL",
        "pneumonia_probability": probability,
        "threshold": threshold,
        "model_name": Path(settings.MODEL_PATH).stem,
        "disclaimer": "Research output only; not a medical diagnosis.",
    }
