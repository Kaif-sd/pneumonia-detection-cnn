from pathlib import Path
import cv2
import numpy as np

def preprocess_image(image, image_size=(224, 224), grayscale=True):
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image is empty or invalid.")
    if image.ndim not in (2, 3):
        raise ValueError(f"Expected a 2D or 3D image, received shape {image.shape}.")
    if image.ndim == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        if grayscale:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif image.shape[2] == 1:
            image = image[:, :, 0]
    elif not grayscale:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    height, width = image_size
    if height <= 0 or width <= 0:
        raise ValueError("Image dimensions must be positive.")
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    result = resized.astype(np.float32) / 255.0
    if grayscale:
        result = result[..., np.newaxis]
    return result

def load_image(path, image_size=(224, 224), grayscale=True):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"OpenCV could not decode image: {path}")
    return preprocess_image(image, image_size, grayscale)
