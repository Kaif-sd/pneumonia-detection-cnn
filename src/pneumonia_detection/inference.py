from pathlib import Path
import tensorflow as tf
from .preprocessing import load_image

def predict_image(model_path,image_path,image_size=(224,224),threshold=.5):
    if not Path(model_path).is_file(): raise FileNotFoundError(f"Model not found: {model_path}")
    model=tf.keras.models.load_model(model_path)
    image=load_image(image_path,image_size,True)
    probability=float(model.predict(image[None,...],verbose=0)[0][0])
    return {"label":"PNEUMONIA" if probability>=threshold else "NORMAL",
      "pneumonia_probability":probability,"threshold":float(threshold),
      "disclaimer":"Research output only; not a medical diagnosis."}
