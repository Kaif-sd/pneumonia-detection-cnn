import os
from pathlib import Path
from fastapi import FastAPI,File,HTTPException,UploadFile
import numpy as np
import cv2
import tensorflow as tf
from .preprocessing import preprocess_image

app=FastAPI(title="Chest X-Ray Pneumonia Classification API",version="1.0.0",
 description="Research/education demo only. Not for clinical diagnosis.")
model=None
model_path=os.getenv("MODEL_PATH")

@app.on_event("startup")
def load_model():
    global model
    if model_path and Path(model_path).is_file():
        model=tf.keras.models.load_model(model_path)

@app.get("/health")
def health():
    return {"status":"ok","model_loaded":model is not None}

@app.post("/predict")
async def predict(file:UploadFile=File(...),threshold:float=.5):
    if model is None: raise HTTPException(503,"Model not loaded; set MODEL_PATH.")
    if not 0<threshold<1: raise HTTPException(422,"threshold must be between 0 and 1.")
    if file.content_type not in {"image/jpeg","image/png","image/jpg"}:
        raise HTTPException(415,"Upload a JPEG or PNG.")
    raw=await file.read()
    if len(raw)>10*1024*1024: raise HTTPException(413,"Image exceeds 10 MB.")
    decoded=cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_UNCHANGED)
    if decoded is None: raise HTTPException(400,"Could not decode image.")
    try:
        image=preprocess_image(decoded,(224,224),True)
        prob=float(model.predict(image[None,...],verbose=0)[0][0])
    except Exception as exc:
        raise HTTPException(400,f"Preprocessing failed: {exc}") from exc
    return {"label":"PNEUMONIA" if prob>=threshold else "NORMAL",
      "pneumonia_probability":prob,"threshold":threshold,
      "disclaimer":"Research output only; not a medical diagnosis."}
