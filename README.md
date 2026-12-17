# Pneumonia Detection with CNN and Django

An end-to-end computer vision application for classifying pediatric chest X-ray images as `NORMAL` or `PNEUMONIA`. The repository combines a reproducible TensorFlow/Keras training and evaluation workflow, a Django web application, a REST inference endpoint, and the original FastAPI service.

**Research and education only. Not a medical device.** The model has no clinical or external validation. Do not use predictions for diagnosis, triage, treatment, or clinical decisions.

## Capabilities

- Custom CNN and VGG16 transfer-learning architectures.
- OpenCV image decoding, grayscale conversion, resizing, and normalization.
- Patient-group-aware validation partitioning using filename tokens where available.
- Reproducible training, early stopping, class weighting, checkpoint selection, and hyperparameter search.
- Held-out test evaluation with accuracy, precision, sensitivity, specificity, F1, ROC-AUC, PR-AUC, and confusion matrix.
- Django web interface with image upload and inference results.
- Django REST Framework prediction endpoint and health endpoint.
- Prediction metadata history; uploaded image bytes are not persisted by the application.
- Admin interface, environment-based configuration, PostgreSQL support, static asset handling, Docker, and CI.

## Architecture

```text
Browser / API client
       |
       v
Django + Django REST Framework
       |
       +---- Validation and upload limits
       |
       v
Inference service (cached model)
       |
       +---- OpenCV preprocessing
       |
       v
TensorFlow / Keras checkpoint
       |
       v
Prediction metadata -> Database
```

The ML pipeline remains separated from the Django presentation and HTTP layers. The existing FastAPI inference service is retained for standalone API use.

## Repository layout

```text
configs/                         Training configuration
docs/                            Model, data, experiment, architecture cards
src/pneumonia_detection/         Reusable ML package
  webapp/
    config/                      Django settings, URLs, WSGI, ASGI
    predictor/                   Views, API, models, inference service, tests
    templates/                   Django templates
    static/                      Frontend assets
  api.py                         Original FastAPI service
  data.py train.py evaluate.py   ML workflow
manage.py                        Django management entry point
tests/                           ML pipeline tests
Dockerfile                       Container deployment
```

## Requirements

- Python 3.10 or 3.11
- A trained Keras checkpoint for predictions
- Dataset files for training and evaluation

TensorFlow accelerator support depends on the operating system and hardware. Use the official TensorFlow installation guidance for GPU-specific environments.

## Local setup

```bash
git clone <repository-url>
cd pneumonia-detection-cnn
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
cp .env.example .env
```

Set a unique `DJANGO_SECRET_KEY`, `DJANGO_ALLOWED_HOSTS`, and `MODEL_PATH` in your environment. The application reads environment variables directly; load `.env` through your preferred environment manager.

Prepare and train the model using the existing CLI:

```bash
pneumonia prepare-data --data-dir data/raw/chest_xray --output-dir data/processed --val-size 0.15 --seed 42
pneumonia train --config configs/default.yaml --data-dir data/processed --model cnn
```

Configure the selected checkpoint:

```bash
export MODEL_PATH=artifacts/cnn/<run-id>/best.keras
```

Initialize the database and run Django:

```bash
python manage.py migrate
python manage.py createsuperuser
python manage.py runserver
```

Open `http://127.0.0.1:8000/`. The admin interface is available at `/admin/`.

## Django endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Web interface |
| GET | `/health/` | Application and model configuration status |
| POST | `/api/predict/` | Multipart image inference |
| `/admin/` | Django admin | Prediction metadata administration |

Example API request:

```bash
curl -X POST http://127.0.0.1:8000/api/predict/ \
  -F "image=@sample-xray.png" \
  -F "threshold=0.5"
```

Example response:

```json
{
  "label": "NORMAL",
  "pneumonia_probability": 0.12,
  "threshold": 0.5,
  "model_name": "best"
}
```

The probability is the model's sigmoid output, not a calibrated clinical probability. The threshold is a software parameter and is not clinically validated.

## Original FastAPI service

The original FastAPI service remains available:

```bash
MODEL_PATH=artifacts/cnn/<run-id>/best.keras \
uvicorn pneumonia_detection.api:app --host 0.0.0.0 --port 8001
```

Its interactive API documentation is available at `/docs`.

## Docker

Build and run after setting the model path and Django secret:

```bash
docker build -t chest-xray-ai .
docker run --rm -p 8000:8000 \
  -e DJANGO_SECRET_KEY="replace-this" \
  -e DJANGO_ALLOWED_HOSTS="localhost,127.0.0.1" \
  -e DJANGO_DEBUG=false \
  -e MODEL_PATH=/models/cnn/<run-id>/best.keras \
  -v "$(pwd)/artifacts:/models:ro" \
  chest-xray-ai
```

For persistent production deployments, configure `DATABASE_URL` with PostgreSQL and mount model artifacts from durable storage. Do not bake private datasets, checkpoints, secrets, or patient images into the repository or container image.

## Configuration

| Variable | Description |
|---|---|
| `DJANGO_SECRET_KEY` | Unique secret key; required for deployment |
| `DJANGO_DEBUG` | Enable debug mode only for local development |
| `DJANGO_ALLOWED_HOSTS` | Comma-separated allowed hostnames |
| `DJANGO_CSRF_TRUSTED_ORIGINS` | Comma-separated trusted HTTPS origins |
| `DATABASE_URL` | PostgreSQL connection URL; SQLite is used if omitted |
| `MODEL_PATH` | Path to trained `.keras` checkpoint |
| `PREDICTION_THRESHOLD` | Default classification threshold |
| `MAX_UPLOAD_MB` | Maximum uploaded image size |
| `SECURE_SSL_REDIRECT` | HTTPS redirect in non-debug mode |

## Testing and quality

```bash
ruff check src tests
pytest -q
python manage.py check
python manage.py check --deploy
```

The model-dependent inference path requires a trained checkpoint. Web and API tests mock inference where possible.

## Dataset and methodology

The project is based on the Chest X-Ray Images (Pneumonia) collection associated with Kermany et al. (2018), *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*, Cell.

- Original dataset record: https://data.mendeley.com/datasets/rscbjbr9sj/2
- Dataset overview: https://complexity.cecs.ucf.edu/chest-x-ray-images-pneumonia/
- Common Kaggle mirror: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

Do not commit or redistribute patient images. Verify the terms of the exact dataset copy you obtain and retain the original authors' attribution. Dataset counts vary by mirror. The validation split uses filename tokens as a proxy for patient grouping where possible; this is not verified patient metadata. Review `split_summary.json` and disclose this limitation.

## Responsible reporting

Report sensitivity, specificity, precision, F1, ROC-AUC, PR-AUC, threshold, confusion matrix, sample counts, split protocol, seed, and model identifier rather than accuracy alone. Select thresholds using validation data, not the held-out test set. Potential shortcut learning, leakage, label noise, domain shift, calibration error, and subgroup performance require further study.

## Deployment notes

This repository includes production-oriented configuration, containerization, static asset serving, database support, upload limits, throttling, and CI. A real production launch still requires a trained and validated model artifact, managed secrets, HTTPS, persistent database and artifact storage, operational monitoring, backups, dependency/security review, and environment-specific load testing. No trained checkpoint or medical dataset is included in this source archive.

## License

Source code is MIT licensed. Dataset images and pretrained model weights are subject to their respective licenses and attribution requirements.
