# Resume Project Descriptions

Use the version that best matches the role. Keep the implementation details consistent with the code and add measured results only after running your own experiments.

## AI/ML Engineer

**Chest X-ray Classification | TensorFlow, Keras, CNN, VGG16, OpenCV, Django**

- Developed an end-to-end computer vision pipeline to classify chest X-ray images using a custom CNN and VGG16 transfer learning.
- Built reproducible data preparation, image preprocessing, training, checkpoint selection, hyperparameter tuning, and held-out evaluation workflows.
- Integrated model inference into a Django application and REST API, separating preprocessing and model-serving logic from the web layer.

## Python Developer

**Chest X-ray Classification Platform | Python, Django, Django REST Framework, PostgreSQL, TensorFlow**

- Engineered a modular Django application with image-upload validation, REST endpoints, ORM-backed prediction metadata, admin tooling, and environment-based configuration.
- Integrated a cached TensorFlow inference service with reusable Python preprocessing modules and structured error handling.
- Added automated tests, Docker packaging, static asset management, database migrations, and CI workflows.

## Software Engineer

**End-to-End ML Web Platform | Python, Django, REST APIs, Docker, CI/CD**

- Designed a layered application architecture connecting a browser interface, REST API, inference service, and relational database.
- Implemented upload constraints, request throttling, secure deployment settings, health checks, and container-based runtime configuration.
- Documented system architecture, model/data limitations, local setup, API usage, and deployment procedures.

## Before adding metrics

Run experiments on the held-out test split and record the checkpoint identifier, split protocol, seed, sample counts, threshold, sensitivity, specificity, precision, F1, ROC-AUC, and PR-AUC. Do not add unmeasured accuracy, latency, or deployment claims.
