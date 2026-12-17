# Architecture

```mermaid
flowchart TD
 A[Original X-ray dataset] --> B[Validation split and audit]
 B --> C[OpenCV preprocessing]
 C --> D[TensorFlow data pipeline]
 D --> E1[Custom CNN]
 D --> E2[VGG16 transfer learning]
 E1 --> F[Validation checkpoint selection]
 E2 --> F
 F --> G[Held-out test evaluation]
 G --> H[Metrics and plots]
 F --> I[FastAPI inference]
```

Training and evaluation are separate commands; test images are not loaded by the training pipeline.
