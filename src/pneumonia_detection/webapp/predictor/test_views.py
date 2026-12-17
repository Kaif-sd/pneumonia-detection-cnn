from django.test import TestCase
from django.urls import reverse
from unittest.mock import patch

from .models import Prediction


class WebApplicationTests(TestCase):
    def test_home_page_renders(self):
        response = self.client.get(reverse("predictor:home"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Chest X-ray")

    def test_health_endpoint(self):
        response = self.client.get(reverse("predictor:health"))
        self.assertEqual(response.status_code, 200)
        self.assertIn("status", response.json())

    @patch("pneumonia_detection.webapp.predictor.views.predict_upload")
    def test_prediction_api_records_result(self, predict_upload):
        from io import BytesIO
        from PIL import Image
        from django.core.files.uploadedfile import SimpleUploadedFile

        image_buffer = BytesIO()
        Image.new("RGB", (2, 2), color="white").save(image_buffer, format="PNG")
        predict_upload.return_value = {
            "label": "NORMAL",
            "pneumonia_probability": 0.12,
            "threshold": 0.5,
            "model_name": "test-model",
        }
        response = self.client.post(
            reverse("predictor:api_predict"),
            {"image": SimpleUploadedFile("xray.png", image_buffer.getvalue(), content_type="image/png")},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(Prediction.objects.count(), 1)
