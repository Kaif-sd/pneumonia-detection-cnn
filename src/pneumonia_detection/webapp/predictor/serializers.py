from django.conf import settings
from rest_framework import serializers


class PredictionUploadSerializer(serializers.Serializer):
    image = serializers.ImageField()
    threshold = serializers.FloatField(required=False, min_value=0.000001, max_value=0.999999)

    def validate_image(self, image):
        if image.content_type not in {"image/jpeg", "image/png"}:
            raise serializers.ValidationError("Only JPEG and PNG images are supported.")
        if image.size > settings.MAX_UPLOAD_BYTES:
            raise serializers.ValidationError("The uploaded image exceeds the configured size limit.")
        return image
