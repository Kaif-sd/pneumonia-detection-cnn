from django.conf import settings
from django.contrib import messages
from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.http import require_GET, require_POST
from rest_framework import status
from rest_framework.parsers import FormParser, MultiPartParser
from rest_framework.response import Response
from rest_framework.views import APIView

from .forms import XRayUploadForm
from .models import Prediction
from .serializers import PredictionUploadSerializer
from .services import predict_upload


def home(request):
    result = None
    form = XRayUploadForm()
    if request.method == "POST":
        form = XRayUploadForm(request.POST, request.FILES)
        if form.is_valid():
            try:
                result = predict_upload(form.cleaned_data["image"])
                Prediction.objects.create(
                    label=result["label"],
                    pneumonia_probability=result["pneumonia_probability"],
                    threshold=result["threshold"],
                    model_name=result["model_name"],
                )
            except FileNotFoundError as exc:
                messages.error(request, str(exc))
            except (ValueError, OSError) as exc:
                form.add_error("image", str(exc))
    history = Prediction.objects.all()[:8]
    return render(request, "predictor/home.html", {"form": form, "result": result, "history": history})


@require_GET
def health(request):
    from pathlib import Path
    model_ready = bool(settings.MODEL_PATH and Path(settings.MODEL_PATH).is_file())
    return JsonResponse({"status": "ok", "model_configured": model_ready})


class PredictionAPIView(APIView):
    parser_classes = [MultiPartParser, FormParser]

    def post(self, request):
        serializer = PredictionUploadSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        data = serializer.validated_data
        try:
            result = predict_upload(data["image"], data.get("threshold"))
        except FileNotFoundError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_503_SERVICE_UNAVAILABLE)
        except ValueError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        Prediction.objects.create(
            label=result["label"],
            pneumonia_probability=result["pneumonia_probability"],
            threshold=result["threshold"],
            model_name=result["model_name"],
        )
        return Response(result, status=status.HTTP_200_OK)
