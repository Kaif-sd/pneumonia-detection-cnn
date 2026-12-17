from django.contrib import admin
from .models import Prediction

@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display = ("id", "label", "pneumonia_probability", "threshold", "model_name", "created_at")
    list_filter = ("label", "created_at")
    date_hierarchy = "created_at"
    readonly_fields = ("created_at",)
