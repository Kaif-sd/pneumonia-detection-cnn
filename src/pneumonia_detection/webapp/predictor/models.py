from django.db import models

class Prediction(models.Model):
    NORMAL = "NORMAL"
    PNEUMONIA = "PNEUMONIA"
    LABEL_CHOICES = [(NORMAL, "Normal"), (PNEUMONIA, "Pneumonia")]

    label = models.CharField(max_length=12, choices=LABEL_CHOICES)
    pneumonia_probability = models.FloatField()
    threshold = models.FloatField(default=0.5)
    model_name = models.CharField(max_length=120, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [models.Index(fields=["-created_at"])]

    def __str__(self):
        return f"{self.label} ({self.created_at:%Y-%m-%d %H:%M})"
