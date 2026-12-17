from django.db import migrations, models


class Migration(migrations.Migration):
    initial = True
    dependencies = []
    operations = [
        migrations.CreateModel(
            name="Prediction",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("label", models.CharField(choices=[("NORMAL", "Normal"), ("PNEUMONIA", "Pneumonia")], max_length=12)),
                ("pneumonia_probability", models.FloatField()),
                ("threshold", models.FloatField(default=0.5)),
                ("model_name", models.CharField(blank=True, max_length=120)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
            ],
            options={"ordering": ["-created_at"]},
        ),
        migrations.AddIndex(
            model_name="prediction",
            index=models.Index(fields=["-created_at"], name="predictor__created_5c31d4_idx"),
        ),
    ]
