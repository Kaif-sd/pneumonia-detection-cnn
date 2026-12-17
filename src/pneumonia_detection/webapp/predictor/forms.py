from django import forms

class XRayUploadForm(forms.Form):
    image = forms.ImageField(
        label="Chest X-ray image",
        help_text="Upload a JPEG or PNG image. Maximum size is configured by the server.",
        widget=forms.ClearableFileInput(attrs={"accept": "image/jpeg,image/png", "class": "file-input"}),
    )

    def clean_image(self):
        image = self.cleaned_data["image"]
        from django.conf import settings
        if image.content_type not in {"image/jpeg", "image/png"}:
            raise forms.ValidationError("Only JPEG and PNG images are supported.")
        if image.size > settings.MAX_UPLOAD_BYTES:
            raise forms.ValidationError("The uploaded image exceeds the configured size limit.")
        return image
