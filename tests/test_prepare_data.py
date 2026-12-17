from pathlib import Path
import pytest
from pneumonia_detection.prepare_data import patient_group,collect_images

def test_person_token():
    assert patient_group("person123_bacteria_case.jpeg")=="person123"

def test_fallback_group():
    assert patient_group("normal_case_1.jpeg")=="normal_case_1"

def test_missing_class_folder(tmp_path):
    (tmp_path/"NORMAL").mkdir()
    with pytest.raises(FileNotFoundError): collect_images(tmp_path)
