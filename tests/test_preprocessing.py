import numpy as np
import pytest
from pneumonia_detection.preprocessing import preprocess_image

def test_grayscale_shape_range_dtype():
    image=np.full((80,120,3),128,dtype=np.uint8)
    result=preprocess_image(image,(224,224),True)
    assert result.shape==(224,224,1)
    assert result.dtype==np.float32
    assert 0<=result.min()<=result.max()<=1

def test_invalid_image():
    with pytest.raises(ValueError): preprocess_image(None)

def test_invalid_dimensions():
    with pytest.raises(ValueError):
        preprocess_image(np.zeros((10,10),dtype=np.uint8),(0,10))
