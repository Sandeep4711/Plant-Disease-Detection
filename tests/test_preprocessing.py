"""
Unit Tests for Image Preprocessing Pipeline.
"""

import pytest
import numpy as np
from PIL import Image
from prediction.image_preprocessing import load_and_preprocess_image, extract_preprocessing_stages

def test_load_and_preprocess_image():
    # Create synthetic test image
    img = Image.new("RGB", (400, 300), color=(50, 150, 50))
    tensor, display_img = load_and_preprocess_image(img, target_size=(224, 224), normalize=True)

    assert tensor.shape == (1, 224, 224, 3)
    assert tensor.dtype == np.float32
    assert tensor.min() >= 0.0
    assert tensor.max() <= 1.0
    assert isinstance(display_img, Image.Image)

def test_extract_preprocessing_stages():
    img = Image.new("RGB", (200, 200), color=(70, 120, 60))
    stages = extract_preprocessing_stages(img, target_size=(224, 224))

    expected_keys = ["original", "resized", "enhanced", "edges", "leaf_mask"]
    for k in expected_keys:
        assert k in stages
        assert isinstance(stages[k], Image.Image)
    assert stages["resized"].size == (224, 224)
