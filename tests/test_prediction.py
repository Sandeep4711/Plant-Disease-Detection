"""
Unit Tests for Prediction and Knowledgebase Pipeline.
"""

import pytest
from PIL import Image
from prediction.predict import load_class_names, predict_disease
from utils.disease_database import get_disease_details, load_disease_database
from database.db import log_prediction, get_recent_predictions

def test_load_class_names():
    classes = load_class_names()
    assert isinstance(classes, list)
    assert len(classes) >= 10
    assert "Tomato___Early_blight" in classes
    assert "Tomato___healthy" in classes

def test_disease_database():
    db = load_disease_database()
    assert "Tomato___Early_blight" in db
    details = get_disease_details("Tomato___Early_blight")
    assert details["crop"] == "Tomato"
    assert "Alternaria solani" in details["pathogen"]
    assert len(details["organic_treatment"]) > 0
    assert len(details["chemical_treatment"]) > 0

def test_predict_disease():
    # Synthetic leaf test image
    img = Image.new("RGB", (250, 250), color=(50, 160, 40))
    result = predict_disease(img, top_k=3)

    assert "class_name" in result
    assert "crop" in result
    assert "confidence" in result
    assert 0.0 <= result["confidence"] <= 1.0
    assert "severity" in result
    assert "top_k_predictions" in result
    assert len(result["top_k_predictions"]) == 3

def test_grape_leaf_blight_details():
    details = get_disease_details("Grape___Leaf_blight_(Isariopsis_Leaf_Spot)")
    assert details["crop"] == "Grape"
    assert "Pseudocercospora vitis" in details["pathogen"]
    assert len(details["organic_treatment"]) > 0
    assert len(details["chemical_treatment"]) > 0
    assert not details["is_healthy"]

def test_database_logging():
    entry_id = log_prediction(
        filename="test_leaf.jpg",
        crop="Tomato",
        disease_name="Early Blight",
        confidence=0.985,
        severity="Moderate",
        is_healthy=False
    )
    assert entry_id > 0
    recent = get_recent_predictions(limit=5)
    assert len(recent) > 0
    assert recent[0]["crop"] == "Tomato"
