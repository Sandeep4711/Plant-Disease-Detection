"""
Unit Tests for Multilingual Voice Assistant Module.
"""

import pytest
from utils.voice_assistant import generate_voice_scripts

def test_voice_scripts_healthy():
    mock_result = {
        "crop": "Tomato",
        "disease_name": "Healthy Tomato Leaf",
        "class_name": "Tomato___healthy",
        "confidence": 0.985,
        "confidence_pct": "98.50%",
        "severity": "None",
        "is_healthy": True,
        "organic_treatment": [],
        "chemical_treatment": []
    }
    scripts = generate_voice_scripts(mock_result)

    assert "en" in scripts
    assert "te" in scripts
    assert "hi" in scripts
    assert "ta" in scripts

    # English test
    assert "healthy" in scripts["en"].lower()
    assert "tomato" in scripts["en"].lower()

    # Telugu test
    assert "టమోటా" in scripts["te"]
    assert "ఆరోగ్యంగా" in scripts["te"]

    # Hindi test
    assert "टमाटर" in scripts["hi"]
    assert "स्वस्थ" in scripts["hi"]

    # Tamil test
    assert "தக்காளி" in scripts["ta"]
    assert "ஆரோக்கியமாக" in scripts["ta"]

def test_voice_scripts_infected():
    mock_result = {
        "crop": "Tomato",
        "disease_name": "Early Blight",
        "class_name": "Tomato___Early_blight",
        "confidence": 0.942,
        "confidence_pct": "94.20%",
        "severity": "Moderate",
        "is_healthy": False,
        "organic_treatment": ["Prune and remove infected lower foliage."],
        "chemical_treatment": ["Apply Chlorothalonil or Mancozeb."]
    }
    scripts = generate_voice_scripts(mock_result)

    assert "en" in scripts
    assert "te" in scripts
    assert "hi" in scripts
    assert "ta" in scripts

    # Check that disease warnings exist
    assert "early blight" in scripts["en"].lower()
    assert "ఎర్లీ బ్లైట్" in scripts["te"]
    assert "झुलसा" in scripts["hi"]
    assert "கருகல்" in scripts["ta"]
