"""
Unit Tests for Multilingual Translation Engine.
"""

import pytest
from utils.translations import t, LANGUAGES, translate_disease_name, get_current_language
import streamlit as st

def test_language_definitions():
    assert "English" in LANGUAGES
    assert "Telugu" in LANGUAGES
    assert "Hindi" in LANGUAGES
    assert "Tamil" in LANGUAGES

def test_ui_translation():
    st.session_state["language"] = "English"
    assert t("quick_diagnosis") == "Quick Diagnosis"

    st.session_state["language"] = "Telugu"
    assert t("quick_diagnosis") == "త్వరిత వ్యాధి నిర్ధారణ"

    st.session_state["language"] = "Hindi"
    assert t("quick_diagnosis") == "त्वरित रोग पहचान"

    st.session_state["language"] = "Tamil"
    assert t("quick_diagnosis") == "விரைவான நோய் கண்டறிதல்"

def test_disease_translation():
    st.session_state["language"] = "Telugu"
    telugu_name = translate_disease_name("Tomato___Early_blight", "Early Blight")
    assert "ఎర్లీ బ్లైట్" in telugu_name

    st.session_state["language"] = "Hindi"
    hindi_name = translate_disease_name("Tomato___Early_blight", "Early Blight")
    assert "झुलसा" in hindi_name

    st.session_state["language"] = "Tamil"
    tamil_name = translate_disease_name("Tomato___Early_blight", "Early Blight")
    assert "கருகல்" in tamil_name
