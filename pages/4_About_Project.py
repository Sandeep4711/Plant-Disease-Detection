"""
About Project, Farmer Field Guidelines & Agritech Methodology.
"""

import streamlit as st
from pathlib import Path
from utils.translations import t, render_language_bar, render_language_selector
from utils.auth import require_auth

BASE_DIR = Path(__file__).resolve().parent.parent

st.set_page_config(page_title="About Project - AgriShield AI", page_icon="📖", layout="wide")

# Load CSS
css_path = BASE_DIR / "assets" / "style.css"
if css_path.exists():
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Require User Authentication
require_auth()

# Dedicated Language Bar
render_language_bar()

st.title("📖 About the Plant Disease Detection Project")
st.markdown("#### *Empowering Agronomists and Farmers with Intelligent Computer Vision*")

st.write("")

# Context & Vision
st.markdown("""
### 🌍 Project Vision
Plant diseases are a continuous threat to agricultural productivity, contributing to an estimated **20% to 40% loss in global crop yield annually**. In smallholder farming communities across developing regions, access to certified plant pathologists is severely limited.

This project delivers an automated, easy-to-use **Deep Learning Web Application** that bridges the diagnostic gap. By analyzing high-resolution leaf photos directly from smartphones or field sensors, the system identifies pathogens at an early symptomatic stage, preventing disease epidemics before they decimate entire harvests.
""")

st.divider()

# Best Practices for Farmers
st.subheader("📸 Farmer Field Guide: How to Capture Optimal Leaf Photos")
st.markdown("For maximum accuracy from the deep learning model, farmers should follow these practical imaging practices:")

g1, g2, g3 = st.columns(3)
with g1:
    st.markdown("""
    <div class="treatment-card">
        <div class="treatment-header">☀️ 1. Lighting & Illumination</div>
        <ul>
            <li>Capture images in bright, indirect natural sunlight.</li>
            <li>Avoid strong direct backlighting or harsh dark shadows.</li>
            <li>Ensure no flash glares or bright reflections on waxy leaves.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

with g2:
    st.markdown("""
    <div class="treatment-card">
        <div class="treatment-header">🔍 2. Focus & Framing</div>
        <ul>
            <li>Fill 70-80% of the camera frame with the affected leaf blade.</li>
            <li>Tap your screen to focus sharply on spots, lesions, or margins.</li>
            <li>Avoid blurry or out-of-focus handheld motion.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

with g3:
    st.markdown("""
    <div class="treatment-card">
        <div class="treatment-header">🍂 3. Background Isolation</div>
        <ul>
            <li>Place a plain background (white paper, cardboard, or palm) behind the leaf if possible.</li>
            <li>Avoid clutter like weeds, fingers, or distant field soil.</li>
            <li>Capture both the upper leaf surface and underside if mold is present.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# Pathology Reference Table
st.subheader("🔬 Comparative Pathology Quick Reference")
st.markdown("How to distinguish confusingly similar solanaceous crop diseases in the field:")

pathology_data = [
    {
        "Disease": "Early Blight (Alternaria solani)",
        "Key Visual Hallmark": "Concentric dark brown rings resembling a bullseye/target with yellow chlorotic halos.",
        "Affected Plant Parts": "Starts strictly on older, lower foliage and progresses upwards."
    },
    {
        "Disease": "Late Blight (Phytophthora infestans)",
        "Key Visual Hallmark": "Large water-soaked irregular lesions; white downy sporulation on leaf undersides during high humidity.",
        "Affected Plant Parts": "Attacks leaves, green fruit, and stems; can destroy an entire field in days."
    },
    {
        "Disease": "Bacterial Spot (Xanthomonas)",
        "Key Visual Hallmark": "Tiny, dark brown to black circular lesions often with greasy water-soaked appearance.",
        "Affected Plant Parts": "Foliage and green fruit surfaces; centers of lesions may drop out forming shot holes."
    },
    {
        "Disease": "Common Rust (Puccinia sorghi)",
        "Key Visual Hallmark": "Golden-brown to cinnamon-brown powdery pustules on both leaf surfaces.",
        "Affected Plant Parts": "Corn leaves and occasionally leaf sheaths."
    }
]

st.dataframe(pathology_data, use_container_width=True)

st.divider()

# Technology Stack
st.subheader("💻 Software & Technology Stack")
t1, t2, t3, t4 = st.columns(4)

with t1:
    st.markdown("""
    **Core Engine:**
    - Python 3.10 - 3.14
    - NumPy & SciPy
    - Pillow (PIL)
    """)

with t2:
    st.markdown("""
    **Deep Learning:**
    - Convolutional Neural Networks
    - Keras & TensorFlow
    - Scikit-learn
    """)

with t3:
    st.markdown("""
    **Web & Visualization:**
    - Streamlit Framework
    - Matplotlib & Seaborn
    - Custom CSS3 / HTML5
    """)

with t4:
    st.markdown("""
    **Persistence & Data:**
    - SQLite 3
    - JSON Knowledgebase
    - Base64 Encoding
    """)

st.caption("Developed for agricultural sustainability, food security, and precision farming.")

with st.sidebar:
    render_language_selector(sidebar=True)
