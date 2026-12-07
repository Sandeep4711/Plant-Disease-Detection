"""
Home & Project Overview Page.
Explains the Problem Statement, Proposed Solution, and System Architecture.
"""

import streamlit as st
from pathlib import Path
from utils.disease_database import get_all_supported_diseases
from utils.translations import t, render_language_bar, render_language_selector, get_current_language
from utils.auth import require_auth

BASE_DIR = Path(__file__).resolve().parent.parent

st.set_page_config(page_title="Home - Plant Disease Detection", page_icon="🌱", layout="wide")

# Load CSS
css_path = BASE_DIR / "assets" / "style.css"
if css_path.exists():
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Protect page with authentication
require_auth()

# Dedicated Language Bar
render_language_bar()

st.title(f"🌱 {t('app_title')}")
st.markdown("#### *AI-Driven Crop Protection & Early Stage Disease Diagnosis*")

st.write("")

# Section 1 & 2: Problem & Solution
col_prob, col_sol = st.columns(2)

with col_prob:
    st.markdown("""
    ### ⚠️ 1. Problem Statement
    Agriculture is one of the most critical sectors worldwide, sustaining global food supplies and farmer livelihoods. 
    However, farmers consistently suffer massive harvest losses caused by destructive plant pathogens.
    
    * **Challenges with Manual Observation:**
      * Traditional visual observation of leaves is labor-intensive and slow.
      * Reliance on agricultural extension officers causes critical delays.
      * Early symptoms (such as faint chlorosis or microscopic water-soaked spots) are easily misidentified.
      * Misdiagnosis leads to inappropriate pesticide use, high input costs, and environmental contamination.
    
    * **The Urgency:**
      Early detection of foliage infection is crucial to isolate diseased crops before pathogens spread through wind, 
      water splash, or insect vectors.
    """)

with col_sol:
    st.markdown("""
    ### 💡 2. Proposed Solution
    The proposed solution is an **Automated Plant Disease Detection System** leveraging 
    **Deep Convolutional Neural Networks (CNNs)**.
    
    * **Intelligent Feature Extraction:**
      The CNN model automatically extracts high-level spatial visual features from leaf photographs—including 
      concentric target-like rings, bacterial water-soaking, fungal pustules, and vein-delimited chlorosis.
    
    * **Instant Decision Support:**
      Classifies leaves into distinct disease or healthy categories with probabilistic confidence metrics.
    
    * **Holistic Treatment Engine:**
      Provides farmers with tailored organic remedies, chemical options, and long-term preventive cultural practices.
    """)

st.write("")
st.page_link("pages/2_Disease_Detection.py", label=t("launch_detect_btn"), icon="🌿")

st.divider()

# Section 3: How the System Works
st.subheader("⚙️ 3. How the System Works")
st.markdown("The system processes agricultural imagery through a complete 7-stage end-to-end pipeline:")

col_s1, col_s2, col_s3, col_s4 = st.columns(4)
with col_s1:
    st.markdown("""
    <div class="step-card">
        <div class="step-number">1</div>
        <strong>Image Collection</strong>
        <p style="font-size:0.85rem; color:#4b5563; margin-top:0.3rem;">
            Leaf photos collected from field cameras, mobile phones, or benchmarks like the PlantVillage repository.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col_s2:
    st.markdown("""
    <div class="step-card">
        <div class="step-number">2</div>
        <strong>Image Preprocessing</strong>
        <p style="font-size:0.85rem; color:#4b5563; margin-top:0.3rem;">
            Images resized to uniform 224x224 pixels, pixel intensities normalized to [0,1], and color balanced.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col_s3:
    st.markdown("""
    <div class="step-card">
        <div class="step-number">3</div>
        <strong>Dataset Preparation</strong>
        <p style="font-size:0.85rem; color:#4b5563; margin-top:0.3rem;">
            Stratified partitioning into training (70%), validation (15%), and unseen test sets (15%) with data augmentation.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col_s4:
    st.markdown("""
    <div class="step-card">
        <div class="step-number">4</div>
        <strong>CNN Training</strong>
        <p style="font-size:0.85rem; color:#4b5563; margin-top:0.3rem;">
            Deep 4-stage convolutional blocks with Batch Normalization, Adam optimization, and categorical cross-entropy.
        </p>
    </div>
    """, unsafe_allow_html=True)

st.write("")

col_s5, col_s6, col_s7 = st.columns(3)
with col_s5:
    st.markdown("""
    <div class="step-card">
        <div class="step-number">5</div>
        <strong>Feature Extraction</strong>
        <p style="font-size:0.85rem; color:#4b5563; margin-top:0.3rem;">
            Filters detect low-level edges up to high-level lesion patterns, necrosis boundaries, and chlorotic halos.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col_s6:
    st.markdown("""
    <div class="step-card">
        <div class="step-number">6</div>
        <strong>Disease Classification</strong>
        <p style="font-size:0.85rem; color:#4b5563; margin-top:0.3rem;">
            Softmax output layer computes probability distribution across 23+ disease and healthy classes.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col_s7:
    st.markdown("""
    <div class="step-card">
        <div class="step-number">7</div>
        <strong>Treatment & Precautions</strong>
        <p style="font-size:0.85rem; color:#4b5563; margin-top:0.3rem;">
            Instantly yields actionable advice: biological controls, chemical dosages, and downloadable reports.
        </p>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# Supported Catalog
st.subheader("📚 Supported Crop & Disease Taxonomy")
st.markdown("Browse through the diseases identified by our deep learning model:")

crops_dict = get_all_supported_diseases()
tabs = st.tabs(list(crops_dict.keys()))

for tab, (crop_name, diseases) in zip(tabs, crops_dict.items()):
    with tab:
        cols = st.columns(3)
        for i, d in enumerate(diseases):
            c = cols[i % 3]
            badge_color = "green" if d["is_healthy"] else ("amber" if d["severity"] == "Moderate" else "red")
            with c:
                st.markdown(f"""
                <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:10px; padding:0.9rem; margin-bottom:0.7rem;">
                    <strong>{d['disease_name']}</strong><br/>
                    <span style="font-size:0.8rem; color:#6b7280;">Severity: {d['severity']}</span>
                </div>
                """, unsafe_allow_html=True)

with st.sidebar:
    render_language_selector(sidebar=True)
