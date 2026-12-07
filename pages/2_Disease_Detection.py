"""
Interactive Plant Disease Detection & Diagnostic Workspace with Multilingual Support.
"""

import streamlit as st
from PIL import Image
from pathlib import Path
import io

from prediction.predict import predict_disease
from prediction.image_preprocessing import extract_preprocessing_stages
from database.db import log_prediction, get_recent_predictions, clear_history
from utils.helpers import get_severity_badge, generate_treatment_report_text
from utils.translations import (
    t, render_language_bar, render_language_selector, 
    translate_disease_name, get_current_language
)
from utils.voice_assistant import render_voice_assistant_component
from utils.auth import require_auth

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DIR = BASE_DIR / "assets" / "sample_images"

st.set_page_config(page_title="Disease Detection - AgriShield AI", page_icon="🔬", layout="wide")

# Load CSS
css_path = BASE_DIR / "assets" / "style.css"
if css_path.exists():
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Require User Authentication
require_auth()

# Dedicated Language Buttons at Top
render_language_bar()

st.title(f"🔬 {t('detection_title')}")
st.markdown(t("detection_desc"))

# Input Mode Tabs
input_tab1, input_tab2, input_tab3 = st.tabs([
    t("tab_upload"), 
    t("tab_camera"), 
    t("tab_samples")
])

selected_image = None
image_source_name = "User Upload"

with input_tab1:
    uploaded_file = st.file_uploader(
        t("choose_file"),
        type=["jpg", "jpeg", "png"],
        key="file_uploader"
    )
    if uploaded_file is not None:
        selected_image = Image.open(uploaded_file)
        image_source_name = uploaded_file.name

with input_tab2:
    camera_pic = st.camera_input(t("camera_label"), key="camera_input")
    if camera_pic is not None:
        selected_image = Image.open(camera_pic)
        image_source_name = "Camera Snapshot"

with input_tab3:
    lang = get_current_language()
    if lang == "Telugu":
        samples_display = {
            "టమోటా - ఆరోగ్యకరమైన ఆకు": "tomato_healthy.jpg",
            "టమోటా - ఎర్లీ బ్లైట్ (ముందస్తు ఆకు ఎండు)": "tomato_early_blight.jpg",
            "టమోటా - లేట్ బ్లైట్ (ఆలస్యపు మాడ తెగులు)": "tomato_late_blight.jpg",
            "బంగాళాదుంప - లేట్ బ్లైట్": "potato_late_blight.jpg",
            "మొక్కజొన్న - కుంకుమ తెగులు (రస్ట్)": "corn_common_rust.jpg",
            "యాపిల్ - రస్ట్ తెగులు": "apple_cedar_rust.jpg",
        }
    elif lang == "Hindi":
        samples_display = {
            "टमाटर - स्वस्थ हरी पत्ती": "tomato_healthy.jpg",
            "टमाटर - अगेती झुलसा (Early Blight)": "tomato_early_blight.jpg",
            "टमाटर - पछेती झुलसा (Late Blight)": "tomato_late_blight.jpg",
            "आलू - पछेती झुलसा (Late Blight)": "potato_late_blight.jpg",
            "मक्का - रतुआ रोग (Common Rust)": "corn_common_rust.jpg",
            "सेब - जंग रोग (Cedar Apple Rust)": "apple_cedar_rust.jpg",
        }
    elif lang == "Tamil":
        samples_display = {
            "தக்காளி - ஆரோக்கியமான இலை": "tomato_healthy.jpg",
            "தக்காளி - ஆரம்ப கருகல் நோய்": "tomato_early_blight.jpg",
            "தக்காளி - பிந்தைய கருகல் நோய்": "tomato_late_blight.jpg",
            "உருளைக்கிழங்கு - பிந்தைய கருகல்": "potato_late_blight.jpg",
            "மக்காச்சோளம் - துரு நோய்": "corn_common_rust.jpg",
            "ஆப்பிள் - துரு நோய்": "apple_cedar_rust.jpg",
        }
    else:
        samples_display = {
            "Tomato - Healthy Leaf": "tomato_healthy.jpg",
            "Tomato - Early Blight (Alternaria solani)": "tomato_early_blight.jpg",
            "Tomato - Late Blight (Phytophthora infestans)": "tomato_late_blight.jpg",
            "Potato - Late Blight": "potato_late_blight.jpg",
            "Corn (Maize) - Common Rust": "corn_common_rust.jpg",
            "Apple - Cedar Apple Rust": "apple_cedar_rust.jpg",
        }

    sample_choice = st.selectbox(t("sample_select_label"), list(samples_display.keys()))
    if st.button(t("load_sample_btn"), type="primary"):
        target_path = SAMPLE_DIR / samples_display[sample_choice]
        if target_path.exists():
            selected_image = Image.open(target_path)
            image_source_name = samples_display[sample_choice]
            st.session_state["loaded_sample"] = selected_image
            st.session_state["loaded_sample_name"] = samples_display[sample_choice]

if "loaded_sample" in st.session_state and selected_image is None:
    selected_image = st.session_state["loaded_sample"]
    image_source_name = st.session_state.get("loaded_sample_name", "Preloaded Sample")

st.divider()

if selected_image is not None:
    col_img, col_diag = st.columns([1, 1.3])

    with col_img:
        st.subheader(f"🖼️ {t('input_imagery')}")
        st.image(selected_image, caption=f"Source: {image_source_name}", use_container_width=True)

        with st.expander("🔍 Preprocessing Pipeline", expanded=False):
            stages = extract_preprocessing_stages(selected_image)
            pcol1, pcol2 = st.columns(2)
            with pcol1:
                st.image(stages["resized"], caption="1. Resized (224x224)", use_container_width=True)
                st.image(stages["edges"], caption="3. High-Frequency Edges", use_container_width=True)
            with pcol2:
                st.image(stages["enhanced"], caption="2. Contrast Enhanced", use_container_width=True)
                st.image(stages["leaf_mask"], caption="4. Vegetation Index Mask", use_container_width=True)

    with col_diag:
        st.subheader(f"🧬 {t('diagnostic_analysis')}")
        with st.spinner("Analyzing leaf pathology with CNN feature extraction..."):
            result = predict_disease(selected_image)

        localized_disease_name = translate_disease_name(result["class_name"], result["disease_name"])

        # Result Banner
        box_class = "result-box" if result["is_healthy"] else "result-box danger"
        st.markdown(f"""
        <div class="{box_class}">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <span style="font-size:1.35rem; font-weight:800; color:#111827;">{localized_disease_name}</span>
                {get_severity_badge(result['severity'], result['is_healthy'])}
            </div>
            <p style="margin: 0.4rem 0 0 0; color:#4b5563; font-size:0.95rem;">
                <strong>{t('crop_type')}:</strong> {result['crop']} &nbsp;|&nbsp; 
                <strong>{t('pathogen')}:</strong> {result['pathogen']}
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.write("")
        # Confidence Gauge
        st.write(f"**{t('confidence_score')}:** `{result['confidence_pct']}`")
        st.progress(float(result["confidence"]))

        # Top 3 Candidates
        with st.expander("📊 Top Probability Distribution", expanded=False):
            for candidate in result["top_k_predictions"]:
                c1, c2 = st.columns([2, 1])
                cand_name = translate_disease_name(candidate["class_name"], candidate["disease_name"])
                c1.write(f"**{cand_name}** ({candidate['crop']})")
                c2.write(f"`{candidate['confidence_pct']}`")
                st.progress(float(candidate["confidence"]))

        # Multilingual Voice Assistant
        render_voice_assistant_component(result)

        # Prescription & Recommendations Tabs
        st.write(f"### 📋 {t('treatment_protocol')}")
        tab_org, tab_chem, tab_prev = st.tabs([
            t("tab_organic"), 
            t("tab_chemical"), 
            t("tab_prevention")
        ])

        with tab_org:
            if result["organic_treatment"]:
                for item in result["organic_treatment"]:
                    st.markdown(f"- ✅ **{item}**")
            else:
                st.info("No organic treatment required. Crop is healthy.")

        with tab_chem:
            if result["chemical_treatment"]:
                for item in result["chemical_treatment"]:
                    st.markdown(f"- 🧪 **{item}**")
            else:
                st.info("No chemical application required.")

        with tab_prev:
            if result["prevention"]:
                for item in result["prevention"]:
                    st.markdown(f"- 🛡️ **{item}**")
            else:
                st.info("Maintain standard crop scouting.")

        # Download Report Button
        report_text = generate_treatment_report_text(result)
        st.write("")
        st.download_button(
            label=t("download_report"),
            data=report_text,
            file_name=f"{result['crop']}_{result['disease_name'].replace(' ', '_')}_Report.txt",
            mime="text/plain",
            type="primary"
        )

        # Log prediction to SQLite database
        log_prediction(
            filename=image_source_name,
            crop=result["crop"],
            disease_name=localized_disease_name,
            confidence=result["confidence"],
            severity=result["severity"],
            is_healthy=result["is_healthy"]
        )

else:
    st.info("👆 Please select an image upload method above or pick one of the preloaded sample leaves to begin diagnosis.")

# History Section
st.divider()
st.subheader(f"📜 {t('history_title')}")
col_hist_btn, _ = st.columns([1, 4])
with col_hist_btn:
    if st.button(t("clear_history")):
        clear_history()
        st.success("History cleared.")
        st.rerun()

history_rows = get_recent_predictions(limit=10)
if history_rows:
    st.dataframe(
        [
            {
                "Time": r["timestamp"],
                "Source": r["filename"],
                "Crop": r["crop"],
                "Diagnosis": r["disease_name"],
                "Confidence": f"{r['confidence'] * 100:.2f}%",
                "Severity": r["severity"],
                "Status": t("healthy_crop") if r["is_healthy"] else t("infected_crop")
            }
            for r in history_rows
        ],
        use_container_width=True
    )
else:
    st.caption("No recent diagnosis recorded yet. Test a leaf image above to build history.")

# Sidebar Language Selector
with st.sidebar:
    render_language_selector(sidebar=True)
