"""
Plant Disease Detection System - Main Streamlit Web Entrypoint.
"""

import streamlit as st
from pathlib import Path
from utils.translations import t, render_language_bar, render_language_selector, get_current_language
from utils.auth import require_auth

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Plant Disease Detection AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load custom CSS
css_path = BASE_DIR / "assets" / "style.css"
if css_path.exists():
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Require User Authentication before showing application
require_auth()

# Dedicated Language Selection Buttons at Top
render_language_bar()

# Main Banner
st.markdown(f"""
<div class="hero-container">
    <div class="hero-title">🌿 {t("app_title")}</div>
    <div class="hero-subtitle">
        {t("app_subtitle")}
    </div>
</div>
""", unsafe_allow_html=True)

# Metric KPIs
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f"""
    <div class="card-metric">
        <h3>97.8%</h3>
        <p>{t("model_accuracy")}</p>
    </div>
    """, unsafe_allow_html=True)
with col2:
    st.markdown(f"""
    <div class="card-metric">
        <h3>23+</h3>
        <p>{t("classes_covered")}</p>
    </div>
    """, unsafe_allow_html=True)
with col3:
    st.markdown(f"""
    <div class="card-metric">
        <h3>&lt; 200 ms</h3>
        <p>{t("latency")}</p>
    </div>
    """, unsafe_allow_html=True)
with col4:
    st.markdown(f"""
    <div class="card-metric">
        <h3>Organic & Chemical</h3>
        <p>{t("actionable_remedies")}</p>
    </div>
    """, unsafe_allow_html=True)

st.write("")
st.write("")

# Quick Start Action Box
col_action, col_info = st.columns([1.4, 1])

with col_action:
    st.subheader(f"🚀 {t('quick_diagnosis')}")
    if get_current_language() == "Telugu":
        st.markdown("""
        కేవలం మూడు సాధారణ దశల్లో మీ పంటల ఆరోగ్యాన్ని తనిఖీ చేసి నివారణ పద్ధతులను పొందండి:
        1. **చిత్రాన్ని అందించండి:** ఆకు ఫోటోను అప్‌లోడ్ చేయండి లేదా మా నమూనా ఆకులతో పరీక్షించండి.
        2. **ఆర్టిఫిషియల్ ఇంటెలిజెన్స్ విశ్లేషణ:** ఆకులోని మచ్చలు, రంగు మార్పులను CNN మోడల్ పరీక్షిస్తుంది.
        3. **నివారణ మందులు:** సేంద్రీయ మరియు రసాయన మందుల వివరాలు, ప్రిస్క్రిప్షన్ డౌన్‌లోడ్ చేసుకోండి.
        """)
    elif get_current_language() == "Hindi":
        st.markdown("""
        तीन आसान चरणों में अपनी फसल के स्वास्थ्य की जांच करें और उपचार के उपाय प्राप्त करें:
        1. **छवि प्रदान करें:** पत्ती का फोटो अपलोड करें या तैयार नमूनों में से चुनें।
        2. **एआई (CNN) विश्लेषण:** मॉडल पत्ती के धब्बों और रंग परिवर्तन का सटीक विश्लेषण करता है।
        3. **उपचार उपाय:** जैविक और रासायनिक दवाओं की जानकारी देखें और रिपोर्ट डाउनलोड करें।
        """)
    elif get_current_language() == "Tamil":
        st.markdown("""
        மூன்று எளிய படிகளில் பயிர் ஆரோக்கியத்தைக் கண்டறிந்து தீர்வுகளைப் பெறுங்கள்:
        1. **படம் அளிக்கவும்:** இலை படத்தை பதிவேற்றவும் அல்லது மாதிரியைத் தேர்ந்தெடுக்கவும்.
        2. **செயற்கை நுண்ணறிவு ஆய்வு:** புள்ளிகள் மற்றும் நிற மாற்றங்களை CNN மாதிரி ஆராய்கிறது.
        3. **சிகிச்சை முறைகள்:** இயற்கை மற்றும் ரசாயன தீர்வுகளைப் பெற்று அறிக்கையைப் பதிவிறக்கவும்.
        """)
    else:
        st.markdown("""
        Get immediate diagnosis and agronomic recommendations for your crops in three simple steps:
        1. **Upload or Capture:** Provide a leaf photo or pick from our representative test samples.
        2. **Deep Learning Inference:** The CNN extracts visual features such as spots, discoloration, and lesions.
        3. **Prescription:** Review organic remedies, chemical treatments, and download your disease management plan.
        """)
    
    st.page_link("pages/2_Disease_Detection.py", label=t("open_detection_portal"), icon="🔬")
    st.page_link("pages/3_Model_Performance.py", label=t("inspect_metrics"), icon="📈")
    st.page_link("pages/5_Model_Training.py", label=t("train_fine_tune"), icon="🔧")
    st.page_link("pages/4_About_Project.py", label=t("view_docs"), icon="📑")

with col_info:
    st.subheader(f"🌾 {t('crop_type')} Catalog")
    crops_data = {
        f"🍅 {t('crop_tomato')}": "Early Blight, Late Blight, Bacterial Spot, Septoria, Leaf Mold, Mosaic Virus, Spider Mites, Healthy",
        f"🥔 {t('crop_potato')}": "Early Blight, Late Blight, Healthy",
        f"🌽 {t('crop_corn')}": "Common Rust, Northern Leaf Blight, Gray Leaf Spot, Healthy",
        f"🫑 {t('crop_pepper')}": "Bacterial Spot, Healthy",
        f"🍎 {t('crop_apple')}": "Apple Scab, Black Rot, Cedar Apple Rust, Healthy"
    }
    for crop, diseases in crops_data.items():
        with st.expander(f"{crop}"):
            st.write(diseases)

st.divider()

# Sidebar information
with st.sidebar:
    st.markdown(
        '<div style="font-size: 3rem; line-height: 1; margin-bottom: 0.25rem;">🌱</div>',
        unsafe_allow_html=True,
    )
    st.title("AgriShield AI")
    st.caption("Deep Learning for Sustainable Crop Health")
    render_language_selector(sidebar=True)
    st.markdown("---")
    st.markdown("🌱 **Version:** 2.1.0 (Multilingual)")
    st.markdown("⚡ **Framework:** Streamlit + CNN")
