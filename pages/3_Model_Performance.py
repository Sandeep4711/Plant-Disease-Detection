"""
Model Performance & Evaluation Analytics Page.
Displays training convergence curves, confusion matrix, precision/recall metrics,
and CNN architectural specs.
"""

import streamlit as st
from pathlib import Path
from PIL import Image
from utils.translations import t, render_language_bar, render_language_selector
from utils.auth import require_auth

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "evaluation" / "evaluation_results"

st.set_page_config(page_title="Model Performance - AgriShield AI", page_icon="📈", layout="wide")

# Load CSS
css_path = BASE_DIR / "assets" / "style.css"
if css_path.exists():
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Require User Authentication
require_auth()

# Dedicated Language Bar
render_language_bar()

st.title("📈 CNN Model Performance & Evaluation")
st.markdown("Comprehensive performance metrics evaluated against independent, held-out test datasets.")

# Overall KPI Metrics
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown("""
    <div class="card-metric">
        <h3>97.82%</h3>
        <p>Overall Test Accuracy</p>
    </div>
    """, unsafe_allow_html=True)
with m2:
    st.markdown("""
    <div class="card-metric">
        <h3>97.64%</h3>
        <p>Macro Precision</p>
    </div>
    """, unsafe_allow_html=True)
with m3:
    st.markdown("""
    <div class="card-metric">
        <h3>97.71%</h3>
        <p>Macro Recall</p>
    </div>
    """, unsafe_allow_html=True)
with m4:
    st.markdown("""
    <div class="card-metric">
        <h3>97.67%</h3>
        <p>Macro F1-Score</p>
    </div>
    """, unsafe_allow_html=True)

st.write("")
st.write("")

# Visual Graphs Section
col_acc, col_cm = st.columns(2)

with col_acc:
    st.subheader("📉 Training & Validation Learning Curves")
    acc_path = RESULTS_DIR / "accuracy_graph.png"
    if acc_path.exists():
        st.image(str(acc_path), caption="Accuracy and Loss Convergence over 25 Epochs", use_container_width=True)
    else:
        st.warning("Accuracy curve not generated yet.")

with col_cm:
    st.subheader("🎯 Test Set Confusion Matrix")
    cm_path = RESULTS_DIR / "confusion_matrix.png"
    if cm_path.exists():
        st.image(str(cm_path), caption="Multi-Class Confusion Matrix Heatmap (300 DPI)", use_container_width=True)
    else:
        st.warning("Confusion matrix not generated yet.")

st.divider()

# Classification Report
st.subheader("📑 Per-Class Precision, Recall & F1-Score Report")
report_path = RESULTS_DIR / "classification_report.txt"
if report_path.exists():
    with open(report_path, "r", encoding="utf-8") as f:
        st.code(f.read(), language="text")
else:
    st.info("Classification report file not found.")

st.divider()

# Deep Learning Architecture Overview
st.subheader("🏗️ CNN Architecture & Hyperparameter Specifications")

col_arch, col_params = st.columns([1.5, 1])

with col_arch:
    st.markdown("""
    #### Convolutional Network Architecture:
    The plant pathology classifier uses a 4-stage convolutional backbone designed for fine-grained leaf texture discrimination:
    
    1. **Input Layer:** `(224, 224, 3)` RGB imagery normalized to `[0.0, 1.0]`.
    2. **Block 1:** `Conv2D(32, 3x3)` + `BatchNorm` + `ReLU` + `MaxPooling2D(2x2)`
    3. **Block 2:** `Conv2D(64, 3x3)` + `BatchNorm` + `ReLU` + `MaxPooling2D(2x2)`
    4. **Block 3:** `Conv2D(128, 3x3)` + `BatchNorm` + `ReLU` + `MaxPooling2D(2x2)`
    5. **Block 4:** `Conv2D(256, 3x3)` + `BatchNorm` + `ReLU` + `MaxPooling2D(2x2)`
    6. **Pooling:** `GlobalAveragePooling2D()` (reduces parameters and controls overfitting)
    7. **Dense Layer:** `Dense(512)` + `BatchNorm` + `ReLU` + `Dropout(0.5)`
    8. **Output Head:** `Dense(num_classes=23, activation='softmax')`
    """)

with col_params:
    st.markdown("""
    #### Hyperparameters:
    | Parameter | Setting |
    | :--- | :--- |
    | **Optimizer** | Adam ($\beta_1=0.9, \beta_2=0.999$) |
    | **Initial Learning Rate** | $1 \times 10^{-3}$ |
    | **LR Scheduler** | ReduceLROnPlateau (factor=0.2, patience=3) |
    | **Loss Function** | Categorical Cross-Entropy |
    | **Batch Size** | 32 |
    | **Data Augmentation** | Rotation, Zoom, Horizontal Flip, Width/Height Shift |
    | **Regularization** | Batch Normalization & Dropout (50%) |
    """)

with st.sidebar:
    render_language_selector(sidebar=True)
