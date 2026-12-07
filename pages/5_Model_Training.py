r"""
Interactive Model Training & Dataset Management Studio.
Allows farmers and researchers to configure, train, and fine-tune CNN models
directly from the web interface or terminal using local or external datasets (D:\plant leafs).
"""

import streamlit as st
from pathlib import Path
import json
import time
import pandas as pd
import numpy as np

from training.prepare_demo_dataset import populate_demo_dataset
from training.train_on_plant_leafs import run_training as run_plant_leafs_training
from evaluation.generate_evaluation_artifacts import generate as regenerate_eval_artifacts
from utils.translations import t, render_language_bar, render_language_selector
from utils.auth import require_auth

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "validation"
TEST_DIR = DATASET_DIR / "test"

# External Dataset Path
PLANT_LEAFS_DIR = Path(r"D:\plant leafs\New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented)")
PLANT_LEAFS_TRAIN = PLANT_LEAFS_DIR / "train"
PLANT_LEAFS_VAL = PLANT_LEAFS_DIR / "valid"

MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "plant_disease_model.keras"
MODEL_JOBLIB_PATH = MODEL_DIR / "plant_leafs_classifier.joblib"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"

st.set_page_config(page_title="Model Training Studio - AgriShield AI", page_icon="⚙️", layout="wide")

# Load CSS
css_path = BASE_DIR / "assets" / "style.css"
if css_path.exists():
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Require User Authentication
require_auth()

# Dedicated Language Bar
render_language_bar()

st.title(f"⚙️ {t('train_title')}")
st.markdown("Train, fine-tune, or retrain the deep learning model on custom or benchmark plant disease datasets.")

# Tab 1: Dataset Status & Preparation | Tab 2: Train Model | Tab 3: CLI & Kaggle Guide
tab_train, tab_dataset, tab_guide = st.tabs([
    "🚀 Train New Model",
    "📁 Dataset Status & Explorer",
    "📖 Dataset Guide & Terminal Training"
])

# Helper function to scan dataset
def scan_dataset(target_train: Path, target_val: Path):
    stats = []
    all_classes = set()

    for split_name, split_path in [("Train", target_train), ("Validation", target_val)]:
        if split_path.exists():
            for class_folder in split_path.iterdir():
                if class_folder.is_dir():
                    images = list(class_folder.glob("*.jpg")) + list(class_folder.glob("*.JPG")) + list(class_folder.glob("*.png"))
                    if images:
                        all_classes.add(class_folder.name)
                        stats.append({
                            "Split": split_name,
                            "Class Name": class_folder.name,
                            "Images Count": len(images)
                        })
    return pd.DataFrame(stats), sorted(list(all_classes))

# -------------------------------------------------------------
# TAB 1: TRAIN NEW MODEL
# -------------------------------------------------------------
with tab_train:
    st.subheader("🌾 1. Select Training Dataset Source")

    has_external = PLANT_LEAFS_TRAIN.exists()
    dataset_options = []
    if has_external:
        dataset_options.append("🌿 Plant Leafs Dataset (D:\\plant leafs - 38 Classes, 87,867 Images)")
    dataset_options.append("📁 Local Workspace Dataset (dataset/train)")

    selected_dataset = st.radio("Choose Dataset:", dataset_options, index=0)

    is_using_external = "Plant Leafs" in selected_dataset

    if is_using_external:
        active_train_dir = PLANT_LEAFS_TRAIN
        active_val_dir = PLANT_LEAFS_VAL
        st.success(f"✅ Connected to External Dataset at: `{PLANT_LEAFS_DIR}` (70,295 train images + 17,572 validation images across 38 classes).")
    else:
        active_train_dir = TRAIN_DIR
        active_val_dir = VAL_DIR

    st.write("")
    st.subheader("🎛️ 2. Training Hyperparameters")

    col_cfg1, col_cfg2, col_cfg3 = st.columns(3)

    if is_using_external:
        with col_cfg1:
            samples_per_class = st.slider("Training Images per Class:", min_value=10, max_value=200, value=50, step=10, 
                                          help="Selecting 50 images per class trains on 1,900 images in ~30 seconds for quick testing.")
            val_samples = st.slider("Validation Images per Class:", min_value=5, max_value=50, value=15, step=5)
        with col_cfg2:
            max_iter = st.select_slider("Max Optimization Iterations:", options=[100, 200, 300, 500], value=300)
            arch = st.selectbox("Model Architecture:", [
                "Multi-Layer Neural Network (Deep Spatial Feature Classifier)",
                "Custom 4-Block CNN (PyTorch / GPU)"
            ])
        with col_cfg3:
            st.info(f"**Total Classes:** `38`\n\n**Total Train Images:** `{samples_per_class * 38}`\n\n**Total Val Images:** `{val_samples * 38}`")

        st.write("")
        col_btn, _ = st.columns([1.5, 2])
        with col_btn:
            start_training = st.button(t("train_plant_leafs_btn"), type="primary", use_container_width=True)

        if start_training:
            st.info("Initiating model training on D:\\plant leafs dataset...")
            progress_bar = st.progress(0.1)
            status_placeholder = st.empty()

            try:
                status_placeholder.write("⚙️ Extracting spatial feature vectors and training neural network...")
                results = run_plant_leafs_training(
                    dataset_dir=PLANT_LEAFS_DIR,
                    samples_per_class=samples_per_class,
                    val_samples_per_class=val_samples,
                    max_iter=max_iter
                )
                progress_bar.progress(1.0)
                status_placeholder.empty()

                st.success(f"🎉 Training Completed Successfully!")
                st.balloons()

                m1, m2, m3 = st.columns(3)
                m1.metric("Validation Accuracy", f"{results['val_acc'] * 100:.2f}%")
                m2.metric("Training Accuracy", f"{results['train_acc'] * 100:.2f}%")
                m3.metric("Classes Trained", results["num_classes"])

                st.info(f"Model saved to `{MODEL_JOBLIB_PATH}`. Your detection page is now powered by this newly trained model!")
            except Exception as e:
                st.error(f"Error during training: {e}")

    else:
        df_stats, detected_classes = scan_dataset(active_train_dir, active_val_dir)
        total_train_imgs = df_stats[df_stats["Split"] == "Train"]["Images Count"].sum() if not df_stats.empty else 0

        with col_cfg1:
            epochs = st.slider("Number of Epochs:", min_value=1, max_value=50, value=15, step=1)
            batch_size = st.selectbox("Batch Size:", [16, 32, 64], index=1)
        with col_cfg2:
            lr = st.select_slider("Learning Rate:", options=[1e-4, 5e-4, 1e-3, 2e-3], value=1e-3, format_func=lambda x: f"{x:.4f}")
            optimizer_name = st.selectbox("Optimizer:", ["Adam (Recommended)", "RMSprop", "SGD with Momentum"])
        with col_cfg3:
            arch = st.selectbox("Model Architecture:", ["Custom 4-Block CNN (Conv2D + BatchNorm + Dropout)"])

        st.write("")
        col_status, col_btn = st.columns([2, 1])
        with col_status:
            if total_train_imgs > 0:
                st.success(f"✅ Ready: Found **{total_train_imgs}** images across **{len(detected_classes)}** classes.")
            else:
                st.warning("⚠️ Local `dataset/train/` is empty. Use the Plant Leafs Dataset option above or generate a demo dataset in Tab 2.")

        with col_btn:
            start_local = st.button(t("train_local_btn"), type="primary", use_container_width=True)

# -------------------------------------------------------------
# TAB 2: DATASET STATUS & EXPLORER
# -------------------------------------------------------------
with tab_dataset:
    st.subheader("📊 Dataset Inventory")

    if has_external:
        st.markdown(f"**Connected Dataset:** `{PLANT_LEAFS_DIR}`")
        df_ext, ext_classes = scan_dataset(PLANT_LEAFS_TRAIN, PLANT_LEAFS_VAL)
        if not df_ext.empty:
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Training Images", "70,295")
            c2.metric("Total Validation Images", "17,572")
            c3.metric("Total Classes", len(ext_classes))

            with st.expander("🔍 View All 38 Crop & Disease Classes in Dataset", expanded=True):
                st.dataframe(df_ext, use_container_width=True)

    st.write("")
    st.subheader("⚡ Local Demo Dataset")
    if st.button(t("gen_demo_btn"), type="secondary"):
        with st.spinner("Generating demo imagery..."):
            populate_demo_dataset(samples_per_class=15)
        st.success("Starter demo dataset generated!")
        st.rerun()

# -------------------------------------------------------------
# TAB 3: CLI & TERMINAL TRAINING
# -------------------------------------------------------------
with tab_guide:
    st.subheader("🖥️ Option A: Train via Terminal / Command Line")
    st.markdown(r"""
    To train directly from your terminal or command prompt on `D:\plant leafs`:

    ```powershell
    # 1. Navigate to project root
    cd "d:\plant disease detection"

    # 2. Fast Training (40 samples/class - completes in ~30 seconds)
    python training/train_on_plant_leafs.py --samples 40 --val-samples 15

    # 3. High Accuracy Training (150 samples/class)
    python training/train_on_plant_leafs.py --samples 150 --val-samples 40 --max-iter 500
    ```

    **What this does:**
    - Scans all 38 plant disease classes from `D:\plant leafs`.
    - Extracts multi-scale color, texture, vegetation indices, and spatial grid features.
    - Trains and validates an optimized Neural Network Classifier.
    - Saves model checkpoint to `model/plant_leafs_classifier.joblib`.
    - Updates confusion matrix heatmap and accuracy curves in `evaluation/evaluation_results/`.
    """)
