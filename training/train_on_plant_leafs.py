r"""
Training Pipeline for the Plant Leafs Dataset (D:\plant leafs).
Scans the 38 classes from D:\plant leafs\New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented),
extracts 136-dimensional multi-space color, pathology, Laplacian spot, and spatial features,
trains an offline Soft-Voting Ensemble (Random Forest + Extra Trees + Scaled Neural Network),
evaluates on the validation set, and updates model checkpoints and evaluation artifacts.
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
import joblib

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = Path(r"D:\plant leafs\New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented)")
TRAIN_DIR = DEFAULT_DATASET_DIR / "train"
VAL_DIR = DEFAULT_DATASET_DIR / "valid"

MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "plant_leafs_classifier.joblib"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
RESULTS_DIR = BASE_DIR / "evaluation" / "evaluation_results"

def extract_leaf_features(img: Image.Image, size=(128, 128)) -> np.ndarray:
    """
    Extracts 136-dimensional multi-scale agronomic visual features from a plant leaf image:
    1. RGB Moments, Percentiles & Histograms (42): Mean, std, 10/50/90th percentiles, IQR, and 8-bin R/G/B histograms.
    2. HSV Color Distribution (38): 16-bin Hue histogram + 8-bin Saturation/Value histograms + S/V moments.
    3. Color Opponent & Pathology Indices (14): ExG, ExR, NDGR, R-G, 2B-R-G opponent channels,
       plus necrosis, chlorosis, rust pustule, and powdery mildew ratios.
    4. Multi-Scale Texture & Laplacian Spot Density (10): Sobel gradient & Laplacian edge statistics
       (separating small spots like Septoria from large blotches like Late Blight) + center-patch focus.
    5. Spatial 4x4 Grid Moments (32): 4x4 grid green-to-red ratios and ExG means.
    """
    if img.mode != "RGB":
        img = img.convert("RGB")
    
    img_resized = img.resize(size, Image.Resampling.BILINEAR)
    arr = np.array(img_resized, dtype=np.float32) / 255.0

    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]

    # 1. RGB channel statistics + histograms (42 features)
    rgb_stats = [
        float(np.mean(r)), float(np.mean(g)), float(np.mean(b)),
        float(np.std(r)), float(np.std(g)), float(np.std(b)),
        float(np.percentile(r, 10)), float(np.percentile(g, 10)), float(np.percentile(b, 10)),
        float(np.percentile(r, 50)), float(np.percentile(g, 50)), float(np.percentile(b, 50)),
        float(np.percentile(r, 90)), float(np.percentile(g, 90)), float(np.percentile(b, 90)),
        float(np.percentile(r, 75) - np.percentile(r, 25)),
        float(np.percentile(g, 75) - np.percentile(g, 25)),
        float(np.percentile(b, 75) - np.percentile(b, 25))
    ]
    r_hist, _ = np.histogram(r, bins=8, range=(0.0, 1.0), density=True)
    g_hist, _ = np.histogram(g, bins=8, range=(0.0, 1.0), density=True)
    b_hist, _ = np.histogram(b, bins=8, range=(0.0, 1.0), density=True)

    # 2. HSV Color Space moments + histograms (38 features)
    hsv = np.array(img_resized.convert("HSV"), dtype=np.float32) / 255.0
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    h_hist, _ = np.histogram(h, bins=16, range=(0.0, 1.0), density=True)
    s_hist, _ = np.histogram(s, bins=8, range=(0.0, 1.0), density=True)
    v_hist, _ = np.histogram(v, bins=8, range=(0.0, 1.0), density=True)
    hsv_stats = [
        float(np.mean(s)), float(np.std(s)),
        float(np.mean(v)), float(np.std(v)),
        float(np.percentile(v, 10)), float(np.percentile(v, 90))
    ]

    # 3. Color Opponent & Agronomic Pathology Indices (14 features)
    exg = 2.0 * g - r - b
    exr = 1.4 * r - g
    ndgr = (g - r) / (g + r + 1e-5)
    rg_diff = r - g
    by_diff = 2.0 * b - r - g
    necrosis_ratio = float(np.mean((r > 0.25) & (g < 0.35) & (b < 0.25) & (r > g)))
    chlorosis_ratio = float(np.mean((r > 0.45) & (g > 0.45) & (b < 0.35)))
    rust_ratio = float(np.mean((r > 0.45) & (g > 0.20) & (g < 0.48) & (b < 0.25)))
    powdery_ratio = float(np.mean((r > 0.60) & (g > 0.60) & (b > 0.60) & (s < 0.25)))

    pathology_indices = [
        float(np.mean(exg)), float(np.std(exg)),
        float(np.mean(exr)), float(np.std(exr)),
        float(np.mean(ndgr)), float(np.std(ndgr)),
        float(np.mean(rg_diff)), float(np.std(rg_diff)),
        float(np.mean(by_diff)), float(np.std(by_diff)),
        necrosis_ratio, chlorosis_ratio, rust_ratio, powdery_ratio
    ]

    # 4. Multi-scale Gradients & Laplacian Spot Texture (10 features)
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    gx = np.abs(gray[:, 1:] - gray[:, :-1])
    gy = np.abs(gray[1:, :] - gray[:-1, :])
    grad_mag = np.sqrt(gx[:-1, :]**2 + gy[:, :-1]**2)
    lap = np.abs(4 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1] - gray[1:-1, :-2] - gray[1:-1, 2:])
    c_exg = float(np.mean(exg[32:96, 32:96]))
    c_grad = float(np.mean(grad_mag[32:95, 32:95]))
    grad_stats = [
        float(np.mean(grad_mag)), float(np.std(grad_mag)),
        float(np.percentile(grad_mag, 75)), float(np.percentile(grad_mag, 95)),
        float(np.mean(lap)), float(np.std(lap)), float(np.percentile(lap, 95)),
        float(np.var(gray)), c_exg, c_grad
    ]

    # 5. Spatial 4x4 Grid Moments (32 features)
    grid_size = 4
    h_step, w_step = size[0] // grid_size, size[1] // grid_size
    grid_feats = []
    for i in range(grid_size):
        for j in range(grid_size):
            cell_g = g[i*h_step:(i+1)*h_step, j*w_step:(j+1)*w_step]
            cell_r = r[i*h_step:(i+1)*h_step, j*w_step:(j+1)*w_step]
            cell_exg = exg[i*h_step:(i+1)*h_step, j*w_step:(j+1)*w_step]
            grid_feats.append(float(np.mean(cell_g) / (np.mean(cell_r) + 1e-5)))
            grid_feats.append(float(np.mean(cell_exg)))

    return np.concatenate([
        rgb_stats, r_hist, g_hist, b_hist,
        h_hist, s_hist, v_hist, hsv_stats,
        pathology_indices, grad_stats, grid_feats
    ]).astype(np.float32)

def _process_single_image(fpath: Path) -> Optional[np.ndarray]:
    try:
        with Image.open(fpath) as img:
            return extract_leaf_features(img)
    except Exception:
        return None

def load_data_split(split_dir: Path, classes: List[str], max_per_class: int = 250) -> Tuple[np.ndarray, np.ndarray]:
    """Load images and extract feature vectors for each class with thread pool acceleration."""
    X = []
    y = []
    print(f"[INFO] Scanning directory: {split_dir} (Max {max_per_class} samples/class)")

    with ThreadPoolExecutor(max_workers=8) as executor:
        for idx, cname in enumerate(classes):
            cfolder = split_dir / cname
            if not cfolder.exists():
                continue

            img_files = sorted(
                list(cfolder.glob("*.jpg")) +
                list(cfolder.glob("*.JPG")) +
                list(cfolder.glob("*.png"))
            )
            if max_per_class is not None:
                img_files = img_files[:max_per_class]

            features_list = list(executor.map(_process_single_image, img_files))
            for feat in features_list:
                if feat is not None and not np.isnan(feat).any():
                    X.append(feat)
                    y.append(idx)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)

def run_training(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    samples_per_class: int = 250,
    val_samples_per_class: int = 50,
    max_iter: int = 220,
    progress_callback = None
) -> Dict[str, Any]:
    train_dir = dataset_dir / "train"
    val_dir = dataset_dir / "valid"

    if not train_dir.exists():
        raise FileNotFoundError(f"Training folder not found at {train_dir}")

    # Discover all 38 classes
    classes = [d.name for d in train_dir.iterdir() if d.is_dir()]
    classes.sort()
    num_classes = len(classes)

    print("=" * 70)
    print("      🌱 HIGH-ACCURACY OFFLINE ENSEMBLE TRAINING")
    print("=" * 70)
    print(f"  Dataset Path:         {dataset_dir}")
    print(f"  Total Classes:        {num_classes}")
    print(f"  Train Samples/Class:  {samples_per_class} (Total: ~{samples_per_class * num_classes})")
    print(f"  Val Samples/Class:    {val_samples_per_class} (Total: ~{val_samples_per_class * num_classes})")
    print("=" * 70)

    # Save updated class names
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(CLASS_NAMES_PATH, "w", encoding="utf-8") as f:
        json.dump(classes, f, indent=2)
    print(f"[SUCCESS] Updated {CLASS_NAMES_PATH} with {num_classes} classes.")

    if progress_callback:
        progress_callback(0.15, "Extracting 136-dim features from training leaf images...")

    # Load Train Data
    print("\n[1/4] Extracting 136-dim agronomic features from training set...")
    t_start = time.time()
    X_train, y_train = load_data_split(train_dir, classes, max_per_class=samples_per_class)
    print(f"  -> Extracted {len(X_train)} training vectors (Shape: {X_train.shape}) in {time.time()-t_start:.1f}s")

    if progress_callback:
        progress_callback(0.45, "Extracting features from validation leaf images...")

    # Load Validation Data
    print("\n[2/4] Extracting 136-dim agronomic features from validation set...")
    t_val = time.time()
    X_val, y_val = load_data_split(val_dir, classes, max_per_class=val_samples_per_class)
    print(f"  -> Extracted {len(X_val)} validation vectors (Shape: {X_val.shape}) in {time.time()-t_val:.1f}s")

    if progress_callback:
        progress_callback(0.65, "Fitting Offline Voting Ensemble (RF + ExtraTrees + MLP)...")

    # Train Soft-Voting Ensemble Classifier
    n_estimators = max(150, min(max_iter, 250))
    print(f"\n[3/4] Training Offline Soft-Voting Ensemble (RF={n_estimators}, ET={n_estimators}, MLP=256x128)...")
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=30,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    et = ExtraTreesClassifier(
        n_estimators=n_estimators,
        max_depth=30,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    mlp = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(256, 128),
            max_iter=150,
            early_stopping=True,
            n_iter_no_change=10,
            random_state=42
        ))
    ])
    clf = VotingClassifier(
        estimators=[("rf", rf), ("et", et), ("mlp", mlp)],
        voting="soft",
        weights=[1.0, 1.0, 1.5]
    )

    t0 = time.time()
    clf.fit(X_train, y_train)
    train_time = time.time() - t0
    print(f"  -> Ensemble trained in {train_time:.2f} seconds.")

    if progress_callback:
        progress_callback(0.85, "Evaluating ensemble and computing validation metrics...")

    # Evaluate
    print("\n[4/4] Evaluating on Validation Dataset...")
    y_pred_val = clf.predict(X_val)
    val_acc = float(accuracy_score(y_val, y_pred_val))
    y_pred_train = clf.predict(X_train)
    train_acc = float(accuracy_score(y_train, y_pred_train))

    print(f"  • Training Accuracy:   {train_acc * 100:.2f}%")
    print(f"  • Validation Accuracy: {val_acc * 100:.2f}%")

    # Save Model Checkpoint
    checkpoint_data = {
        "model": clf,
        "classes": classes,
        "feature_version": "v3_rich136",
        "train_acc": train_acc,
        "val_acc": val_acc
    }
    joblib.dump(checkpoint_data, MODEL_PATH)
    print(f"[SUCCESS] Trained model checkpoint saved to: {MODEL_PATH}")

    # Generate Evaluation Charts & Reports
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    short_classes = [c.replace("___", " - ").replace("_", " ") for c in classes]

    # 1. Confusion Matrix
    cm = confusion_matrix(y_val, y_pred_val)
    plt.figure(figsize=(16, 14), dpi=300)
    sns.heatmap(cm, annot=False, cmap="YlGnBu", xticklabels=short_classes, yticklabels=short_classes)
    plt.title(f"Plant Leafs Dataset - 38 Class Confusion Matrix (Val Acc: {val_acc*100:.1f}%)", fontsize=14, fontweight="bold")
    plt.xlabel("Predicted Class", fontsize=11, fontweight="bold")
    plt.ylabel("Actual True Class", fontsize=11, fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    cm_file = RESULTS_DIR / "confusion_matrix.png"
    plt.savefig(cm_file, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  -> Generated {cm_file}")

    # 2. Feature Importance / Accuracy Metric Graph
    rf_est = clf.named_estimators_.get("rf") if hasattr(clf, "named_estimators_") else clf
    if hasattr(rf_est, "feature_importances_"):
        plt.figure(figsize=(12, 6), dpi=300)
        importances = rf_est.feature_importances_
        top_indices = np.argsort(importances)[::-1][:20]
        plt.bar(range(20), importances[top_indices], color="#059669")
        plt.title(f"Top 20 Agronomic Feature Importances (Val Accuracy: {val_acc*100:.1f}%)", fontsize=13, fontweight="bold")
        plt.xlabel("Feature Rank", fontsize=11)
        plt.ylabel("Gini Importance", fontsize=11)
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        loss_file = RESULTS_DIR / "accuracy_graph.png"
        plt.savefig(loss_file, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"  -> Generated {loss_file}")

    # 3. Classification Report
    report_text = classification_report(y_val, y_pred_val, target_names=short_classes, digits=4, zero_division=0)
    rep_file = RESULTS_DIR / "classification_report.txt"
    with open(rep_file, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("    PLANT LEAFS DATASET (38 CLASSES) - MODEL EVALUATION REPORT\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Total Validation Samples Evaluated: {len(y_val)}\n")
        f.write(f"Number of Disease & Healthy Classes: {num_classes}\n")
        f.write(f"Overall Validation Accuracy: {val_acc * 100:.2f}%\n")
        f.write(f"Training Accuracy: {train_acc * 100:.2f}%\n\n")
        f.write(report_text)
        f.write("\n" + "=" * 80 + "\n")
    print(f"  -> Generated {rep_file}")

    if progress_callback:
        progress_callback(1.0, f"Training complete! Accuracy: {val_acc*100:.1f}%")

    print("\n" + "=" * 70)
    print(f"🎉 TRAINING COMPLETE! Accuracy: {val_acc*100:.2f}% across {num_classes} classes.")
    print("=" * 70)
    return {
        "val_acc": val_acc,
        "train_acc": train_acc,
        "classes": classes,
        "num_classes": num_classes
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=250, help="Train samples per class")
    parser.add_argument("--val-samples", type=int, default=50, help="Validation samples per class")
    parser.add_argument("--trees", type=int, default=220, help="Number of trees in RF/ET")
    args = parser.parse_args()

    run_training(samples_per_class=args.samples, val_samples_per_class=args.val_samples, max_iter=args.trees)
