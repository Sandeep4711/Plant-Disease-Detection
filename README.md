# Plant-Disease-Detection
## 🌱 Plant Disease Detection System (AgriShield AI)

An automated, **100% offline-capable** agricultural web application and machine learning system built to detect diseases from plant leaf images across **38 crop & disease classes**, evaluate pathogen severity, speak diagnoses aloud in **4 languages**, and provide actionable organic and chemical treatment recommendations to farmers without requiring an internet connection.

---

## 📌 1. Problem Statement
Agriculture is one of the most important sectors for global food security, but farmers suffer major yield losses due to plant diseases. Identifying crop pathogens manually through leaf observation or waiting for agronomist consultations is slow, labor-intensive, and prone to misdiagnosis. Delayed action leads to uncontrolled pathogen spread and excessive chemical overuse.

---

## 💡 2. Proposed Solution
This system provides an end-to-end, offline-ready computer vision solution:
- Takes high-resolution leaf photos as input via file upload, mobile camera, or preloaded test samples.
- Preprocesses images (resizing, pixel normalization to `[0, 1]`, color space contrast enhancement) and extracts a **136-dimensional multi-space agronomic feature vector**.
- Evaluates leaf images using an **Offline Agronomic Soft-Voting Ensemble** (`RandomForestClassifier` + `ExtraTreesClassifier` + `StandardScaler` + `MLPClassifier`) trained on the 38-class Plant Leafs dataset (`92.74%` validation accuracy across 1,900 validation images) with **temperature-scaled confidence calibration ($T = 0.45$)**.
- Also supports optional Keras CNN checkpoints (`model/plant_disease_model.keras`) and a zero-dependency agronomic feature fallback.
- Displays disease diagnostics, calibrated confidence metrics, exact pathogen details, organic remedies, chemical fungicides, and downloadable treatment plans across **all 38 classes**.
- Speaks the diagnosis and remedies aloud in **English, Telugu (తెలుగు), Hindi (हिंदी), and Tamil (தமிழ்)** with offline OS voice support.

---

## 📂 Project Directory Structure

```
plant disease detection/
│
├── app.py                             # Main Streamlit web application entrypoint
├── run.py                             # One-click launch runner script
├── requirements.txt                   # Project dependencies
├── README.md                          # Project documentation
│
├── model/
│   ├── plant_leafs_classifier.joblib  # Trained 38-class Offline Voting Ensemble
│   ├── plant_disease_model.keras      # Optional Keras CNN model weights
│   └── class_names.json               # 38 crop and disease class mappings
│
├── dataset/
│   ├── train/                         # Local training images by class
│   ├── validation/                    # Local validation images by class
│   └── test/                          # Local test evaluation images by class
│
├── training/
│   ├── train_on_plant_leafs.py        # 38-class Offline Ensemble training pipeline (D:\plant leafs)
│   ├── train_model.py                 # CNN training script with Adam & callbacks
│   ├── data_preprocessing.py          # Data augmentation & generator pipeline
│   ├── evaluate_model.py              # Test dataset evaluation script
│   └── save_model.py                  # Model export to Keras, TFLite & ONNX
│
├── evaluation/
│   ├── metrics.py                     # Accuracy, Precision, Recall, F1 calculations
│   ├── confusion_matrix.py            # Confusion matrix generator & heatmap
│   ├── classification_report.py       # Scikit-learn classification report
│   ├── generate_evaluation_artifacts.py # Generates performance graphs
│   └── evaluation_results/
│       ├── confusion_matrix.png       # 300 DPI high-res 38-class confusion matrix
│       ├── accuracy_graph.png         # Top 20 agronomic feature importances
│       └── classification_report.txt  # Full precision/recall/F1 text report
│
├── prediction/
│   ├── predict.py                     # Offline ensemble + calibrated inference pipeline
│   └── image_preprocessing.py         # Resizing, normalization, visual stages
│
├── pages/
│   ├── 1_Home.py                      # Problem statement, solution & pipeline
│   ├── 2_Disease_Detection.py         # Interactive detection, voice & diagnosis page
│   ├── 3_Model_Performance.py         # Performance graphs, confusion matrix
│   ├── 4_About_Project.py             # Farmer field guide & pathology table
│   └── 5_Model_Training.py            # Interactive Model Training & Dataset Studio
│
├── assets/
│   ├── style.css                      # Offline-ready responsive stylesheet (system fonts)
│   └── sample_images/                 # Preloaded leaf samples for 1-click test
│
├── database/
│   ├── db.py                          # SQLite prediction history & user auth logger
│   ├── disease_info.json              # Curated 38-class agronomic remedies database
│   └── history.sqlite                 # Persistent local diagnostic & user records
│
├── utils/
│   ├── auth.py                        # Local SQLite authentication & session guard
│   ├── translations.py                # 4-language UI & disease translations (EN/TE/HI/TA)
│   ├── voice_assistant.py             # Multilingual Web Speech API voice assistant
│   ├── helpers.py                     # Formatting, report generation
│   └── disease_database.py            # Resilient 38-class disease knowledge retrieval
│
└── tests/
    ├── test_auth.py                   # Authentication & session tests
    ├── test_prediction.py             # Prediction & 38-class database tests
    ├── test_preprocessing.py          # Image pipeline tests
    ├── test_translations.py           # Multilingual UI translation tests
    └── test_voice_assistant.py        # Multilingual voice script tests
```

---

## 🚀 How to Launch the Web Interface (Works 100% Offline)

### Option A: Offline Streamlit Launch (Recommended)
```powershell
python -m streamlit run app.py --browser.gatherUsageStats false
```

### Option B: Using the Runner Script
```powershell
python run.py
```

The web application will open automatically in your browser at:
👉 **`http://localhost:8501`**

### Trained Model Download
The 418 MB ensemble model (`model/plant_leafs_classifier.joblib`) is stored with Git LFS. Install Git LFS and run `git lfs install` before cloning this repository so Git downloads the model. If you already cloned without Git LFS, run `git lfs pull` from the project directory.

### 📴 Offline Mode & Voice Setup
All model inference, login authentication, SQLite history, UI styling, and the 38-class disease knowledge base run **100% locally** with zero external internet requests.
- **Voice Assistant Offline Speech:** When offline, the Voice Assistant automatically prioritizes built-in local OS voices (`localService`). English works out of the box on Windows; to speak **Telugu, Hindi, or Tamil** without internet, install their Windows **Text-to-speech** language packs once via **Windows Settings → Time & language → Language & region**.

---

## 🔐 User Authentication & Login Portal

The application includes an authenticated local login system backed by SQLite to safeguard farmer records and diagnostic tools:
- **Sign In Tab:** Enter your username and password, or use the 1-click **Quick-Fill Demo Account** buttons.
- **Register Tab:** Create a new personal account (Full Name, Username, Email, Password, Role).
- **Session Protection:** All diagnosis, model training, and performance metrics are protected until logged in.
- **User Profile & Logout:** The left sidebar displays the active user's name, role badge, and a **Logout** button.

### ⚡ Pre-Configured Demo Accounts:
| Role | Username | Password |
| :--- | :--- | :--- |
| **Farmer (Default)** | `farmer` | `farmer123` |
| **System Admin** | `admin` | `admin123` |
| **Local Farmer** | `ramu` | `ramu123` |

---

## 🌐 Web Interface Walkthrough

1. **🌿 Main Dashboard (`app.py` & `1_Home.py`):**
   - High-level KPIs, 7-step pipeline walkthrough, and expandable crop disease taxonomy catalog.
   - Dedicated top language selector bar to switch the entire interface between **English**, **తెలుగు (Telugu)**, **हिंदी (Hindi)**, and **தமிழ் (Tamil)**.

2. **🔬 Disease Detection Portal (`2_Disease_Detection.py`):**
   - **Upload Mode:** Drag-and-drop any leaf photo (`.jpg`, `.jpeg`, `.png`).
   - **Camera Mode:** Take a live photo directly from your device camera.
   - **Sample Gallery:** 1-click testing with preloaded leaves.
   - **🎙️ Multilingual Voice Assistant:** Dedicated buttons to speak the predicted diagnosis, pathogen, severity, and immediate remedies aloud in **Telugu (తెలుగు)**, **Hindi (हिंदी)**, **Tamil (தமிழ்)**, and **English** with real-time waveform animation.
   - **Preprocessing Stage Inspector:** View original, resized (224×224), edge detection, and green vegetation index mask.
   - **Diagnosis & Confidence:** Primary prediction with calibrated confidence progress gauge and top 3 candidate alternatives.
   - **Treatment Protocols:** Dedicated tabs for Organic solutions, Chemical remedies, and Cultural prevention across all 38 classes.
   - **Downloadable Advice:** Download a printable `.txt` agronomic treatment plan.
   - **Diagnostic History:** Automatically logs past diagnoses to local SQLite with timestamp and severity.

3. **📈 Model Performance (`3_Model_Performance.py`):**
   - 38-class Confusion Matrix heatmap, top 20 agronomic feature importances graph, and full classification report (`92.74%` validation accuracy across 1,900 validation images).

4. **📖 About & Field Guide (`4_About_Project.py`):**
   - Field photography best practices for farmers, differential diagnosis reference table, and technology stack breakdown.

5. **⚙️ Model Training Studio (`5_Model_Training.py`):**
   - Retrain or fine-tune the 38-class offline model directly from the web UI or CLI (`python training/train_on_plant_leafs.py`).

---

## 🧠 Offline Model Architecture & Feature Engineering

### 1. 136-Dimensional Multi-Space Agronomic Features
- **RGB Moments & Histograms (42):** Channel means, standard deviations, 10th/50th/90th percentiles, IQR, and 8-bin R/G/B histograms.
- **HSV Color Distribution (38):** 16-bin Hue histogram + 8-bin Saturation & Value histograms + S/V moments to detect chlorosis yellowing, rust orange, and powdery white patches.
- **Color Opponent & Pathology Indices (14):** Excess Green (`ExG`), Excess Red (`ExR`), Normalized Difference Green-Red (`NDGR`), `R - G`, `2B - R - G`, necrosis ratio, chlorosis ratio, rust ratio, and powdery mildew ratio.
- **Multi-Scale Texture & Laplacian Spot Density (10):** Sobel gradient magnitude and Laplacian spot-edge statistics (separating small lesions like Septoria from large blotches like Late Blight) plus center-patch focus.
- **Spatial 4×4 Grid Moments (32):** Grid-level green-to-red ratios and `ExG` means.

### 2. Offline Soft-Voting Ensemble & Calibration
- **Ensemble Members:** `RandomForestClassifier` (220 trees, balanced) + `ExtraTreesClassifier` (220 trees, balanced) + `Pipeline(StandardScaler, MLPClassifier(256, 128))` with soft voting (`weights=[1.0, 1.0, 1.5]`).
- **Probability Calibration:** Temperature scaling ($T = 0.45$) prevents 38-class probability dilution and produces crisp confidence scores (**93%–100%** on clear matches).
- **Retraining from Terminal:**
  ```powershell
  python training/train_on_plant_leafs.py --samples 250 --val-samples 50 --trees 220
  ```

---

## 🧪 Running Unit Tests

Run the full test suite using pytest:
```powershell
python -m pytest tests/ -v
```
All **16 unit tests** verify authentication, image preprocessing, database persistence, 38-class knowledge retrieval, multilingual UI translations, voice assistant scripts, and offline ensemble prediction logic.
