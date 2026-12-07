"""
Model Evaluation Routine for Test Dataset.
Evaluates accuracy, loss, and exports evaluation metrics.
"""

from pathlib import Path
from training.data_preprocessing import create_data_generators, DEFAULT_IMG_SIZE

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "plant_disease_model.keras"

def evaluate():
    try:
        import tensorflow as tf
    except ImportError:
        print("[ERROR] TensorFlow is required for evaluate_model.py")
        return

    if not MODEL_PATH.exists():
        print(f"[ERROR] Trained model file not found at {MODEL_PATH}")
        return

    model = tf.keras.models.load_model(str(MODEL_PATH))
    _, _, test_gen = create_data_generators(img_size=DEFAULT_IMG_SIZE)

    if test_gen is None:
        print("[ERROR] Test dataset folder is empty. Place test images in dataset/test/<class>/")
        return

    print("[INFO] Evaluating model on unseen test set...")
    results = model.evaluate(test_gen, verbose=1)
    metric_names = model.metrics_names
    for name, val in zip(metric_names, results):
        print(f"  • {name.upper()}: {val:.4f}")

if __name__ == "__main__":
    evaluate()
