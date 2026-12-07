"""
Model Export and Serialization Utilities.
Saves and exports trained models to Keras, TFLite, and ONNX formats.
"""

from pathlib import Path
import json

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "plant_disease_model.keras"

def save_keras_model(model, filepath=MODEL_PATH):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(str(filepath))
    print(f"[SUCCESS] Model saved to {filepath}")

def export_to_tflite(model, output_path=None):
    """Export trained model to TensorFlow Lite for low-latency offline mobile inference."""
    try:
        import tensorflow as tf
    except ImportError:
        print("[ERROR] TensorFlow required for TFLite conversion.")
        return

    if output_path is None:
        output_path = MODEL_DIR / "plant_disease_model.tflite"

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()

    with open(output_path, "wb") as f:
        f.write(tflite_model)
    print(f"[SUCCESS] TFLite model exported to {output_path}")

if __name__ == "__main__":
    print("[INFO] Save model module ready.")
