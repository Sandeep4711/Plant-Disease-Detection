"""
CNN Architecture Definition and Training Pipeline.
Trains a Deep Convolutional Neural Network for Plant Leaf Disease Classification.
"""

import os
import json
from pathlib import Path
from training.data_preprocessing import create_data_generators, DEFAULT_IMG_SIZE, DEFAULT_BATCH_SIZE

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "plant_disease_model.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"

def build_cnn_model(input_shape=(224, 224, 3), num_classes=23):
    """
    Builds a high-accuracy Convolutional Neural Network (CNN) architecture:
    4 Convolutional blocks with Batch Normalization, Max Pooling, and Dropout.
    """
    import tensorflow as tf
    from tensorflow.keras import layers, models

    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), padding="same", input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),

        # Block 2
        layers.Conv2D(64, (3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),

        # Block 3
        layers.Conv2D(128, (3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),

        # Block 4
        layers.Conv2D(256, (3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),

        # Classification Head
        layers.GlobalAveragePooling2D(),
        layers.Dense(512),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.Precision(name="precision"), tf.keras.metrics.Recall(name="recall")]
    )

    return model

def train(epochs=25, batch_size=DEFAULT_BATCH_SIZE, img_size=DEFAULT_IMG_SIZE):
    import tensorflow as tf

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    train_gen, val_gen, _ = create_data_generators(img_size=img_size, batch_size=batch_size)

    if train_gen is None or val_gen is None:
        print("[ERROR] Training or validation dataset folders are empty.")
        print("Please place images inside dataset/train/<class_name>/ and dataset/validation/<class_name>/.")
        return None

    # Save class names mapping
    class_indices = train_gen.class_indices
    class_names = [k for k, v in sorted(class_indices.items(), key=lambda item: item[1])]
    with open(CLASS_NAMES_PATH, "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)
    print(f"[INFO] Saved {len(class_names)} classes to {CLASS_NAMES_PATH}")

    model = build_cnn_model(input_shape=(img_size[0], img_size[1], 3), num_classes=len(class_names))
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=3,
            min_lr=1e-6,
            verbose=1
        )
    ]

    print("[INFO] Starting Model Training...")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        callbacks=callbacks
    )

    print(f"[SUCCESS] Best model checkpoint saved to {MODEL_PATH}")
    return history

if __name__ == "__main__":
    train()
