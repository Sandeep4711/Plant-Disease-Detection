"""
Data Preprocessing and Augmentation Pipeline for CNN Model Training.
Prepares train, validation, and test data generators with image augmentation.
"""

from pathlib import Path
from typing import Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "validation"
TEST_DIR = DATASET_DIR / "test"

DEFAULT_IMG_SIZE = (224, 224)
DEFAULT_BATCH_SIZE = 32

def create_data_generators(
    img_size: Tuple[int, int] = DEFAULT_IMG_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    train_dir: Path = TRAIN_DIR,
    val_dir: Path = VAL_DIR,
    test_dir: Path = TEST_DIR
):
    """
    Creates ImageDataGenerators for training, validation, and testing.
    Applies data augmentation to the training set to prevent overfitting.
    """
    try:
        from tensorflow.keras.preprocessing.image import ImageDataGenerator
    except ImportError:
        raise ImportError(
            "TensorFlow is required for ImageDataGenerator. "
            "Please ensure tensorflow is installed in your training environment."
        )

    # Training generator with robust data augmentation
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=25,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.15,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest"
    )

    # Validation and test generators with only rescaling
    val_datagen = ImageDataGenerator(rescale=1.0 / 255.0)
    test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    train_generator = None
    if train_dir.exists() and any(train_dir.iterdir()):
        train_generator = train_datagen.flow_from_directory(
            str(train_dir),
            target_size=img_size,
            batch_size=batch_size,
            class_mode="categorical",
            shuffle=True
        )

    val_generator = None
    if val_dir.exists() and any(val_dir.iterdir()):
        val_generator = val_datagen.flow_from_directory(
            str(val_dir),
            target_size=img_size,
            batch_size=batch_size,
            class_mode="categorical",
            shuffle=False
        )

    test_generator = None
    if test_dir.exists() and any(test_dir.iterdir()):
        test_generator = test_datagen.flow_from_directory(
            str(test_dir),
            target_size=img_size,
            batch_size=batch_size,
            class_mode="categorical",
            shuffle=False
        )

    return train_generator, val_generator, test_generator
