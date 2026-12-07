"""
Generates a lightweight starter training dataset in dataset/train and dataset/validation
for testing the model training pipeline without needing to manually download gigabytes.
"""

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "validation"
TEST_DIR = DATASET_DIR / "test"

DEMO_CLASSES = [
    "Tomato___healthy",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Potato___Late_blight",
    "Corn_(maize)___Common_rust"
]

def generate_synthetic_leaf(class_name: str, seed: int):
    np.random.seed(seed)
    img = Image.new("RGB", (224, 224), (240, 240, 240))
    draw = ImageDraw.Draw(img)

    base_color = (55, 145, 45)
    if "healthy" in class_name:
        base_color = (45, 160, 40)
    elif "rust" in class_name:
        base_color = (75, 135, 45)
    elif "late" in class_name:
        base_color = (55, 110, 45)

    # Leaf shape
    draw.ellipse([30, 20, 194, 204], fill=base_color, outline=(30, 90, 25))
    draw.line([(112, 20), (112, 204)], fill=(80, 170, 60), width=2)

    # Class-specific symptoms
    if "Early_blight" in class_name:
        for _ in range(np.random.randint(2, 5)):
            cx = np.random.randint(60, 160)
            cy = np.random.randint(60, 160)
            r = np.random.randint(12, 25)
            draw.ellipse([cx - r - 4, cy - r - 4, cx + r + 4, cy + r + 4], fill=(180, 170, 40))
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(85, 50, 25))
            draw.ellipse([cx - r + 4, cy - r + 4, cx + r - 4, cy + r - 4], fill=(115, 70, 35))
    elif "Late_blight" in class_name:
        for _ in range(np.random.randint(2, 4)):
            cx = np.random.randint(60, 160)
            cy = np.random.randint(60, 160)
            r = np.random.randint(18, 35)
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(50, 45, 40))
    elif "Common_rust" in class_name:
        for _ in range(np.random.randint(20, 40)):
            rx = np.random.randint(50, 170)
            ry = np.random.randint(40, 180)
            draw.ellipse([rx, ry, rx + 5, ry + 7], fill=(190, 85, 20))

    return img.filter(ImageFilter.SMOOTH)

def populate_demo_dataset(samples_per_class=12):
    for split_dir, count in [(TRAIN_DIR, samples_per_class), (VAL_DIR, max(3, samples_per_class // 3)), (TEST_DIR, max(3, samples_per_class // 3))]:
        split_dir.mkdir(parents=True, exist_ok=True)
        for idx, cname in enumerate(DEMO_CLASSES):
            class_folder = split_dir / cname
            class_folder.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                img = generate_synthetic_leaf(cname, seed=idx * 1000 + i)
                img.save(class_folder / f"sample_{i+1:03d}.jpg", quality=90)
    print(f"[SUCCESS] Demo dataset created in {DATASET_DIR}")

if __name__ == "__main__":
    populate_demo_dataset()
