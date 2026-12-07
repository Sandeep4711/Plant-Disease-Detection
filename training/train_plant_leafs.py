r"""
Deep Learning Training Pipeline for the Plant Leafs Dataset (D:\plant leafs).
Trains on the 38-class New Plant Diseases Dataset (70,295 train images + 17,572 validation images).
Supports GPU (CUDA) and CPU, fast prototyping mode, and full-scale training.
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from typing import Tuple, List, Dict

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = Path(r"D:\plant leafs\New Plant Diseases Dataset(Augmented)\New Plant Diseases Dataset(Augmented)")
TRAIN_DIR = DEFAULT_DATASET_DIR / "train"
VAL_DIR = DEFAULT_DATASET_DIR / "valid"

MODEL_DIR = BASE_DIR / "model"
MODEL_PTH_PATH = MODEL_DIR / "plant_disease_model.pth"
MODEL_KERAS_PATH = MODEL_DIR / "plant_disease_model.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"

def scan_classes(train_dir: Path) -> List[str]:
    """Scan and return sorted directory names representing class labels."""
    if not train_dir.exists():
        raise FileNotFoundError(f"Training directory not found at: {train_dir}")
    classes = [d.name for d in train_dir.iterdir() if d.is_dir()]
    classes.sort()
    return classes

def get_device():
    import torch
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[INFO] Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("[INFO] Using CPU (No CUDA GPU detected or running in CPU mode)")
    return device

def build_model(num_classes: int):
    """
    Builds a deep Convolutional Neural Network architecture with:
    4 Conv blocks, Batch Normalization, Dropout, and Adaptive Pooling.
    """
    import torch
    import torch.nn as nn

    class PlantCNN(nn.Module):
        def __init__(self, num_classes):
            super().__init__()
            self.features = nn.Sequential(
                # Block 1
                nn.Conv2d(3, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),

                # Block 2
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),

                # Block 3
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),

                # Block 4
                nn.Conv2d(128, 256, kernel_size=3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),

                nn.AdaptiveAvgPool2d((4, 4))
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(256 * 4 * 4, 512),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5),
                nn.Linear(512, num_classes)
            )

        def forward(self, x):
            x = self.features(x)
            x = self.classifier(x)
            return x

    return PlantCNN(num_classes)

def train_model(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    epochs: int = 5,
    batch_size: int = 64,
    learning_rate: float = 0.001,
    max_samples_per_class: int = None,
    progress_callback = None
):
    """
    Train model on dataset_dir.
    If max_samples_per_class is set, uses a subset for rapid training/prototyping.
    """
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torchvision import datasets, transforms
    from torch.utils.data import DataLoader, Subset

    train_path = dataset_dir / "train"
    val_path = dataset_dir / "valid"

    if not train_path.exists():
        print(f"[ERROR] Train path {train_path} does not exist.")
        return None

    # Step 1: Scan and save classes
    classes = scan_classes(train_path)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(CLASS_NAMES_PATH, "w", encoding="utf-8") as f:
        json.dump(classes, f, indent=2)
    print(f"[SUCCESS] Discovered and saved {len(classes)} classes to {CLASS_NAMES_PATH}")

    # Step 2: Data Transforms
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Step 3: Datasets
    full_train_dataset = datasets.ImageFolder(str(train_path), transform=train_transform)
    full_val_dataset = datasets.ImageFolder(str(val_path), transform=val_transform)

    # Subsetting if requested
    if max_samples_per_class is not None:
        print(f"[INFO] Fast Mode: Selecting up to {max_samples_per_class} images per class...")
        class_indices = {}
        for idx, (_, label) in enumerate(full_train_dataset.samples):
            class_indices.setdefault(label, []).append(idx)
        train_indices = []
        for label, idxs in class_indices.items():
            train_indices.extend(idxs[:max_samples_per_class])
        train_dataset = Subset(full_train_dataset, train_indices)

        val_class_indices = {}
        for idx, (_, label) in enumerate(full_val_dataset.samples):
            val_class_indices.setdefault(label, []).append(idx)
        val_indices = []
        val_limit = max(5, max_samples_per_class // 4)
        for label, idxs in val_class_indices.items():
            val_indices.extend(idxs[:val_limit])
        val_dataset = Subset(full_val_dataset, val_indices)
    else:
        train_dataset = full_train_dataset
        val_dataset = full_val_dataset

    print(f"[INFO] Training Samples: {len(train_dataset)}, Validation Samples: {len(val_dataset)}")

    # Step 4: Dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    device = get_device()
    model = build_model(len(classes)).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

    best_val_acc = 0.0
    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": []
    }

    print("\n" + "=" * 60)
    print("      🌱 COMMENCING MODEL TRAINING ON PLANT LEAFS DATASET")
    print("=" * 60)

    for epoch in range(1, epochs + 1):
        start_time = time.time()
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct_train += (preds == labels).sum().item()
            total_train += labels.size(0)

            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(train_loader):
                batch_acc = (correct_train / total_train) * 100
                print(f"Epoch [{epoch}/{epochs}] Batch [{batch_idx+1}/{len(train_loader)}] Loss: {loss.item():.4f} Acc: {batch_acc:.2f}%", end="\r")

        epoch_train_loss = running_loss / total_train
        epoch_train_acc = correct_train / total_train

        # Validation phase
        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                correct_val += (preds == labels).sum().item()
                total_val += labels.size(0)

        epoch_val_loss = val_loss / total_val
        epoch_val_acc = correct_val / total_val
        scheduler.step(epoch_val_loss)

        elapsed = time.time() - start_time
        print(f"\nEpoch [{epoch}/{epochs}] in {elapsed:.1f}s | "
              f"Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc*100:.2f}% | "
              f"Val Loss: {epoch_val_loss:.4f} Acc: {epoch_val_acc*100:.2f}%")

        history["train_loss"].append(epoch_train_loss)
        history["train_acc"].append(epoch_train_acc)
        history["val_loss"].append(epoch_val_loss)
        history["val_acc"].append(epoch_val_acc)

        if progress_callback:
            progress_callback(epoch, epochs, epoch_train_loss, epoch_train_acc, epoch_val_loss, epoch_val_acc)

        # Checkpoint best model
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save(model.state_dict(), str(MODEL_PTH_PATH))
            print(f"  --> Saved new best model checkpoint to {MODEL_PTH_PATH} (Val Acc: {best_val_acc*100:.2f}%)")

    print("\n" + "=" * 60)
    print(f"[SUCCESS] Training completed! Best Validation Accuracy: {best_val_acc*100:.2f}%")
    print(f"Model saved to: {MODEL_PTH_PATH}")
    print("=" * 60)

    return history

def main():
    parser = argparse.ArgumentParser(description="Train CNN on Plant Leafs Dataset")
    parser.add_argument("--dataset-dir", type=str, default=str(DEFAULT_DATASET_DIR), help="Path to dataset root")
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs to train")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--fast", action="store_true", help="Fast training prototype mode using sample subset")
    parser.add_argument("--samples-per-class", type=int, default=None, help="Max images per class for fast training")
    args = parser.parse_args()

    samples_limit = args.samples_per_class
    if args.fast and samples_limit is None:
        samples_limit = 50

    train_model(
        dataset_dir=Path(args.dataset_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_samples_per_class=samples_limit
    )

if __name__ == "__main__":
    main()
