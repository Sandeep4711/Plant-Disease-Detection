"""
Confusion Matrix Generation and Visualization.
"""

from pathlib import Path
from typing import List, Optional
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "evaluation" / "evaluation_results"

def plot_and_save_confusion_matrix(
    y_true: List[int],
    y_pred: List[int],
    class_names: List[str],
    output_path: Optional[Path] = None,
    figsize=(14, 12)
) -> Path:
    """Generate and save an aesthetically styled confusion matrix heatmap."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        output_path = RESULTS_DIR / "confusion_matrix.png"

    cm = confusion_matrix(y_true, y_pred)
    
    # Format labels for clean display
    short_names = [c.replace("___", " - ").replace("_", " ") for c in class_names]

    plt.figure(figsize=figsize, dpi=300)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=short_names,
        yticklabels=short_names,
        cbar_kws={"label": "Sample Count"}
    )
    plt.title("CNN Model Confusion Matrix - Plant Leaf Disease Detection", fontsize=15, pad=15, fontweight="bold", color="#1f2937")
    plt.xlabel("Predicted Class", fontsize=12, labelpad=10, fontweight="bold")
    plt.ylabel("Ground Truth Class", fontsize=12, labelpad=10, fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[SUCCESS] Confusion matrix saved to {output_path}")
    return output_path
