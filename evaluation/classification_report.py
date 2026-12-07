"""
Detailed Classification Report Generator (Precision, Recall, F1 per class).
"""

from pathlib import Path
from typing import List, Optional
from sklearn.metrics import classification_report

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "evaluation" / "evaluation_results"

def generate_and_save_classification_report(
    y_true: List[int],
    y_pred: List[int],
    class_names: List[str],
    output_path: Optional[Path] = None
) -> str:
    """Computes sklearn classification report and persists to text file."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        output_path = RESULTS_DIR / "classification_report.txt"

    short_names = [c.replace("___", " - ").replace("_", " ") for c in class_names]

    report = classification_report(
        y_true,
        y_pred,
        target_names=short_names,
        digits=4,
        zero_division=0
    )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("=" * 75 + "\n")
        f.write("     PLANT DISEASE CNN CLASSIFICATION PERFORMANCE REPORT\n")
        f.write("=" * 75 + "\n\n")
        f.write(report)
        f.write("\n" + "=" * 75 + "\n")

    print(f"[SUCCESS] Classification report written to {output_path}")
    return report
