"""
One-click runner script for the Plant Disease Detection Web Application.
Usage:
    python run.py
"""

import sys
import subprocess
from pathlib import Path

def main():
    base_dir = Path(__file__).resolve().parent
    app_file = base_dir / "app.py"

    print("=" * 65)
    print("      🌱 STARTING PLANT DISEASE DETECTION WEB INTERFACE 🌱")
    print("=" * 65)
    print(f"  Entrypoint:  {app_file}")
    print("  Framework:   Streamlit")
    print("  Status:      Launching local server on http://localhost:8501")
    print("=" * 65)

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_file),
        "--server.headless=false",
        "--theme.base=light",
        "--theme.primaryColor=#059669",
        "--theme.secondaryBackgroundColor=#f0fdf4"
    ]

    try:
        subprocess.run(cmd)
    except KeyboardInterrupt:
        print("\n[INFO] Web application stopped gracefully.")

if __name__ == "__main__":
    main()
