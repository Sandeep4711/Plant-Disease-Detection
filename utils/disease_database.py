"""
Disease Knowledge Base and Agronomic Recommendation Utilities.
Provides structured information, symptoms, and organic/chemical treatments
for crop diseases across all 38 PlantVillage classes.
"""

import json
import re
from pathlib import Path
from typing import Dict, Any, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
DB_FILE = BASE_DIR / "database" / "disease_info.json"

_CACHE: Optional[Dict[str, Any]] = None
_NORM_MAP: Optional[Dict[str, Any]] = None

def _normalize_key(k: str) -> str:
    """Normalize class key for fuzzy/resilient matching."""
    return re.sub(r"[^a-zA-Z0-9]", "", str(k)).lower()

def load_disease_database() -> Dict[str, Any]:
    global _CACHE, _NORM_MAP
    if _CACHE is not None:
        return _CACHE
    
    if DB_FILE.exists():
        with open(DB_FILE, "r", encoding="utf-8") as f:
            _CACHE = json.load(f)
            _NORM_MAP = {_normalize_key(k): (k, dict(v)) for k, v in _CACHE.items()}
            return _CACHE
    return {}

def get_disease_details(class_name: str) -> Dict[str, Any]:
    """Retrieve detailed disease metadata for a given predicted class name."""
    db = load_disease_database()
    
    # 1. Direct match
    if class_name in db:
        data = dict(db[class_name])
        data["key"] = class_name
        return data

    # 2. Resilient normalized match (stripping punctuation, spaces, case)
    k_norm = _normalize_key(class_name)
    if _NORM_MAP and k_norm in _NORM_MAP:
        orig_key, data = _NORM_MAP[k_norm]
        data = dict(data)
        data["key"] = orig_key
        return data

    # 3. Substring matching
    if _NORM_MAP:
        for norm_key, (orig_key, data) in _NORM_MAP.items():
            if norm_key in k_norm or k_norm in norm_key:
                res = dict(data)
                res["key"] = orig_key
                return res

    # 4. Fallback parsing if novel unseen class
    parts = class_name.split("___")
    crop = parts[0].replace("_", " ")
    disease = parts[1].replace("_", " ") if len(parts) > 1 else "Unknown Condition"
    is_healthy = "healthy" in class_name.lower()

    return {
        "key": class_name,
        "crop": crop,
        "disease_name": disease,
        "pathogen": "Microbial Pathogen (Pending Lab Isolation)",
        "severity": "None" if is_healthy else "Moderate",
        "is_healthy": is_healthy,
        "symptoms": [
            "Foliage shows visual discoloration and atypical patterning." if not is_healthy
            else "Clean foliage without visible lesions."
        ],
        "causes": "Environmental stress or plant pathogen exposure.",
        "organic_treatment": [
            "Prune infected parts.",
            "Apply broad-spectrum organic bio-fungicide (Neem extract, Bacillus subtilis)."
        ] if not is_healthy else ["Routine plant nutrition and hydration."],
        "chemical_treatment": [
            "Consult local agricultural extension for recommended fungicides."
        ] if not is_healthy else ["None required."],
        "prevention": [
            "Practice crop rotation.",
            "Sterilize tools between handling plants.",
            "Avoid overhead leaf watering."
        ]
    }

def get_all_supported_diseases():
    """Return all supported classes grouped by crop."""
    db = load_disease_database()
    crops: Dict[str, list] = {}
    for key, info in db.items():
        crop = info.get("crop", "Other")
        crops.setdefault(crop, []).append({
            "key": key,
            "disease_name": info.get("disease_name", key),
            "is_healthy": info.get("is_healthy", False),
            "severity": info.get("severity", "Moderate")
        })
    return crops
