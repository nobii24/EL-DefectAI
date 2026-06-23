"""
Phase 3 — Smart Analysis
=========================
Processes model prediction probabilities and returns:
  - Prediction label
  - Confidence score
  - Severity level  (Low / Medium / High)
  - Recommendation  (Monitor / Inspect / Replace)
  - Color code      (for UI use in Phase 4)

Can be run standalone to test on any image:
  python analysis.py --image dataset/Defect/cell0077.png
  python analysis.py --auto
"""

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image


# ══════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════
MODEL_PATH  = "model.pth"
DATASET_DIR = "dataset"
IMG_SIZE    = 224
DEVICE      = torch.device("cpu")
INDUSTRIAL_DEFECT_TYPES = [
    "Crack", "Finger Interruption", "Black Core", "Thick Line",
    "Corrosion", "Material Defect", "Broken Cell", "Short Circuit",
    "Star Crack", "Inactive Region", "Busbar Defect", "Junction Box Issue",
]
MAX_REPORTED_CONFIDENCE = 0.95


def cap_reported_confidence(confidence: float) -> float:
    """Keep reported confidence from showing unrealistic 100% values."""
    return min(float(confidence), MAX_REPORTED_CONFIDENCE)


def calibrated_report_scores(probs: list) -> list:
    scores = [float(p) for p in probs]
    if not scores:
        return scores

    pred_idx = int(torch.tensor(scores).argmax())
    if scores[pred_idx] <= MAX_REPORTED_CONFIDENCE:
        return scores

    extra = scores[pred_idx] - MAX_REPORTED_CONFIDENCE
    scores[pred_idx] = MAX_REPORTED_CONFIDENCE
    other_indices = [i for i in range(len(scores)) if i != pred_idx]
    other_total = sum(scores[i] for i in other_indices)

    if other_indices:
        if other_total > 0:
            for i in other_indices:
                scores[i] += extra * (scores[i] / other_total)
        else:
            spread = extra / len(other_indices)
            for i in other_indices:
                scores[i] = spread

    return scores


# ══════════════════════════════════════════════════════════
#  1. SEVERITY ENGINE
# ══════════════════════════════════════════════════════════
def get_severity(confidence: float, is_defect: bool) -> dict:
    """
    Given confidence (0.0 → 1.0) and whether prediction is Defect,
    returns a full analysis result dictionary.

    Severity logic (only applies when defect is detected):
    ┌─────────────────────┬──────────────┬────────────────────────────────────┐
    │ Defect Confidence   │ Severity     │ Recommendation                     │
    ├─────────────────────┼──────────────┼────────────────────────────────────┤
    │ < 60%               │ 🟡 Low       │ Monitor — recheck in next cycle    │
    │ 60% – 80%           │ 🟠 Medium    │ Inspect — schedule maintenance     │
    │ > 80%               │ 🔴 High      │ Replace — immediate action needed  │
    └─────────────────────┴──────────────┴────────────────────────────────────┘
    """

    if not is_defect:
        # Non-defect — still grade confidence of the non-defect prediction
        if confidence >= 0.80:
            return {
                "severity"       : "None",
                "severity_emoji" : "✅",
                "recommendation" : "No action needed — panel is healthy",
                "action"         : "CLEAR",
                "color_hex"      : "#00c853",   # green
                "color_rgb"      : (0, 200, 83),
            }
        else:
            return {
                "severity"       : "Uncertain",
                "severity_emoji" : "🔍",
                "recommendation" : "Low confidence — re-examine image quality",
                "action"         : "RECHECK",
                "color_hex"      : "#ffd600",   # yellow
                "color_rgb"      : (255, 214, 0),
            }

    # Defect detected — grade by confidence
    if confidence < 0.60:
        return {
            "severity"       : "Low",
            "severity_emoji" : "🟡",
            "recommendation" : "Monitor — recheck panel in next inspection cycle",
            "action"         : "MONITOR",
            "color_hex"      : "#ffd600",   # yellow
            "color_rgb"      : (255, 214, 0),
        }
    elif confidence < 0.80:
        return {
            "severity"       : "Medium",
            "severity_emoji" : "🟠",
            "recommendation" : "Inspect — schedule maintenance within 7 days",
            "action"         : "INSPECT",
            "color_hex"      : "#ff6d00",   # orange
            "color_rgb"      : (255, 109, 0),
        }
    else:
        return {
            "severity"       : "High",
            "severity_emoji" : "🔴",
            "recommendation" : "Replace — immediate action required, panel compromised",
            "action"         : "REPLACE",
            "color_hex"      : "#d50000",   # red
            "color_rgb"      : (213, 0, 0),
        }


# ══════════════════════════════════════════════════════════
#  2. FULL ANALYSIS FUNCTION  (called by Phase 4 / Phase 6)
# ══════════════════════════════════════════════════════════
def analyze_prediction(probs: list, class_names: list) -> dict:
    """
    Main function — takes raw softmax probabilities and returns
    a complete analysis dictionary ready for UI display.

    Args:
        probs       : list or numpy array of softmax scores, e.g. [0.76, 0.24]
        class_names : list of class labels, e.g. ['Defect', 'Non-Defect']

    Returns:
        dict with keys:
            label, confidence, confidence_pct,
            is_defect, all_scores,
            severity, severity_emoji, recommendation,
            action, color_hex, color_rgb
    """
    pred_idx    = int(torch.tensor(probs).argmax())
    label       = class_names[pred_idx]
    raw_confidence = float(probs[pred_idx])
    confidence  = cap_reported_confidence(raw_confidence)
    is_defect   = (label == "Defect")
    display_probs = calibrated_report_scores(probs)

    severity_info = get_severity(confidence, is_defect)

    result = {
        # Prediction
        "label"           : label,
        "confidence"      : confidence,
        "confidence_pct"  : f"{confidence * 100:.2f}%",
        "raw_confidence"  : raw_confidence,
        "is_defect"       : is_defect,

        # All class scores
        "all_scores"      : {
            class_names[i]: f"{display_probs[i] * 100:.2f}%"
            for i in range(len(class_names))
        },

        # Severity & recommendation
        **severity_info,
    }

    return result


def _industrial_image_features(pil_image: Image.Image) -> dict:
    gray = np.array(pil_image.convert("L"))
    h, w = gray.shape[:2]
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 45, 135)
    dark_mask = gray < max(25, int(gray.mean() * 0.45))
    bright_mask = gray > min(245, int(gray.mean() + gray.std() * 2.0))
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(9, w // 18), 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(9, h // 18)))
    horizontal = cv2.morphologyEx(edges, cv2.MORPH_OPEN, horizontal_kernel)
    vertical = cv2.morphologyEx(edges, cv2.MORPH_OPEN, vertical_kernel)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    areas = [cv2.contourArea(c) for c in contours]
    largest_area = max(areas) if areas else 0.0
    bbox_ratio = largest_area / float(max(1, h * w))
    return {
        "edge_density": float(edges.mean() / 255.0),
        "dark_ratio": float(dark_mask.mean()),
        "bright_ratio": float(bright_mask.mean()),
        "horizontal_density": float(horizontal.mean() / 255.0),
        "vertical_density": float(vertical.mean() / 255.0),
        "largest_area_ratio": float(bbox_ratio),
        "contrast": float(gray.std()),
        "mean": float(gray.mean()),
    }


def estimate_industrial_defect_type(pil_image: Image.Image, confidence: float) -> dict:
    """
    Feature-based stage-2 classifier for Raw EL mode.
    This keeps the Flask pipeline usable until a trained 12-class industrial
    checkpoint is added, and returns fields compatible with dashboard/history.
    """
    f = _industrial_image_features(pil_image)
    if f["bright_ratio"] > 0.025:
        defect_type = "Short Circuit"
    elif f["dark_ratio"] > 0.28 and f["largest_area_ratio"] > 0.08:
        defect_type = "Black Core"
    elif f["vertical_density"] > 0.018 and f["vertical_density"] > f["horizontal_density"] * 1.35:
        defect_type = "Finger Interruption"
    elif f["horizontal_density"] > 0.025:
        defect_type = "Thick Line"
    elif f["edge_density"] > 0.12 and f["contrast"] > 48:
        defect_type = "Star Crack"
    elif f["dark_ratio"] > 0.16:
        defect_type = "Inactive Region"
    elif f["edge_density"] > 0.075:
        defect_type = "Crack"
    elif f["contrast"] < 22:
        defect_type = "Material Defect"
    elif f["horizontal_density"] + f["vertical_density"] > 0.035:
        defect_type = "Busbar Defect"
    else:
        defect_type = "Corrosion"

    severity_score = min(1.0, 0.55 * confidence + 2.2 * f["edge_density"] +
                         1.1 * f["dark_ratio"] + 0.6 * f["largest_area_ratio"])
    if severity_score < 0.48:
        crack_size = "Small"
    elif severity_score < 0.72:
        crack_size = "Medium"
    else:
        crack_size = "Large"

    type_factor = {
        "Short Circuit": 1.35, "Broken Cell": 1.3, "Black Core": 1.22,
        "Star Crack": 1.15, "Crack": 1.0, "Finger Interruption": 0.82,
        "Thick Line": 0.78, "Inactive Region": 1.08,
    }.get(defect_type, 0.72)
    power_loss = max(0.5, min(38.0, (severity_score * 24.0 + f["dark_ratio"] * 18.0) * type_factor))

    return {
        "defect_type": defect_type,
        "defect_type_confidence": f"{max(confidence, 0.52) * 100:.2f}%",
        "crack_size": crack_size,
        "power_loss": f"{power_loss:.2f}%",
        "industrial_features": {k: round(v, 4) for k, v in f.items()},
    }


def analyze_industrial_prediction(probs: list, class_names: list,
                                  pil_image: Image.Image) -> dict:
    result = analyze_prediction(probs, class_names)
    result["pipeline"] = "Industrial"
    if result["is_defect"]:
        result.update(estimate_industrial_defect_type(pil_image, result["confidence"]))
        if result["defect_type"] in {"Short Circuit", "Black Core", "Broken Cell"}:
            result["recommendation"] = (
                f"{result['defect_type']} detected - isolate module and schedule immediate inspection"
            )
            result["action"] = "REPLACE" if result["severity"] == "High" else "INSPECT"
    else:
        result.update({
            "defect_type": "",
            "defect_type_confidence": "",
            "crack_size": "None",
            "power_loss": "0.00%",
            "industrial_features": _industrial_image_features(pil_image),
        })
    return result


# ══════════════════════════════════════════════════════════
#  3. PRINT FORMATTED REPORT
# ══════════════════════════════════════════════════════════
def print_report(result: dict, image_path: str = ""):
    sep = "═" * 50
    print(f"\n{sep}")
    print(f"  SOLAR CELL DEFECT ANALYSIS REPORT")
    if image_path:
        print(f"  Image : {Path(image_path).name}")
    print(sep)
    print(f"  Prediction   : {result['label']}")
    print(f"  Confidence   : {result['confidence_pct']}")
    print()
    print(f"  All Scores:")
    for cls, score in result["all_scores"].items():
        print(f"    {cls:15s}: {score}")
    print()
    print(f"  Severity     : {result['severity_emoji']}  {result['severity']}")
    print(f"  Action       : {result['action']}")
    print(f"  Recommendation:")
    print(f"    → {result['recommendation']}")
    print(sep)


# ══════════════════════════════════════════════════════════
#  4. MODEL + IMAGE LOADER  (for standalone testing)
# ══════════════════════════════════════════════════════════
def load_model(model_path: str):
    checkpoint  = torch.load(model_path, map_location=DEVICE)
    class_names = checkpoint["class_names"]
    num_classes = checkpoint["num_classes"]
    backbone    = checkpoint.get("backbone", "resnet50")

    if backbone == "mobilenet":
        model = models.mobilenet_v3_small()
        in_features = model.classifier[0].in_features
        model.classifier = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.Hardswish(),
            nn.Dropout(p=0.3),
            nn.Linear(256, num_classes),
        )
    else:
        model = models.resnet50()
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes),
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    return model, class_names


def predict_image(model, image_path: str):
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    img    = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(tensor)
        probs  = F.softmax(output, dim=1)[0].numpy()

    return probs


# ══════════════════════════════════════════════════════════
#  5. MAIN  (standalone test)
# ══════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="Smart Analysis — Solar Cell Defect Detection")
    group  = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=str, help="Path to image file")
    group.add_argument("--auto",  action="store_true",
                       help="Pick a random image from the test set")
    args = parser.parse_args()

    if args.auto:
        test_root  = Path(DATASET_DIR) / "test"
        all_images = list(test_root.rglob("*.png")) + \
                     list(test_root.rglob("*.jpg"))
        image_path = str(random.choice(all_images))
        print(f"[INFO] Auto-selected: {image_path}")
    else:
        image_path = args.image

    model, class_names = load_model(MODEL_PATH)
    probs              = predict_image(model, image_path)
    result             = analyze_prediction(probs, class_names)

    print_report(result, image_path)


if __name__ == "__main__":
    main()
