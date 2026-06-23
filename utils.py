"""
Phase 5 — History Tracking + Image Quality Check
==================================================
Provides:
  1. save_to_history()   — saves prediction results to history.csv
  2. load_history()      — loads and returns history (filtered by username if given)
  3. clear_history()     — wipes history.csv
  4. check_image_quality() — detects blur and low brightness
  5. get_history_stats()  — summary stats (total, defect %, avg confidence)

★ UPDATED: history.csv now includes 'username' column for per-user filtering.

Standalone test:
  python utils.py --image dataset/Defect/cell0171.png
  python utils.py --stats
  python utils.py --history
"""

import argparse
import csv
import os
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# ══════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════
HISTORY_FILE    = "history.csv"

# ★ Added 'username' column — tracks who analyzed each image
HISTORY_COLUMNS = [
    "timestamp", "username", "pipeline", "image_name", "panel_id", "string_id", "cell_ids",
    "prediction", "defect_type", "crack_size", "power_loss", "confidence", "severity",
    "action", "recommendation",
]

# Image quality thresholds
BLUR_THRESHOLD       = 80.0   # Laplacian variance below this = blurry
BRIGHTNESS_THRESHOLD = 40.0   # Mean pixel value below this = too dark


# ══════════════════════════════════════════════════════════
#  1. SAVE TO HISTORY
# ══════════════════════════════════════════════════════════
def save_to_history(image_name: str, result: dict,
                    username: str = "system") -> bool:
    """
    Appends one prediction result row to history.csv.

    Args:
        image_name : filename of the analyzed image
        result     : dict returned by analyze_prediction() from analysis.py
        username   : who ran the analysis (default: "system")

    Returns:
        True if saved successfully, False otherwise.
    """
    try:
        _ensure_history_columns()
        file_exists = os.path.isfile(HISTORY_FILE)
        with open(HISTORY_FILE, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=HISTORY_COLUMNS)

            # Write header only on first write
            if not file_exists:
                writer.writeheader()

            writer.writerow({
                "timestamp"     : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "username"      : username,                          # ★ NEW
                "pipeline"      : result.get("pipeline", "Local"),
                "image_name"    : Path(image_name).name,
                "panel_id"      : result.get("panel_id", ""),
                "string_id"     : result.get("string_id", ""),
                "cell_ids"      : result.get("cell_ids", ""),
                "prediction"    : result["label"],
                "defect_type"   : result.get("defect_type", ""),
                "crack_size"    : result.get("crack_size", ""),
                "power_loss"    : result.get("power_loss", ""),
                "confidence"    : f"{result['confidence'] * 100:.2f}",
                "severity"      : result["severity"],
                "action"        : result["action"],
                "recommendation": result["recommendation"],
            })
        return True

    except Exception as e:
        print(f"[ERROR] Failed to save history: {e}")
        return False


def _ensure_history_columns():
    if not os.path.isfile(HISTORY_FILE):
        return

    with open(HISTORY_FILE, "r", newline="") as f:
        reader = csv.DictReader(f)
        old_fields = reader.fieldnames or []
        rows = list(reader)

    if old_fields == HISTORY_COLUMNS:
        return

    with open(HISTORY_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in HISTORY_COLUMNS})


# ══════════════════════════════════════════════════════════
#  2. LOAD HISTORY
# ══════════════════════════════════════════════════════════
def load_history(username: str = None) -> list:
    """
    Loads history.csv and returns a list of dicts (newest first).

    Args:
        username : if given, returns only rows for that user.
                   if None, returns ALL rows (admin use).

    Returns:
        Empty list if file doesn't exist.
    """
    if not os.path.isfile(HISTORY_FILE):
        return []

    try:
        with open(HISTORY_FILE, "r") as f:
            reader = csv.DictReader(f)
            rows   = list(reader)

        # Filter by username if provided (engineer view)
        if username is not None:
            rows = [r for r in rows
                    if r.get("username", "system") == username]

        return list(reversed(rows))   # newest first

    except Exception as e:
        print(f"[ERROR] Failed to load history: {e}")
        return []


# ══════════════════════════════════════════════════════════
#  3. CLEAR HISTORY
# ══════════════════════════════════════════════════════════
def clear_history() -> bool:
    """Deletes history.csv. Returns True if successful."""
    try:
        if os.path.isfile(HISTORY_FILE):
            os.remove(HISTORY_FILE)
            print("[INFO] History cleared.")
        else:
            print("[INFO] No history file found.")
        return True
    except Exception as e:
        print(f"[ERROR] Could not clear history: {e}")
        return False


# ══════════════════════════════════════════════════════════
#  4. IMAGE QUALITY CHECK
# ══════════════════════════════════════════════════════════
def check_image_quality(image_input) -> dict:
    """
    Checks image quality for blur and brightness.

    Args:
        image_input : file path (str) OR PIL Image object

    Returns:
        dict with keys:
            is_ok        : bool — True if image passes all checks
            warnings     : list of warning strings
            blur_score   : float (higher = sharper)
            brightness   : float (higher = brighter)
            is_blurry    : bool
            is_dark      : bool
    """
    # Load image
    if isinstance(image_input, str):
        img_pil = Image.open(image_input).convert("RGB")
    else:
        img_pil = image_input.convert("RGB")

    # Convert to numpy grayscale for CV2
    img_np   = np.array(img_pil)
    gray     = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

    # Blur detection (Laplacian variance)
    laplacian  = cv2.Laplacian(gray, cv2.CV_64F)
    blur_score = float(laplacian.var())
    is_blurry  = blur_score < BLUR_THRESHOLD

    # Brightness detection
    brightness = float(gray.mean())
    is_dark    = brightness < BRIGHTNESS_THRESHOLD

    warnings = []
    if is_blurry:
        warnings.append(
            f"⚠️  Image appears blurry (sharpness score: {blur_score:.1f}). "
            f"Results may be unreliable."
        )
    if is_dark:
        warnings.append(
            f"⚠️  Image is too dark (brightness: {brightness:.1f}). "
            f"Consider better lighting or image enhancement."
        )

    return {
        "is_ok"      : not is_blurry and not is_dark,
        "warnings"   : warnings,
        "blur_score" : round(blur_score, 2),
        "brightness" : round(brightness, 2),
        "is_blurry"  : is_blurry,
        "is_dark"    : is_dark,
    }


# ══════════════════════════════════════════════════════════
#  5. HISTORY STATS
# ══════════════════════════════════════════════════════════
def get_history_stats(username: str = None) -> dict:
    """
    Computes summary statistics from history.csv.

    Args:
        username : if given, stats only for that user.
                   if None, stats for ALL users (admin).

    Returns:
        dict with total, defect_count, defect_pct,
        avg_confidence, severity_counts, action_counts
    """
    rows = load_history(username=username)

    if not rows:
        return {
            "total": 0, "defect_count": 0, "nondefect_count": 0,
            "defect_pct": 0.0, "avg_confidence": 0.0,
            "severity_counts": {}, "action_counts": {},
            "pipeline_counts": {}, "defect_type_counts": {},
            "avg_power_loss": 0.0,
        }

    total           = len(rows)
    defect_count    = sum(1 for r in rows if r["prediction"] == "Defect")
    nondefect_count = total - defect_count

    confidences = []
    for r in rows:
        try:
            confidences.append(float(r["confidence"]))
        except ValueError:
            pass

    avg_confidence = round(sum(confidences) / len(confidences), 2) \
                     if confidences else 0.0

    severity_counts = {}
    action_counts   = {}
    pipeline_counts = {}
    defect_type_counts = {}
    power_losses = []
    def _pipeline_bucket(value):
        text = (value or "Local").lower()
        return "Industrial" if "industrial" in text else "Local"

    def _display_type(value):
        text = (value or "").strip().replace("_", " ")
        return " ".join(part.capitalize() for part in text.split())

    for r in rows:
        sev = r.get("severity", "Unknown")
        act = r.get("action",   "Unknown")
        pipe = _pipeline_bucket(r.get("pipeline", "Local"))
        defect_type = _display_type(r.get("defect_type", ""))
        severity_counts[sev] = severity_counts.get(sev, 0) + 1
        action_counts[act]   = action_counts.get(act,   0) + 1
        pipeline_counts[pipe] = pipeline_counts.get(pipe, 0) + 1
        if defect_type:
            defect_type_counts[defect_type] = defect_type_counts.get(defect_type, 0) + 1
        try:
            raw = str(r.get("power_loss", "")).replace("%", "").strip()
            if raw:
                power_losses.append(float(raw))
        except ValueError:
            pass

    return {
        "total"          : total,
        "defect_count"   : defect_count,
        "nondefect_count": nondefect_count,
        "defect_pct"     : round(defect_count / total * 100, 1) if total else 0.0,
        "avg_confidence" : avg_confidence,
        "severity_counts": severity_counts,
        "action_counts"  : action_counts,
        "pipeline_counts": pipeline_counts,
        "defect_type_counts": defect_type_counts,
        "avg_power_loss": round(sum(power_losses) / len(power_losses), 2) if power_losses else 0.0,
    }


# ══════════════════════════════════════════════════════════
#  PRETTY PRINT HELPERS
# ══════════════════════════════════════════════════════════
def print_history(limit: int = 20):
    rows = load_history()
    if not rows:
        print("[INFO] No history found.")
        return

    sep = "─" * 100
    print(f"\n{sep}")
    print(f"  ANALYSIS HISTORY  (showing latest {min(limit, len(rows))} of {len(rows)})")
    print(sep)
    print(f"  {'Timestamp':<20} {'User':<12} {'Image':<20} {'Prediction':<12} "
          f"{'Conf%':<8} {'Severity':<12} {'Action'}")
    print(sep)
    for r in rows[:limit]:
        print(f"  {r['timestamp']:<20} {r.get('username','—'):<12} "
              f"{r['image_name']:<20} {r['prediction']:<12} "
              f"{r['confidence']:<8} {r['severity']:<12} {r['action']}")
    print(sep)


def print_stats():
    s = get_history_stats()
    if s["total"] == 0:
        print("[INFO] No history data yet.")
        return

    sep = "═" * 50
    print(f"\n{sep}")
    print("  HISTORY STATISTICS")
    print(sep)
    print(f"  Total analyzed  : {s['total']}")
    print(f"  Defects         : {s['defect_count']}  ({s['defect_pct']}%)")
    print(f"  Non-Defects     : {s['nondefect_count']}")
    print(f"  Avg Confidence  : {s['avg_confidence']}%")
    print()
    print("  Severity breakdown:")
    for k, v in s["severity_counts"].items():
        print(f"    {k:<12} : {v}")
    print()
    print("  Action breakdown:")
    for k, v in s["action_counts"].items():
        print(f"    {k:<12} : {v}")
    print(sep)


# ══════════════════════════════════════════════════════════
#  STANDALONE TEST
# ══════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="Phase 5 — Utils & History")
    parser.add_argument("--image",   type=str, help="Check quality of an image")
    parser.add_argument("--history", action="store_true", help="Print history table")
    parser.add_argument("--stats",   action="store_true", help="Print history stats")
    parser.add_argument("--clear",   action="store_true", help="Clear history")
    args = parser.parse_args()

    if args.image:
        print(f"\n[INFO] Checking quality: {args.image}")
        quality = check_image_quality(args.image)
        print(f"  Blur score  : {quality['blur_score']}  "
              f"({'BLURRY' if quality['is_blurry'] else 'SHARP'})")
        print(f"  Brightness  : {quality['brightness']}  "
              f"({'DARK' if quality['is_dark'] else 'OK'})")
        print(f"  Overall     : {'✅ GOOD' if quality['is_ok'] else '⚠️  POOR'}")
        if quality["warnings"]:
            print("\n  Warnings:")
            for w in quality["warnings"]:
                print(f"    {w}")

    if args.history:
        print_history()

    if args.stats:
        print_stats()

    if args.clear:
        clear_history()

    if not any([args.image, args.history, args.stats, args.clear]):
        print("[INFO] Running demo — saving a test entry to history.csv ...")
        fake_result = {
            "label"         : "Defect",
            "confidence"    : 0.77,
            "severity"      : "Medium",
            "action"        : "INSPECT",
            "recommendation": "Inspect — schedule maintenance within 7 days",
        }
        save_to_history("cell0171.png", fake_result, username="admin")
        print_history()
        print_stats()


if __name__ == "__main__":
    main()
