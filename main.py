import argparse
import base64
import io
import os
import random
import re
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from analysis    import (
    analyze_industrial_prediction,
    analyze_prediction,
    cap_reported_confidence,
    get_severity,
)
from model_utils import load_checkpoint
from panel_splitter import draw_cell_overlay, split_panel_image
from utils       import save_to_history

# ══════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════
MODEL_PATH      = "model.pth"
INDUSTRIAL_MODEL_PATH = "industrial_model.pth"
INDUSTRIAL_DETECTOR_PATH = "industrial_detector.pth"
DATASET_DIR     = "dataset"
RESULTS_DIR     = "Results"
IMG_SIZE        = 224
BLUR_THRESHOLD  = 15.0
LOCAL_DEFECT_THRESHOLD = 0.40
LOCAL_DARK_DEFECT_THRESHOLD = 12.0
LOCAL_BLANK_CONTRAST_THRESHOLD = 9.0
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")

preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])


# ══════════════════════════════════════════════════════════
#  GRAD-CAM
# ══════════════════════════════════════════════════════════
class GradCAM:
    def __init__(self, model):
        self.model = model; self.gradients = None; self.activations = None
        t = model.layer4[-1]
        t.register_forward_hook(lambda m,i,o: setattr(self,"activations",o.detach()))
        t.register_full_backward_hook(lambda m,gi,go: setattr(self,"gradients",go[0].detach()))

    def generate(self, tensor):
        self.model.zero_grad()
        out   = self.model(tensor)
        probs = F.softmax(out, dim=1)[0].cpu()
        idx   = out.argmax(dim=1).item()
        out[0,idx].backward()
        w   = self.gradients.mean(dim=(2,3), keepdim=True)
        cam = (w * self.activations).sum(dim=1).squeeze()
        cam = F.relu(torch.tensor(cam.cpu().numpy())).numpy()
        cam = cam - cam.min()
        if cam.max() > 0: cam /= cam.max()
        return cam, idx, probs.detach().numpy()


def apply_heatmap(pil_img, cam):
    w, h  = pil_img.size
    orig  = np.array(pil_img)
    cr    = cv2.resize(cam, (w,h))
    heat  = cv2.applyColorMap((cr*255).astype(np.uint8), cv2.COLORMAP_JET)
    hrg   = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return Image.fromarray((0.55*orig + 0.45*hrg).astype(np.uint8))


def analyze_local_prediction(probs: list, class_names: list) -> dict:
    """
    Local residential cells are defect-sensitive: a missed crack is more costly
    than a low-confidence inspection flag. Keep industrial on the normal argmax
    path and apply this recall threshold only to the local pipeline.
    """
    result = analyze_prediction(probs, class_names)
    if "Defect" not in class_names:
        return result

    defect_idx = class_names.index("Defect")
    defect_prob = float(probs[defect_idx])
    if result["label"] != "Defect" and defect_prob >= LOCAL_DEFECT_THRESHOLD:
        reported_confidence = cap_reported_confidence(defect_prob)
        severity_info = get_severity(reported_confidence, True)
        result.update({
            "label": "Defect",
            "confidence": reported_confidence,
            "confidence_pct": f"{reported_confidence * 100:.2f}%",
            "raw_confidence": defect_prob,
            "is_defect": True,
            "all_scores": {
                "Defect": f"{reported_confidence * 100:.2f}%",
                "Non-Defect": f"{(1.0 - reported_confidence) * 100:.2f}%",
            },
            **severity_info,
        })
        result["recommendation"] = "Inspect - possible crack/defect signature detected"
        result["action"] = "INSPECT"
    return result


def local_image_is_blocked_or_blank(pil_img: Image.Image) -> tuple[bool, dict]:
    gray = np.array(pil_img.convert("L"))
    brightness = float(gray.mean())
    contrast = float(gray.std())
    dark_ratio = float((gray < 18).mean())
    bright_ratio = float((gray > 245).mean())
    blocked_dark = brightness <= LOCAL_DARK_DEFECT_THRESHOLD or dark_ratio > 0.82
    blank_bright = brightness >= 245 and contrast <= LOCAL_BLANK_CONTRAST_THRESHOLD and bright_ratio > 0.82
    return blocked_dark or blank_bright, {
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "dark_ratio": round(dark_ratio, 4),
        "bright_ratio": round(bright_ratio, 4),
        "reason": "blocked_dark_cell" if blocked_dark else ("blank_bright_cell" if blank_bright else ""),
    }


def apply_local_blank_override(result: dict, pil_img: Image.Image) -> dict:
    is_bad, features = local_image_is_blocked_or_blank(pil_img)
    if not is_bad:
        return result

    raw_confidence = max(float(result.get("raw_confidence", result.get("confidence", 0.0))), 0.92)
    confidence = cap_reported_confidence(raw_confidence)
    severity_info = get_severity(confidence, True)
    result.update({
        "label": "Defect",
        "confidence": confidence,
        "confidence_pct": f"{confidence * 100:.2f}%",
        "raw_confidence": raw_confidence,
        "is_defect": True,
        "all_scores": {
            "Defect": f"{confidence * 100:.2f}%",
            "Non-Defect": f"{(1.0 - confidence) * 100:.2f}%",
        },
        "local_quality_defect": features,
        **severity_info,
    })
    result["action"] = "REPLACE"
    result["recommendation"] = "Blocked/blank cell detected - inspect or replace affected cell/module"
    return result


def _industrial_label(name: str) -> str:
    return (name or "defect").lower().replace(" ", "_").replace("-", "_")


def _put_yellow_label(img, text: str, x: int, y: int, scale: float = 0.48):
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x = max(4, min(x, w - tw - 12))
    y = max(th + 8, min(y, h - 6))
    cv2.rectangle(img, (x, y - th - 7), (x + tw + 10, y + 5), (0, 255, 255), -1)
    cv2.putText(img, text, (x + 5, y), font, scale, (25, 25, 25), thickness, cv2.LINE_AA)


def _put_dark_label(img, text: str, x: int, y: int, scale: float = 0.42):
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x = max(2, min(x, w - tw - 8))
    y = max(th + 4, min(y, h - 4))
    cv2.rectangle(img, (x, y - th - 5), (x + tw + 6, y + 4), (0, 0, 0), -1)
    cv2.putText(img, text, (x + 3, y), font, scale, (235, 255, 235), thickness, cv2.LINE_AA)


def _classify_industrial_region(gray, bbox, fallback_type: str) -> str:
    x, y, bw, bh = bbox
    h, w = gray.shape[:2]
    roi = gray[y:y + bh, x:x + bw]
    if roi.size == 0:
        return fallback_type or "Defect"
    area_ratio = (bw * bh) / float(max(1, h * w))
    aspect = bw / float(max(1, bh))
    dark_ratio = float((roi < max(25, int(gray.mean() * 0.58))).mean())
    bright_ratio = float((roi > min(245, int(gray.mean() + gray.std() * 2.1))).mean())
    edges = cv2.Canny(cv2.GaussianBlur(roi, (3, 3), 0), 40, 130)
    edge_density = float(edges.mean() / 255.0)

    if bright_ratio > 0.08:
        return "Short Circuit"
    if area_ratio > 0.09 and dark_ratio > 0.35:
        return "Black Core"
    if aspect > 5.0 and bh < h * 0.08:
        return "Thick Line"
    if aspect < 0.22 and bh > h * 0.16:
        return "Cell-Piercing Crack"
    if aspect < 0.28 and bw < w * 0.08:
        return "Finger Interruption"
    if edge_density > 0.18 and 0.35 <= aspect <= 3.2:
        return "Star Crack"
    if dark_ratio > 0.24 and area_ratio > 0.015:
        return "Inactive Region"
    return fallback_type or "Crack"


def detect_industrial_regions(pil_img: Image.Image, cam, fallback_type: str,
                              confidence_raw: float) -> list:
    gray = np.array(pil_img.convert("L"))
    h, w = gray.shape[:2]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    blur = cv2.GaussianBlur(clahe, (5, 5), 0)
    cam_r = cv2.resize(cam, (w, h))

    blackhat = cv2.morphologyEx(
        blur,
        cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_RECT, (13, 13)),
    )
    _, dark_mask = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    edges = cv2.Canny(blur, 45, 135)
    anomaly = cv2.bitwise_or(dark_mask, edges)

    # Suppress common module/busbar grid lines so they do not become one huge box.
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(45, w // 9), 3))
    busbars = cv2.morphologyEx(anomaly, cv2.MORPH_OPEN, horizontal_kernel)
    anomaly = cv2.subtract(anomaly, busbars)
    anomaly = cv2.morphologyEx(anomaly, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    anomaly = cv2.morphologyEx(anomaly, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    contours, _ = cv2.findContours(anomaly, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(14, int(h * w * 0.00008))
    max_area = int(h * w * 0.055)
    regions = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw < 4 or bh < 4:
            continue
        if area > max_area:
            roi = gray[y:y + bh, x:x + bw]
            dark_ratio = float((roi < max(25, int(gray.mean() * 0.5))).mean()) if roi.size else 0.0
            if dark_ratio < 0.32:
                continue
        aspect = bw / float(max(1, bh))
        if aspect > 18 and bh < h * 0.035:
            continue
        if aspect < 0.05 and bw < w * 0.02:
            continue
        roi_cam = cam_r[y:y + bh, x:x + bw]
        score = float(np.clip((roi_cam.mean() * 0.72) + min(0.28, area / max(1, max_area)), 0.0, 1.0))
        dtype = _classify_industrial_region(gray, (x, y, bw, bh), fallback_type)
        width_px = int(max(1, min(bw, bh)))
        regions.append({
            "bbox": [int(x), int(y), int(bw), int(bh)],
            "defect_type": dtype,
            "score": round(max(score, confidence_raw * 0.55), 3),
            "width_px": width_px,
            "shape": "circle" if abs(bw - bh) < max(8, min(bw, bh) * 0.35) else "rectangle",
        })

    # Thin, tall connected structures are often the cracks users care about most.
    # This pass catches visible vertical/diagonal cracks that Grad-CAM may not rank highly.
    crack_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, max(13, h // 24)))
    vertical_cracks = cv2.morphologyEx(anomaly, cv2.MORPH_CLOSE, crack_kernel)
    v_contours, _ = cv2.findContours(vertical_cracks, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in v_contours:
        area = cv2.contourArea(contour)
        if area < max(20, h * w * 0.00012):
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        aspect = bw / float(max(1, bh))
        if bh < h * 0.14 or aspect > 0.38 or bw > w * 0.12:
            continue
        if bw < 3:
            continue
        roi_cam = cam_r[y:y + bh, x:x + bw]
        dtype = "Cell-Piercing Crack" if bh > h * 0.24 else "Crack"
        regions.append({
            "bbox": [int(x), int(y), int(bw), int(bh)],
            "defect_type": dtype,
            "score": round(max(float(roi_cam.mean()) if roi_cam.size else 0.0, confidence_raw * 0.86), 3),
            "width_px": int(max(1, min(bw, bh))),
            "shape": "rectangle",
        })

    # Large dark blobs are meaningful for black-core / short-circuit cases.
    dark_threshold = max(18, int(gray.mean() * 0.42))
    large_dark = (gray < dark_threshold).astype(np.uint8) * 255
    large_dark = cv2.morphologyEx(large_dark, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    dark_contours, _ = cv2.findContours(large_dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in dark_contours:
        area = cv2.contourArea(contour)
        if area < h * w * 0.01 or area > h * w * 0.45:
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        roi = gray[y:y + bh, x:x + bw]
        if roi.size == 0 or float((roi < dark_threshold).mean()) < 0.45:
            continue
        dtype = "Black Core" if area > h * w * 0.055 else (fallback_type or "Inactive Region")
        regions.append({
            "bbox": [int(x), int(y), int(bw), int(bh)],
            "defect_type": dtype,
            "score": round(max(float(cam_r[y:y + bh, x:x + bw].mean()), confidence_raw * 0.62), 3),
            "width_px": int(max(1, min(bw, bh))),
            "shape": "rectangle",
        })

    lines = cv2.HoughLinesP(
        anomaly,
        1,
        np.pi / 180,
        threshold=28,
        minLineLength=max(35, w // 9),
        maxLineGap=18,
    )
    if lines is not None:
        row_darkness = 255 - gray.mean(axis=1)
        busbar_level = np.percentile(row_darkness, 94)
        for line in lines[:60]:
            x1, y1, x2, y2 = line[0]
            length = float(np.hypot(x2 - x1, y2 - y1))
            if length < max(35, w * 0.08):
                continue
            y_mid = int((y1 + y2) / 2)
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if angle < 12 and row_darkness[max(0, y_mid - 2):min(h, y_mid + 3)].mean() > busbar_level:
                continue
            pad = max(8, int(length * 0.026))
            x = max(0, min(x1, x2) - pad)
            y = max(0, min(y1, y2) - pad)
            bw = min(w - x, abs(x2 - x1) + pad * 2)
            bh = min(h - y, abs(y2 - y1) + pad * 2)
            if bw < 10 or bh < 8:
                continue
            if angle > 68 and length > h * 0.18:
                dtype = "Cell-Piercing Crack"
            elif angle > 72:
                dtype = "Finger Interruption"
            else:
                dtype = "Star Crack" if angle > 18 else "Crack"
            roi_cam = cam_r[y:y + bh, x:x + bw]
            regions.append({
                "bbox": [int(x), int(y), int(bw), int(bh)],
                "defect_type": dtype,
                "score": round(max(float(roi_cam.mean()) if roi_cam.size else 0.0, confidence_raw * 0.6), 3),
                "width_px": int(max(1, min(bw, bh))),
                "shape": "rectangle",
            })

    crack_lines = cv2.HoughLinesP(
        cv2.bitwise_or(edges, dark_mask),
        1,
        np.pi / 180,
        threshold=16,
        minLineLength=max(28, h // 9),
        maxLineGap=42,
    )
    if crack_lines is not None:
        row_darkness = 255 - gray.mean(axis=1)
        busbar_level = np.percentile(row_darkness, 93)
        for line in crack_lines[:90]:
            x1, y1, x2, y2 = line[0]
            dx, dy = x2 - x1, y2 - y1
            length = float(np.hypot(dx, dy))
            if length < max(32, h * 0.10):
                continue
            angle = abs(np.degrees(np.arctan2(dy, dx)))
            y_mid = int((y1 + y2) / 2)
            if angle < 15 and row_darkness[max(0, y_mid - 3):min(h, y_mid + 4)].mean() > busbar_level:
                continue
            if angle < 12 and length > w * 0.32:
                continue
            pad = max(9, int(length * 0.035))
            x = max(0, min(x1, x2) - pad)
            y = max(0, min(y1, y2) - pad)
            bw = min(w - x, abs(dx) + pad * 2)
            bh = min(h - y, abs(dy) + pad * 2)
            if bw < 8 or bh < 8:
                continue
            if bw * bh > h * w * 0.075:
                continue
            if angle > 65 and length > h * 0.18:
                dtype = "Cell-Piercing Crack"
            elif angle > 72:
                dtype = "Finger Interruption"
            elif 18 < angle < 72:
                dtype = "Star Crack"
            else:
                dtype = "Crack"
            roi_cam = cam_r[y:y + bh, x:x + bw]
            regions.append({
                "bbox": [int(x), int(y), int(bw), int(bh)],
                "defect_type": dtype,
                "score": round(max(float(roi_cam.mean()) if roi_cam.size else 0.0, confidence_raw * (0.84 if "Crack" in dtype else 0.72)), 3),
                "width_px": int(max(1, min(bw, bh))),
                "shape": "rectangle",
            })

    if not regions:
        mask = (cam_r >= max(0.45, float(cam_r.mean() + cam_r.std() * 0.7))).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
            x, y, bw, bh = cv2.boundingRect(contour)
            if bw < 8 or bh < 8:
                continue
            regions.append({
                "bbox": [int(x), int(y), int(bw), int(bh)],
                "defect_type": fallback_type or "Defect",
                "score": round(max(float(cam_r[y:y + bh, x:x + bw].mean()), confidence_raw * 0.55), 3),
                "width_px": int(max(1, min(bw, bh))),
                "shape": "rectangle",
            })

    selected = []
    for region in sorted(regions, key=lambda r: r["score"], reverse=True):
        x, y, bw, bh = region["bbox"]
        area = bw * bh
        keep = True
        for chosen in selected:
            cx, cy, cw, ch = chosen["bbox"]
            ix1, iy1 = max(x, cx), max(y, cy)
            ix2, iy2 = min(x + bw, cx + cw), min(y + bh, cy + ch)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if inter / float(max(1, min(area, cw * ch))) > 0.45:
                keep = False
                break
        if keep:
            selected.append(region)
        if len(selected) >= 5:
            break

    regions = selected
    for index, region in enumerate(regions, 1):
        region["id"] = index
        region["label"] = _industrial_label(region["defect_type"])
        region.update(width_px_to_size(region.get("width_px", 1)))
    return regions


def draw_industrial_label_map(pil_img: Image.Image, regions: list, is_defect: bool):
    img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    if not is_defect or not regions:
        _put_yellow_label(img, "flawless", 22, 42, 0.58)
        return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    for region in regions:
        x, y, bw, bh = region["bbox"]
        color = (40, 40, 230)
        if region["shape"] == "circle":
            center = (x + bw // 2, y + bh // 2)
            radius = max(10, int(max(bw, bh) * 0.58))
            cv2.circle(img, center, radius, color, 2)
        else:
            cv2.rectangle(img, (x, y), (x + bw, y + bh), color, 2)
        if "crack" in region["label"] and max(bw, bh) > 70:
            if bh > bw:
                cv2.line(img, (x + bw // 2, y), (x + bw // 2, y + bh), color, 2)
            else:
                cv2.line(img, (x, y + bh // 2), (x + bw, y + bh // 2), color, 2)
        label_x = x + 5 if x < img.shape[1] * 0.55 else x - 95
        label_y = y - 8 if y > 34 else y + bh + 24
        _put_yellow_label(img, region["label"], label_x, label_y, 0.46)
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def draw_industrial_measurement_map(pil_img: Image.Image, regions: list, is_defect: bool):
    img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    if not is_defect or not regions:
        _put_dark_label(img, "flawless|1.00", 12, 22, 0.48)
        return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    for region in regions:
        x, y, bw, bh = region["bbox"]
        color = (45, 220, 65)
        cv2.rectangle(img, (x, y), (x + bw, y + bh), color, 2)
        label = f"{region['label']} conf:{region['score']:.2f}"
        _put_dark_label(img, label, x, y - 4, 0.4)
        size_text = region.get("size_label") or format_micro_macro_size(
            width_px_to_size(region.get("width_px", 1))["size_um"]
        )
        width_text = f"{size_text} ({region['width_px']}px)"
        tx = x + bw + 4 if x + bw + 150 < img.shape[1] else x
        ty = y + bh + 16 if y + bh + 18 < img.shape[0] else y + bh - 4
        _put_dark_label(img, width_text, tx, ty, 0.36)
        if min(bw, bh) > 10:
            if bh > bw and "crack" in region["label"]:
                x_mid = x + bw // 2
                cv2.line(img, (x_mid, y), (x_mid, y + bh), color, 2)
                cv2.circle(img, (x_mid, y), 2, color, -1)
                cv2.circle(img, (x_mid, y + bh), 2, color, -1)
            else:
                y_mid = y + bh // 2
                cv2.line(img, (x, y_mid), (x + bw, y_mid), color, 1)
                cv2.circle(img, (x, y_mid), 2, color, -1)
                cv2.circle(img, (x + bw, y_mid), 2, color, -1)
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def find_hotspot_cell(cam, rows: int, cols: int):
    if rows < 1 or cols < 1:
        return None

    if cam.shape[0] < rows or cam.shape[1] < cols:
        cam = cv2.resize(cam, (cols * 8, rows * 8), interpolation=cv2.INTER_LINEAR)

    h, w = cam.shape[:2]
    best = None
    for row in range(rows):
        y1 = round(row * h / rows)
        y2 = round((row + 1) * h / rows)
        for col in range(cols):
            x1 = round(col * w / cols)
            x2 = round((col + 1) * w / cols)
            score = float(cam[y1:y2, x1:x2].mean())
            if best is None or score > best["score"]:
                best = {
                    "row": row + 1,
                    "col": col + 1,
                    "name": f"R{row + 1}C{col + 1}",
                    "score": score,
                }
    return best


def annotate_cell_on_image(pil_img, rows: int, cols: int, cell: dict, color_hex="#ffdd00"):
    if not cell:
        return pil_img

    img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]
    row = int(cell["row"]) - 1
    col = int(cell["col"]) - 1
    x1 = round(col * w / cols)
    x2 = round((col + 1) * w / cols)
    y1 = round(row * h / rows)
    y2 = round((row + 1) * h / rows)
    color = tuple(int(color_hex.lstrip("#")[i:i + 2], 16) for i in (4, 2, 0))

    cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
    label = cell.get("name", f"R{row + 1}C{col + 1}")
    label_y = max(24, y1 + 26)
    cv2.rectangle(img, (x1 + 6, label_y - 21), (x1 + 112, label_y + 6), (0, 0, 0), -1)
    cv2.putText(img, label, (x1 + 12, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                0.68, color, 2, cv2.LINE_AA)
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def _compact_cell_label(img, text: str, x1: int, y1: int, x2: int, y2: int,
                        color, fill=(0, 0, 0)):
    cell_w = max(1, x2 - x1)
    cell_h = max(1, y2 - y1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = min(0.42, max(0.22, cell_w / max(1, len(text)) / 18.0))
    thickness = 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    pad = max(2, int(th * 0.25))
    bx1 = x1 + 2
    by1 = y1 + 2
    bx2 = min(x2 - 2, bx1 + tw + pad * 2)
    by2 = min(y2 - 2, by1 + th + pad * 2)
    if bx2 <= bx1 + 4 or by2 <= by1 + 4:
        return
    cv2.rectangle(img, (bx1, by1), (bx2, by2), fill, -1)
    cv2.putText(img, text, (bx1 + pad, by2 - pad), font, scale, color, thickness, cv2.LINE_AA)


def _center_cell_label(img, lines, x1: int, y1: int, x2: int, y2: int,
                       color=(255, 255, 255), fill=(0, 0, 0)):
    lines = [str(line) for line in lines if str(line)]
    if not lines:
        return
    cell_w = max(1, x2 - x1)
    cell_h = max(1, y2 - y1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    longest = max(lines, key=len)
    scale = min(0.52, max(0.22, cell_w / max(1, len(longest)) / 15.0, cell_h / 90.0))
    thickness = 1 if scale < 0.46 else 2
    sizes = [cv2.getTextSize(line, font, scale, thickness)[0] for line in lines]
    text_w = max(w for w, _ in sizes)
    text_h = sum(h for _, h in sizes) + max(3, int(5 * scale)) * (len(lines) - 1)
    pad = max(3, int(7 * scale))
    bx1 = max(x1 + 2, int((x1 + x2 - text_w) / 2) - pad)
    by1 = max(y1 + 2, int((y1 + y2 - text_h) / 2) - pad)
    bx2 = min(x2 - 2, bx1 + text_w + pad * 2)
    by2 = min(y2 - 2, by1 + text_h + pad * 2)
    if bx2 <= bx1 + 8 or by2 <= by1 + 8:
        _compact_cell_label(img, lines[-1], x1, y1, x2, y2, color, fill)
        return
    cv2.rectangle(img, (bx1, by1), (bx2, by2), fill, -1)
    y = by1 + pad
    for line, (_, th) in zip(lines, sizes):
        y += th
        x = max(bx1 + pad, int((bx1 + bx2 - cv2.getTextSize(line, font, scale, thickness)[0][0]) / 2))
        cv2.putText(img, line, (x, y), font, scale, color, thickness, cv2.LINE_AA)
        y += max(3, int(5 * scale))


def annotate_cells_on_image(pil_img, rows: int, cols: int, cells: list, color_hex="#ff4444"):
    if not cells:
        return pil_img

    if rows * cols > 16 or len(cells) > 3:
        img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
        h, w = img.shape[:2]
        color = tuple(int(color_hex.lstrip("#")[i:i + 2], 16) for i in (4, 2, 0))
        for cell in cells:
            row = int(cell["row"]) - 1
            col = int(cell["col"]) - 1
            x1 = round(col * w / cols)
            x2 = round((col + 1) * w / cols)
            y1 = round(row * h / rows)
            y2 = round((row + 1) * h / rows)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            _compact_cell_label(img, cell.get("name", f"R{row + 1}C{col + 1}"), x1, y1, x2, y2, color)
        return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    out = pil_img
    for cell in cells:
        out = annotate_cell_on_image(out, rows, cols, cell, color_hex)
    return out


LOCAL_CRACK_TYPES = ("single", "cross", "dendritic", "cell_piercing", "breakage")
CRACK_TYPE_DISPLAY = {
    "single": "single",
    "cross": "cross",
    "dendritic": "dendritic",
    "cell_piercing": "cell-piercing",
    "breakage": "breakage",
}
CRACK_SIZE_RANGES = {
    "single": {"small": "10-60 um", "medium": "60-140 um", "large": "140-200 um"},
    "cell_piercing": {"small": "50-150 um", "medium": "150-320 um", "large": "320-500 um"},
    "cross": {"small": "100-250 um", "medium": "250-700 um", "large": "0.7-1.0 mm"},
    "dendritic": {"small": "5-15 um", "medium": "15-35 um", "large": "35-50 um spread"},
    "breakage": {"small": "1-4 mm", "medium": "4-15 mm", "large": "15 mm-cm"},
}
CRACK_TYPE_POWER_FACTOR = {
    "single": 0.8,
    "dendritic": 1.0,
    "cross": 1.35,
    "cell_piercing": 1.55,
    "breakage": 2.25,
}
CRACK_SIZE_POWER_FACTOR = {"small": 0.8, "medium": 1.25, "large": 1.85}
ESTIMATED_UM_PER_PIXEL = 5.0
MICRO_MACRO_BOUNDARY_UM = 1000.0


def classify_micro_macro(size_um: float) -> str:
    return "Micro" if float(size_um) < MICRO_MACRO_BOUNDARY_UM else "Macro"


def format_size_value(size_um: float) -> str:
    size_um = max(0.0, float(size_um))
    if size_um < MICRO_MACRO_BOUNDARY_UM:
        return f"{size_um:.0f}um"
    return f"{size_um / 1000.0:.2f}mm"


def format_micro_macro_size(size_um: float) -> str:
    return f"{classify_micro_macro(size_um)} {format_size_value(size_um)}"


def width_px_to_size(width_px: int, um_per_px: float = ESTIMATED_UM_PER_PIXEL) -> dict:
    size_um = max(1.0, float(width_px) * float(um_per_px))
    return {
        "width_px": int(width_px),
        "size_um": round(size_um, 1),
        "size_mm": round(size_um / 1000.0, 4),
        "size_class": classify_micro_macro(size_um),
        "size_label": format_micro_macro_size(size_um),
        "calibration": f"estimated @ {um_per_px:g}um/px",
    }


def range_to_micro_macro_label(size_range: str) -> str:
    text = str(size_range or "").replace("µ", "u").strip()
    if not text or text == "0":
        return "No crack"

    nums = [float(v) for v in re.findall(r"\d+(?:\.\d+)?", text)]
    if not nums:
        return text

    unit_multiplier = 1000.0 if "mm" in text.lower() else 1.0
    high_um = max(nums) * unit_multiplier
    prefix = classify_micro_macro(high_um)
    compact = text.replace(" um", "um").replace(" mm", "mm")
    return f"{prefix} {compact}"


def _local_cell_features(pil_img: Image.Image) -> dict:
    gray = np.array(pil_img.convert("L"))
    h, w = gray.shape[:2]
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, 42, 132)
    dark = gray < max(24, int(gray.mean() * 0.58))
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    line_img = np.zeros_like(edges)
    cv2.drawContours(line_img, contours, -1, 255, 1)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=max(18, min(h, w) // 7),
        minLineLength=max(12, min(h, w) // 5),
        maxLineGap=max(4, min(h, w) // 20),
    )
    angles, lengths = [], []
    if lines is not None:
        for line in lines[:80]:
            x1, y1, x2, y2 = line[0]
            length = float(np.hypot(x2 - x1, y2 - y1))
            if length < max(10, min(h, w) * 0.12):
                continue
            angle = abs(float(np.degrees(np.arctan2(y2 - y1, x2 - x1))))
            if angle > 90:
                angle = 180 - angle
            angles.append(angle)
            lengths.append(length)

    largest_area = 0.0
    for contour in contours:
        largest_area = max(largest_area, float(cv2.contourArea(contour)))

    return {
        "edge_density": float(edges.mean() / 255.0),
        "dark_ratio": float(dark.mean()),
        "contrast": float(gray.std()),
        "line_count": len(angles),
        "angles": angles,
        "max_line_ratio": (max(lengths) / float(max(h, w))) if lengths else 0.0,
        "largest_area_ratio": largest_area / float(max(1, h * w)),
    }


def estimate_local_crack_detail(cell_image: Image.Image, confidence: float, is_defect: bool) -> dict:
    if not is_defect:
        return {
            "crack_type": "",
            "crack_type_label": "healthy",
            "crack_size": "none",
            "crack_size_range": "0",
            "crack_size_label": "No crack",
            "size_class": "none",
            "power_loss": 0.0,
            "features": {},
        }

    blocked_or_blank, blocked_features = local_image_is_blocked_or_blank(cell_image)
    if blocked_or_blank:
        return {
            "crack_type": "breakage",
            "crack_type_label": "breakage",
            "crack_size": "large",
            "crack_size_range": CRACK_SIZE_RANGES["breakage"]["large"],
            "crack_size_label": range_to_micro_macro_label(CRACK_SIZE_RANGES["breakage"]["large"]),
            "size_class": "large",
            "power_loss": 18.0,
            "features": blocked_features,
        }

    f = _local_cell_features(cell_image)
    angles = f["angles"]
    has_horizontal = any(a < 18 for a in angles)
    has_vertical = any(a > 72 for a in angles)
    has_diagonal = any(24 <= a <= 66 for a in angles)

    if f["largest_area_ratio"] > 0.09 or (f["dark_ratio"] > 0.34 and f["contrast"] > 42):
        crack_type = "breakage"
    elif has_horizontal and has_vertical:
        crack_type = "cross"
    elif f["max_line_ratio"] > 0.72 and (has_vertical or has_diagonal):
        crack_type = "cell_piercing"
    elif f["line_count"] >= 7 or (f["edge_density"] > 0.14 and f["max_line_ratio"] < 0.55):
        crack_type = "dendritic"
    else:
        crack_type = "single"

    severity_signal = min(
        1.0,
        0.46 * confidence
        + 1.9 * f["edge_density"]
        + 0.85 * f["dark_ratio"]
        + 0.55 * f["max_line_ratio"]
        + min(0.20, f["largest_area_ratio"] * 2.0),
    )
    if severity_signal < 0.46:
        size_class = "small"
    elif severity_signal < 0.72:
        size_class = "medium"
    else:
        size_class = "large"

    power_loss = min(
        18.0,
        max(0.4, 2.2 * CRACK_TYPE_POWER_FACTOR[crack_type] *
            CRACK_SIZE_POWER_FACTOR[size_class] * max(0.55, confidence)),
    )

    return {
        "crack_type": crack_type,
        "crack_type_label": CRACK_TYPE_DISPLAY[crack_type],
        "crack_size": size_class,
        "crack_size_range": CRACK_SIZE_RANGES[crack_type][size_class],
        "crack_size_label": range_to_micro_macro_label(CRACK_SIZE_RANGES[crack_type][size_class]),
        "size_class": size_class,
        "power_loss": round(power_loss, 2),
        "features": {k: round(v, 4) for k, v in f.items() if k != "angles"},
    }


def summarize_local_grid_metrics(cell_results: list) -> dict:
    defect_cells = [cell for cell in cell_results if cell.get("is_defect")]
    if not defect_cells:
        return {
            "defect_type": "",
            "crack_size": "None",
            "power_loss": "0.00%",
            "defective_cell_count": 0,
            "cell_ids": "",
        }

    type_counts = {}
    size_rank = {"small": 1, "medium": 2, "large": 3}
    largest = "small"
    largest_label = ""
    total_loss = 0.0
    for cell in defect_cells:
        crack_type = cell.get("crack_type", "single")
        type_counts[crack_type] = type_counts.get(crack_type, 0) + 1
        if size_rank.get(cell.get("crack_size"), 0) >= size_rank.get(largest, 0):
            largest = cell.get("crack_size")
            largest_label = cell.get("crack_size_label") or range_to_micro_macro_label(
                cell.get("crack_size_range", "")
            )
        total_loss += float(cell.get("power_loss_raw", 0.0))

    primary_type = max(type_counts, key=type_counts.get)
    affected_ratio = len(defect_cells) / float(max(1, len(cell_results)))
    panel_loss = min(45.0, total_loss * (0.65 + affected_ratio))
    return {
        "defect_type": CRACK_TYPE_DISPLAY.get(primary_type, primary_type),
        "crack_size": f"{largest.capitalize()} - {largest_label}",
        "power_loss": f"{panel_loss:.2f}%",
        "defective_cell_count": len(defect_cells),
        "cell_ids": ", ".join(cell["name"] for cell in defect_cells),
    }


def _draw_cell_label(img, text: str, x: int, y: int, color=(255, 255, 255),
                     fill=(0, 0, 0), scale: float = 0.42):
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x = max(2, min(x, w - tw - 8))
    y = max(th + 4, min(y, h - 4))
    cv2.rectangle(img, (x, y - th - 5), (x + tw + 6, y + 4), fill, -1)
    cv2.putText(img, text, (x + 3, y), font, scale, color, thickness, cv2.LINE_AA)


def _short_crack_type(crack_type: str) -> str:
    return {
        "single": "S",
        "cross": "X",
        "dendritic": "D",
        "cell_piercing": "CP",
        "breakage": "B",
    }.get(crack_type, "H")


def _short_size(size_class: str) -> str:
    return {"small": "Sm", "medium": "Md", "large": "Lg"}.get(size_class, "OK")


def draw_structured_detail_map(pil_img: Image.Image, cell_results: list,
                               field: str = "type") -> Image.Image:
    img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    dense_grid = len(cell_results) > 24
    for cell in cell_results:
        x1, y1, x2, y2 = [int(v) for v in cell["bbox"]]
        is_defect = cell.get("is_defect", False)
        color = (54, 211, 153) if not is_defect else (52, 152, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        if not is_defect:
            if not dense_grid:
                _compact_cell_label(img, f"R{cell['row']}C{cell['col']} OK", x1, y1, x2, y2, (230, 255, 235))
            continue

        cell_name = f"R{cell['row']}C{cell['col']}"
        cell_w = max(1, x2 - x1)
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        radius = max(10, min(cell_w, max(1, y2 - y1)) // 3)
        cv2.circle(img, (cx, cy), radius, (0, 0, 255), 2, cv2.LINE_AA)
        if field == "size":
            detail = str(cell.get("crack_size") or "large").lower()
            range_label = str(
                cell.get("crack_size_label")
                or range_to_micro_macro_label(cell.get("crack_size_range") or "")
            )
            range_label = range_label.replace(" um", "um").replace(" mm", "mm")
            if cell_w < 92 and len(range_label) > 9:
                range_label = range_label.replace("spread", "").strip()
                if len(range_label) > 9:
                    range_label = _short_size(cell.get("crack_size"))
            _center_cell_label(img, [cell_name, detail, range_label], x1, y1, x2, y2, (245, 245, 245))
        else:
            detail = str(cell.get("crack_type_label") or "defect")
            detail = detail.replace("cell-piercing", "cell piercing")
            if cell_w < 66 and len(detail) > 10:
                words = detail.split()
                label_lines = [cell_name] + words
            else:
                label_lines = [cell_name, detail]
            _center_cell_label(img, label_lines, x1, y1, x2, y2, (245, 245, 245))
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def _single_cell_bbox(pil_img: Image.Image, cam=None):
    w, h = pil_img.size
    if cam is not None:
        cam_r = cv2.resize(cam, (w, h))
        mask = (cam_r >= max(0.42, float(np.percentile(cam_r, 84)))).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = [c for c in contours if cv2.contourArea(c) > max(16, w * h * 0.004)]
        if contours:
            x, y, bw, bh = cv2.boundingRect(max(contours, key=cv2.contourArea))
            pad = max(6, min(w, h) // 28)
            return [
                max(0, x - pad),
                max(0, y - pad),
                min(w - 1, x + bw + pad),
                min(h - 1, y + bh + pad),
            ]

    return [max(4, w // 8), max(4, h // 8), min(w - 4, w * 7 // 8), min(h - 4, h * 7 // 8)]


def draw_single_cell_detail_map(pil_img: Image.Image, result: dict, crack_detail: dict,
                                cam=None, field: str = "type") -> Image.Image:
    img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    is_defect = result.get("is_defect", False)
    if is_defect:
        x1, y1, x2, y2 = _single_cell_bbox(pil_img, cam)
        color = (40, 230, 40) if field == "size" else (0, 255, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        if field == "size":
            label = crack_detail.get("crack_size_label") or range_to_micro_macro_label(
                crack_detail.get("crack_size_range", crack_detail.get("crack_size", "size"))
            )
        else:
            label = crack_detail.get("crack_type_label", "crack")
        _draw_cell_label(img, label, x1 + 8, max(24, y1 + 22), (25, 25, 25), color, 0.52)
    else:
        label = "Flawless" if field == "type" else "No crack"
        _draw_cell_label(img, label, 18, 38, (25, 25, 25), (0, 255, 255), 0.55)
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


# ══════════════════════════════════════════════════════════
#  QUALITY CHECK
# ══════════════════════════════════════════════════════════
def check_quality(pil_img):
    import numpy as _np; import cv2 as _cv2
    gray       = _cv2.cvtColor(_np.array(pil_img.convert("RGB")), _cv2.COLOR_RGB2GRAY)
    blur_score = float(_cv2.Laplacian(gray, _cv2.CV_64F).var())
    brightness = float(gray.mean())
    is_blurry  = blur_score < BLUR_THRESHOLD
    is_dark    = brightness < 40.0
    warnings   = []
    if is_blurry:
        warnings.append(f"⚠️ Blurry image (score:{blur_score:.1f})")
    if is_dark:
        warnings.append(f"⚠️ Dark image (brightness:{brightness:.1f})")
    return {
        "is_ok":not is_blurry and not is_dark,
        "warnings":warnings, "blur_score":round(blur_score,2),
        "brightness":round(brightness,2),
        "is_blurry":is_blurry, "is_dark":is_dark,
    }


# ══════════════════════════════════════════════════════════
#  FULL PIPELINE (standalone use)
# ══════════════════════════════════════════════════════════
def run_full_pipeline(pil_image, image_name, model, class_names,
                      save_history=True, username="system"):
    quality              = check_quality(pil_image)
    tensor               = preprocess(pil_image).unsqueeze(0).to(DEVICE)
    gc                   = GradCAM(model)
    cam, pred_idx, probs = gc.generate(tensor)
    overlay              = apply_heatmap(pil_image, cam)
    result               = apply_local_blank_override(
        analyze_local_prediction(probs, class_names),
        pil_image,
    )
    if save_history:
        save_to_history(image_name, result, username=username)   # ★ pass username
        print(f"[INFO] History saved → {image_name} | "
              f"{result['label']} | {result['confidence_pct']} | "
              f"{result['severity']} | user: {username}")
    return {"quality":quality, "result":result,
            "overlay":overlay, "probs":probs, "cam":cam}


# ══════════════════════════════════════════════════════════
#  SAVE RESULT IMAGE
# ══════════════════════════════════════════════════════════
def save_result_image(pil_image, overlay, result, image_name):
    import matplotlib.pyplot as plt, matplotlib.gridspec as gridspec
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, f"{Path(image_name).stem}.png")
    fig = plt.figure(figsize=(12,4)); fig.patch.set_facecolor("#070710")
    gs  = gridspec.GridSpec(1,3,figure=fig,wspace=0.25)
    for i,(im,t) in enumerate([(pil_image,"Original"),(overlay,"Grad-CAM")]):
        ax = fig.add_subplot(gs[i]); ax.imshow(im)
        ax.set_title(t,color="white",fontsize=9); ax.axis("off")
    ax3 = fig.add_subplot(gs[2]); ax3.set_facecolor("#0d0d1c"); ax3.axis("off")
    ax3.text(0.5,0.78,result["label"],ha="center",transform=ax3.transAxes,
             color=result["color_hex"],fontsize=14,fontweight="bold")
    ax3.text(0.5,0.58,f"Conf: {result['confidence_pct']}",ha="center",
             transform=ax3.transAxes,color="white",fontsize=9)
    ax3.text(0.5,0.42,f"Severity: {result['severity']}",ha="center",
             transform=ax3.transAxes,color=result["color_hex"],fontsize=9)
    ax3.text(0.5,0.22,result["recommendation"],ha="center",
             transform=ax3.transAxes,color="#7070a0",fontsize=7,wrap=True)
    plt.savefig(out,dpi=120,bbox_inches="tight",facecolor=fig.get_facecolor())
    plt.close(); print(f"[INFO] Result saved → {out}"); return out


# ══════════════════════════════════════════════════════════
#  PRINT REPORT
# ══════════════════════════════════════════════════════════
def print_full_report(output, image_name):
    q, res = output["quality"], output["result"]
    sep = "═"*55
    print(f"\n{sep}\n  FULL ANALYSIS — {Path(image_name).name}\n{sep}")
    print(f"\n  IMAGE QUALITY")
    print(f"  Blur score : {q['blur_score']}  "
          f"({'⚠ BLURRY' if q['is_blurry'] else '✓ SHARP'})")
    print(f"  Brightness : {q['brightness']}  "
          f"({'⚠ DARK' if q['is_dark'] else '✓ OK'})")
    for w in q["warnings"]: print(f"  {w}")
    print(f"\n  PREDICTION")
    print(f"  Label      : {res['label']}")
    print(f"  Confidence : {res['confidence_pct']}")
    for cls, score in res["all_scores"].items():
        print(f"  {cls:12s}: {score}")
    print(f"\n  SEVERITY & ACTION")
    print(f"  Severity   : {res['severity_emoji']} {res['severity']}")
    print(f"  Action     : {res['action']}")
    print(f"  → {res['recommendation']}")
    print(sep)


# ══════════════════════════════════════════════════════════
#  ★ FLASK HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════
_model       = None
_class_names = None
_industrial_model = None
_industrial_class_names = None
_industrial_detector_model = None
_industrial_detector_class_names = None


def load_pipeline_model():
    global _model, _class_names
    if _model is None:
        _model, _class_names, _ = load_checkpoint(MODEL_PATH, DEVICE)
        print(f"[INFO] Flask model loaded on {DEVICE}")
    return _model, _class_names


def load_industrial_pipeline_model():
    global _industrial_model, _industrial_class_names
    if _industrial_model is None:
        if not Path(INDUSTRIAL_MODEL_PATH).exists():
            raise FileNotFoundError(
                f"{INDUSTRIAL_MODEL_PATH} not found. Run train_industrial_model.py first."
            )
        _industrial_model, _industrial_class_names, _ = load_checkpoint(
            INDUSTRIAL_MODEL_PATH, DEVICE
        )
        print(f"[INFO] Industrial Flask model loaded on {DEVICE}")
    return _industrial_model, _industrial_class_names


def load_industrial_detector_model():
    global _industrial_detector_model, _industrial_detector_class_names
    if not Path(INDUSTRIAL_DETECTOR_PATH).exists():
        return None, None
    if _industrial_detector_model is None:
        from train_industrial_detector import load_detector_checkpoint

        _industrial_detector_model, _industrial_detector_class_names, _ = load_detector_checkpoint(
            INDUSTRIAL_DETECTOR_PATH,
            DEVICE,
        )
        print(f"[INFO] Industrial detector loaded on {DEVICE}")
    return _industrial_detector_model, _industrial_detector_class_names


def detect_industrial_with_faster_rcnn(pil_img: Image.Image) -> list:
    detector, detector_classes = load_industrial_detector_model()
    if detector is None:
        return []

    from train_industrial_detector import run_detector_inference

    detections = run_detector_inference(
        pil_img,
        detector,
        class_names=detector_classes,
        device=DEVICE,
    )
    for index, detection in enumerate(detections, 1):
        detection["id"] = index
        detection["source"] = "faster_rcnn"
        detection["label"] = _industrial_label(detection.get("defect_type", detection.get("label", "Defect")))
        detection.update(width_px_to_size(detection.get("width_px", 1)))
    return detections


def pil_to_base64(pil_img: Image.Image, fmt: str = "PNG") -> str:
    buffer = io.BytesIO()
    pil_img.save(buffer, format=fmt)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


def classify_panel_grid_cells(pil_image: Image.Image, rows: int, cols: int,
                              panel_id: str, string_id: str) -> list:
    model, class_names = load_pipeline_model()
    cells, _ = split_panel_image(pil_image, rows=rows, cols=cols, method="grid")
    tensors = torch.stack([preprocess(cell.image) for cell in cells]).to(DEVICE)

    with torch.no_grad():
        outputs = model(tensors)
        probs_batch = F.softmax(outputs, dim=1).detach().cpu().numpy()

    results = []
    for cell, probs in zip(cells, probs_batch):
        result = apply_local_blank_override(
            analyze_local_prediction(probs, class_names),
            cell.image,
        )
        name = f"R{cell.row + 1}C{cell.col + 1}"
        crack_detail = estimate_local_crack_detail(
            cell.image,
            float(result["confidence"]),
            result["is_defect"],
        )
        results.append({
            "row": cell.row + 1,
            "col": cell.col + 1,
            "name": name,
            "panel_id": panel_id,
            "string_id": string_id,
            "full_id": f"{panel_id} / {string_id} → Cell {name}",
            "prediction": result["label"],
            "confidence": result["confidence_pct"],
            "confidence_raw": float(result["confidence"]),
            "severity": result["severity"],
            "status": "Defect" if result["is_defect"] else "Non-Defect",
            "is_defect": result["is_defect"],
            "bbox": cell.bbox,
            "crack_type": crack_detail["crack_type"],
            "crack_type_label": crack_detail["crack_type_label"],
            "crack_size": crack_detail["crack_size"],
            "crack_size_range": crack_detail["crack_size_range"],
            "crack_size_label": crack_detail["crack_size_label"],
            "power_loss": f"{crack_detail['power_loss']:.2f}%",
            "power_loss_raw": crack_detail["power_loss"],
            "features": crack_detail["features"],
        })
    return results


def run_flask_pipeline(pil_image: Image.Image, image_name: str,
                       save_hist: bool = True,
                       username: str = "system",
                       rows: int = 0,
                       cols: int = 0,
                       panel_id: str = "",
                       string_id: str = "") -> dict:
    """
    Flask-compatible pipeline.
    ★ Now accepts username to track who ran the analysis.

    Called by server.py → POST /api/analyze
    """
    try:
        model, class_names = load_pipeline_model()

        output  = run_full_pipeline(
            pil_image, image_name, model, class_names,
            save_history=False,
            username=username,           # ★ pass username
        )
        result  = output["result"]
        quality = output["quality"]
        overlay = output["overlay"]
        hotspot = None
        cell_hotspots = []
        defect_type_map = None
        crack_size_map = None

        if rows > 0 and cols > 0:
            panel_id = panel_id or Path(image_name).stem
            string_id = string_id or "String_A"
            cell_results = classify_panel_grid_cells(pil_image, rows, cols, panel_id, string_id)
            cell_hotspots = [cell for cell in cell_results if cell["is_defect"]]
            grid_metrics = summarize_local_grid_metrics(cell_results)

            hotspot = find_hotspot_cell(output["cam"], rows, cols)
            if hotspot:
                hotspot["panel_id"] = panel_id
                hotspot["string_id"] = string_id
                hotspot["full_id"] = (
                    f"{hotspot['panel_id']} / {hotspot['string_id']} → Cell {hotspot['name']}"
                )
                hotspot["status"] = "Defect" if result["is_defect"] else "Hotspot"

            if cell_hotspots:
                overlay = annotate_cells_on_image(overlay, rows, cols, cell_hotspots, "#ff4444")
                cell_confidence = max(float(cell.get("confidence_raw", 0.0)) for cell in cell_hotspots)
                severity_info = get_severity(cell_confidence, True)
                result.update({
                    "label": "Defect",
                    "confidence": cell_confidence,
                    "confidence_pct": f"{cell_confidence * 100:.2f}%",
                    "is_defect": True,
                    "all_scores": {
                        "Defect": f"{cell_confidence * 100:.2f}%",
                        "Non-Defect": f"{(1.0 - cell_confidence) * 100:.2f}%",
                    },
                    **severity_info,
                })
                result["recommendation"] = (
                    f"{len(cell_hotspots)} defective cell(s) found in grid - inspect marked R/C locations"
                )
                result["action"] = "INSPECT" if cell_confidence < 0.80 else "REPLACE"
            elif hotspot:
                overlay = annotate_cell_on_image(overlay, rows, cols, hotspot, result["color_hex"])

            result["panel_id"] = panel_id
            result["string_id"] = string_id
            result["pipeline"] = "Local (Residential) Structured"
            result["cell_ids"] = grid_metrics["cell_ids"]
            result["defective_cell_count"] = grid_metrics["defective_cell_count"]
            result["defect_type"] = grid_metrics["defect_type"]
            result["crack_size"] = grid_metrics["crack_size"]
            result["power_loss"] = grid_metrics["power_loss"]
            defect_type_map = draw_structured_detail_map(pil_image, cell_results, "type")
            crack_size_map = draw_structured_detail_map(pil_image, cell_results, "size")
        else:
            crack_detail = estimate_local_crack_detail(
                pil_image,
                float(result["confidence"]),
                result["is_defect"],
            )
            result["pipeline"] = "Local (Residential)"
            result["panel_id"] = ""
            result["string_id"] = ""
            result["cell_ids"] = ""
            result["defective_cell_count"] = 1 if result["is_defect"] else 0
            result["defect_type"] = crack_detail["crack_type_label"] if result["is_defect"] else ""
            result["crack_size"] = (
                f"{crack_detail['crack_size'].capitalize()} - {crack_detail['crack_size_label']}"
                if result["is_defect"] else "None"
            )
            result["power_loss"] = f"{crack_detail['power_loss']:.2f}%"
            defect_type_map = draw_single_cell_detail_map(
                pil_image,
                result,
                crack_detail,
                output["cam"],
                "type",
            )
            crack_size_map = draw_single_cell_detail_map(
                pil_image,
                result,
                crack_detail,
                output["cam"],
                "size",
            )

        if save_hist:
            save_to_history(image_name, result, username=username)

        original_b64 = pil_to_base64(pil_image)
        heatmap_b64  = pil_to_base64(overlay)

        return {
            "success"        : True,
            "prediction"     : result["label"],
            "confidence"     : result["confidence_pct"],
            "confidence_raw" : float(result["confidence"]),
            "severity"       : result["severity"],
            "severity_emoji" : result["severity_emoji"],
            "action"         : result["action"],
            "recommendation" : result["recommendation"],
            "color_hex"      : result["color_hex"],
            "all_scores"     : result["all_scores"],
            "is_defect"      : result["is_defect"],
            "quality"        : {
                "is_ok"     : quality["is_ok"],
                "blur_score": quality["blur_score"],
                "brightness": quality["brightness"],
                "is_blurry" : quality["is_blurry"],
                "is_dark"   : quality["is_dark"],
                "warnings"  : quality["warnings"],
            },
            "original_b64"   : original_b64,
            "heatmap_b64"    : heatmap_b64,
            "image_name"     : Path(image_name).name,
            "analyzed_by"    : username,
            "cell_hotspot"   : hotspot,
            "cell_hotspots"  : cell_hotspots,
            "defective_cell_count": result.get("defective_cell_count", len(cell_hotspots)),
            "defect_type"    : result.get("defect_type", ""),
            "crack_size"     : result.get("crack_size", "None"),
            "power_loss"     : result.get("power_loss", "0.00%"),
            "defect_type_map_b64": pil_to_base64(defect_type_map) if defect_type_map else "",
            "crack_size_map_b64": pil_to_base64(crack_size_map) if crack_size_map else "",
        }

    except Exception as e:
        print(f"[ERROR] Flask pipeline failed: {e}")
        return {"success": False, "error": str(e)}


def run_industrial_pipeline(pil_image: Image.Image, image_name: str,
                            save_hist: bool = True,
                            username: str = "system") -> dict:
    """
    Raw EL industrial pipeline:
    Stage 1 uses the dedicated industrial binary model. Stage 2 uses the
    Faster R-CNN detector when industrial_detector.pth exists, otherwise it
    falls back to the existing CV/Grad-CAM region approximation.
    """
    try:
        model, class_names = load_industrial_pipeline_model()
        quality = check_quality(pil_image)
        tensor = preprocess(pil_image).unsqueeze(0).to(DEVICE)
        gc = GradCAM(model)
        cam, _, probs = gc.generate(tensor)
        overlay = apply_heatmap(pil_image, cam)
        result = analyze_industrial_prediction(probs, class_names, pil_image)
        result["panel_id"] = ""
        result["string_id"] = ""
        result["cell_ids"] = ""

        detection_source = "skipped"
        regions = []
        if result["is_defect"]:
            if Path(INDUSTRIAL_DETECTOR_PATH).exists():
                try:
                    regions = detect_industrial_with_faster_rcnn(pil_image)
                    detection_source = "faster_rcnn" if regions else "faster_rcnn_empty"
                except Exception as detector_error:
                    print(f"[WARN] Industrial detector unavailable, using CV fallback: {detector_error}")
                    regions = detect_industrial_regions(
                        pil_image,
                        cam,
                        result.get("defect_type", ""),
                        float(result["confidence"]),
                    )
                    detection_source = "cv_fallback"
            else:
                regions = detect_industrial_regions(
                    pil_image,
                    cam,
                    result.get("defect_type", ""),
                    float(result["confidence"]),
                )
                detection_source = "cv_fallback"
        label_map = draw_industrial_label_map(pil_image, regions, result["is_defect"])
        measurement_map = draw_industrial_measurement_map(pil_image, regions, result["is_defect"])
        if result["is_defect"] and regions:
            largest_region = max(regions, key=lambda item: item.get("size_um", 0.0))
            result["crack_size"] = largest_region.get("size_label", "Micro")
            result["measurement_note"] = largest_region.get("calibration", "")

        if save_hist:
            save_to_history(image_name, result, username=username)

        return {
            "success": True,
            "pipeline": "Industrial",
            "prediction": result["label"],
            "confidence": result["confidence_pct"],
            "confidence_raw": float(result["confidence"]),
            "severity": result["severity"],
            "severity_emoji": result["severity_emoji"],
            "action": result["action"],
            "recommendation": result["recommendation"],
            "color_hex": result["color_hex"],
            "all_scores": result["all_scores"],
            "is_defect": result["is_defect"],
            "defect_type": result.get("defect_type", ""),
            "defect_type_confidence": result.get("defect_type_confidence", ""),
            "crack_size": result.get("crack_size", "None"),
            "measurement_note": result.get("measurement_note", ""),
            "power_loss": result.get("power_loss", "0.00%"),
            "industrial_features": result.get("industrial_features", {}),
            "industrial_regions": regions,
            "detection_source": detection_source,
            "quality": {
                "is_ok": quality["is_ok"],
                "blur_score": quality["blur_score"],
                "brightness": quality["brightness"],
                "is_blurry": quality["is_blurry"],
                "is_dark": quality["is_dark"],
                "warnings": quality["warnings"],
            },
            "original_b64": pil_to_base64(pil_image),
            "heatmap_b64": pil_to_base64(overlay),
            "attention_b64": pil_to_base64(label_map),
            "feature_b64": pil_to_base64(measurement_map),
            "image_name": Path(image_name).name,
            "analyzed_by": username,
        }
    except Exception as e:
        print(f"[ERROR] Industrial pipeline failed: {e}")
        return {"success": False, "error": str(e)}


def analyze_panel_cells(
    pil_image: Image.Image,
    image_name: str,
    rows: int = 6,
    cols: int = 10,
    method: str = "grid",
    resize_before_split: bool = False,
) -> dict:
    """
    Splits a full solar panel into cells, classifies every cell with the
    existing cell-level model, and returns a row/column defect map.
    """
    try:
        model, class_names = load_pipeline_model()
        resize_to = (600, 1000) if resize_before_split else None
        cells, used_method = split_panel_image(
            pil_image,
            rows=rows,
            cols=cols,
            method=method,
            resize_to=resize_to,
        )

        tensors = torch.stack([preprocess(cell.image) for cell in cells]).to(DEVICE)
        cell_results = []
        with torch.no_grad():
            outputs = model(tensors)
            probs_batch = F.softmax(outputs, dim=1).detach().cpu().numpy()

        for cell, probs in zip(cells, probs_batch):
            result = apply_local_blank_override(
                analyze_local_prediction(probs, class_names),
                cell.image,
            )
            crack_detail = estimate_local_crack_detail(
                cell.image,
                float(result["confidence"]),
                result["is_defect"],
            )
            cell_results.append({
                "row": cell.row + 1,
                "col": cell.col + 1,
                "name": f"R{cell.row + 1}C{cell.col + 1}",
                "prediction": result["label"],
                "confidence": result["confidence_pct"],
                "confidence_raw": float(result["confidence"]),
                "severity": result["severity"],
                "action": result["action"],
                "is_defect": result["is_defect"],
                "bbox": cell.bbox,
                "crack_type": crack_detail["crack_type"],
                "crack_type_label": crack_detail["crack_type_label"],
                "crack_size": crack_detail["crack_size"],
                "crack_size_range": crack_detail["crack_size_range"],
                "crack_size_label": crack_detail["crack_size_label"],
                "power_loss": f"{crack_detail['power_loss']:.2f}%",
                "power_loss_raw": crack_detail["power_loss"],
            })

        defect_cells = [r for r in cell_results if r["is_defect"]]
        overlay = draw_cell_overlay(pil_image, cells, cell_results)
        defect_type_map = draw_structured_detail_map(pil_image, cell_results, "type")
        crack_size_map = draw_structured_detail_map(pil_image, cell_results, "size")
        grid_metrics = summarize_local_grid_metrics(cell_results)

        return {
            "success": True,
            "pipeline": "Local (Residential) Structured",
            "image_name": Path(image_name).name,
            "rows": rows,
            "cols": cols,
            "cell_count": len(cell_results),
            "method_requested": method,
            "method_used": used_method,
            "resize_before_split": resize_before_split,
            "defect_count": len(defect_cells),
            "nondefect_count": len(cell_results) - len(defect_cells),
            "defect_type": grid_metrics["defect_type"],
            "crack_size": grid_metrics["crack_size"],
            "power_loss": grid_metrics["power_loss"],
            "defect_cells": [
                {
                    "row": r["row"],
                    "col": r["col"],
                    "confidence": r["confidence"],
                    "severity": r["severity"],
                    "crack_type": r["crack_type_label"],
                    "crack_size": r["crack_size"],
                    "crack_size_range": r["crack_size_range"],
                    "power_loss": r["power_loss"],
                }
                for r in defect_cells
            ],
            "cells": cell_results,
            "overlay_b64": pil_to_base64(overlay),
            "defect_type_map_b64": pil_to_base64(defect_type_map),
            "crack_size_map_b64": pil_to_base64(crack_size_map),
        }
    except Exception as e:
        print(f"[ERROR] Panel cell analysis failed: {e}")
        return {"success": False, "error": str(e)}


# ══════════════════════════════════════════════════════════
#  MAIN — standalone (unchanged)
# ══════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser()
    group  = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=str)
    group.add_argument("--auto",  action="store_true")
    args = parser.parse_args()

    if args.auto:
        imgs       = list((Path(DATASET_DIR)/"test").rglob("*.png")) + \
                     list((Path(DATASET_DIR)/"test").rglob("*.jpg"))
        image_path = str(random.choice(imgs))
        print(f"[INFO] Auto-selected: {image_path}")
    else:
        image_path = args.image

    model, class_names, _ = load_checkpoint(MODEL_PATH, DEVICE)
    pil_image             = Image.open(image_path).convert("RGB")
    output                = run_full_pipeline(
        pil_image, image_path, model, class_names,
        save_history=True, username="system")
    print_full_report(output, image_path)
    save_result_image(pil_image, output["overlay"], output["result"], image_path)


if __name__ == "__main__":
    main()
