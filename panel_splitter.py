from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


@dataclass
class CellCrop:
    row: int
    col: int
    image: Image.Image
    bbox: Tuple[int, int, int, int]


def _pil_to_cv(pil_image: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)


def _cv_to_pil(cv_image: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB))


def _prepare_image(
    pil_image: Image.Image,
    resize_to: Optional[Tuple[int, int]] = None,
) -> Tuple[np.ndarray, Tuple[float, float]]:
    img = _pil_to_cv(pil_image)
    if not resize_to:
        return img, (1.0, 1.0)

    original_h, original_w = img.shape[:2]
    target_w, target_h = resize_to
    resized = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)
    return resized, (original_w / target_w, original_h / target_h)


def split_image_to_grid(
    pil_image: Image.Image,
    rows: int = 6,
    cols: int = 10,
    resize_to: Optional[Tuple[int, int]] = None,
) -> List[CellCrop]:
    img, scale = _prepare_image(pil_image, resize_to)
    h, w = img.shape[:2]
    cells = []

    for row in range(rows):
        y1 = round(row * h / rows)
        y2 = round((row + 1) * h / rows)
        for col in range(cols):
            x1 = round(col * w / cols)
            x2 = round((col + 1) * w / cols)
            crop = img[y1:y2, x1:x2]
            bbox = (
                round(x1 * scale[0]),
                round(y1 * scale[1]),
                round(x2 * scale[0]),
                round(y2 * scale[1]),
            )
            cells.append(CellCrop(row, col, _cv_to_pil(crop), bbox))

    return cells


def _cluster_positions(values: List[int], tolerance: int) -> List[int]:
    if not values:
        return []
    values = sorted(values)
    clusters = [[values[0]]]
    for value in values[1:]:
        if value - clusters[-1][-1] <= tolerance:
            clusters[-1].append(value)
        else:
            clusters.append([value])
    return [int(round(sum(group) / len(group))) for group in clusters]


def _choose_boundaries(
    detected: List[int],
    size: int,
    expected_parts: int,
    tolerance: int,
) -> Optional[List[int]]:
    positions = [p for p in _cluster_positions(detected, tolerance) if 0 < p < size]
    target_inner = expected_parts - 1
    if len(positions) < target_inner:
        return None

    ideal = np.linspace(0, size, expected_parts + 1)[1:-1]
    chosen = []
    remaining = positions[:]
    for ideal_pos in ideal:
        nearest = min(remaining, key=lambda p: abs(p - ideal_pos))
        chosen.append(nearest)
        remaining.remove(nearest)

    boundaries = [0] + sorted(chosen) + [size]
    widths = np.diff(boundaries)
    if np.any(widths < size / expected_parts * 0.35):
        return None
    return boundaries


def _detect_hough_boundaries(
    img: np.ndarray,
    rows: int,
    cols: int,
) -> Optional[Tuple[List[int], List[int]]]:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    h, w = gray.shape
    min_len = max(30, min(h, w) // 4)

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=80,
        minLineLength=min_len,
        maxLineGap=max(8, min(h, w) // 30),
    )
    if lines is None:
        return None

    xs, ys = [], []
    for line in lines[:, 0]:
        x1, y1, x2, y2 = map(int, line)
        dx, dy = abs(x2 - x1), abs(y2 - y1)
        if dy > h * 0.35 and dx < w * 0.04:
            xs.append((x1 + x2) // 2)
        elif dx > w * 0.35 and dy < h * 0.04:
            ys.append((y1 + y2) // 2)

    x_bounds = _choose_boundaries(xs, w, cols, tolerance=max(8, w // 80))
    y_bounds = _choose_boundaries(ys, h, rows, tolerance=max(8, h // 80))
    if not x_bounds or not y_bounds:
        return None
    return x_bounds, y_bounds


def split_image_by_hough_grid(
    pil_image: Image.Image,
    rows: int = 6,
    cols: int = 10,
    resize_to: Optional[Tuple[int, int]] = None,
) -> Optional[List[CellCrop]]:
    img, scale = _prepare_image(pil_image, resize_to)
    bounds = _detect_hough_boundaries(img, rows, cols)
    if not bounds:
        return None

    x_bounds, y_bounds = bounds
    cells = []
    for row in range(rows):
        y1, y2 = y_bounds[row], y_bounds[row + 1]
        for col in range(cols):
            x1, x2 = x_bounds[col], x_bounds[col + 1]
            crop = img[y1:y2, x1:x2]
            bbox = (
                round(x1 * scale[0]),
                round(y1 * scale[1]),
                round(x2 * scale[0]),
                round(y2 * scale[1]),
            )
            cells.append(CellCrop(row, col, _cv_to_pil(crop), bbox))
    return cells


def split_panel_image(
    pil_image: Image.Image,
    rows: int = 6,
    cols: int = 10,
    method: str = "grid",
    resize_to: Optional[Tuple[int, int]] = None,
) -> Tuple[List[CellCrop], str]:
    method = (method or "grid").lower()
    if method in {"hough", "advanced", "method2"}:
        cells = split_image_by_hough_grid(pil_image, rows, cols, resize_to)
        if cells:
            return cells, "hough"
        return split_image_to_grid(pil_image, rows, cols, resize_to), "grid_fallback"

    return split_image_to_grid(pil_image, rows, cols, resize_to), "grid"


def draw_cell_overlay(
    pil_image: Image.Image,
    cells: List[CellCrop],
    cell_results: List[dict],
) -> Image.Image:
    img = _pil_to_cv(pil_image)
    for cell, result in zip(cells, cell_results):
        x1, y1, x2, y2 = cell.bbox
        is_defect = result.get("is_defect", False)
        color = (40, 40, 230) if is_defect else (70, 210, 80)
        label = f"R{cell.row + 1}C{cell.col + 1}"
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            img,
            label,
            (x1 + 6, y1 + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return _cv_to_pil(img)
