import base64
import io
import threading

import cv2
import numpy as np
from PIL import Image

_MODEL = None
_MODEL_LOCK = threading.Lock()


def _get_model():
    global _MODEL
    if _MODEL is None:
        with _MODEL_LOCK:
            if _MODEL is None:
                from ultralytics import YOLO

                _MODEL = YOLO("yolov8n-seg.pt")
    return _MODEL


def _decode_image(image_b64):
    if not image_b64 or not isinstance(image_b64, str):
        raise ValueError("image is required")
    if "," in image_b64:
        image_b64 = image_b64.split(",", 1)[1]
    raw = base64.b64decode(image_b64)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    return np.array(img)


def _detect_contrast_blobs(img_rgb, rows, cols):
    """Detect solid foreground obstacles that differ from the dominant floor/surface color,
    ignoring thin tile grout lines via morphological opening."""
    h, w = img_rgb.shape[:2]
    blurred = cv2.GaussianBlur(img_rgb, (7, 7), 0)
    lab = cv2.cvtColor(blurred, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Dominant surface color (median across image)
    median_lab = np.median(lab.reshape(-1, 3), axis=0)
    diff = np.linalg.norm(lab - median_lab, axis=2)

    # Adaptive threshold: at least 26 LAB units, or 2.2x MAD above median diff
    med_diff = float(np.median(diff))
    mad = float(np.median(np.abs(diff - med_diff)))
    thresh = max(26.0, med_diff + 2.8 * max(mad, 4.0))

    fg = (diff > thresh).astype(np.uint8) * 255
    # Remove thin lines (tile grout) & noise, keep solid object blobs
    k_size = max(5, min(h, w) // 40)
    if k_size % 2 == 0:
        k_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    fg_clean = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
    fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_CLOSE, kernel)

    hit_cells = []
    for r in range(rows):
        for c in range(cols):
            if (r == 0 and c == 0) or (r == rows - 1 and c == cols - 1):
                continue
            y0, y1 = int(r * h / rows), int((r + 1) * h / rows)
            x0, x1 = int(c * w / cols), int((c + 1) * w / cols)
            cell = fg_clean[y0:y1, x0:x1]
            if cell.size > 0 and float(np.mean(cell > 0)) >= 0.14:
                hit_cells.append([r, c])
    return hit_cells


def detect_obstacles(image_b64, rows=5, cols=5, conf=0.15):
    """Run hybrid YOLOv8n-seg + floor-contrast obstacle detection and map onto a rows x cols RL grid."""
    rows = max(3, min(8, int(rows)))
    cols = max(3, min(8, int(cols)))
    img = _decode_image(image_b64)
    h, w = img.shape[:2]

    model = _get_model()
    results = model.predict(img, conf=float(conf), verbose=False)

    grid = [["." for _ in range(cols)] for _ in range(rows)]
    grid[0][0] = "S"
    grid[rows - 1][cols - 1] = "G"

    detections = []
    if results:
        res = results[0]
        names = res.names or {}
        boxes = res.boxes
        masks = res.masks
        if boxes is not None and len(boxes) > 0:
            cell_h = h / float(rows)
            cell_w = w / float(cols)
            mask_data = masks.data.cpu().numpy() if masks is not None and masks.data is not None else None

            for idx in range(len(boxes)):
                cls_id = int(boxes.cls[idx].item())
                label = str(names.get(cls_id, f"object_{cls_id}"))
                score = float(boxes.conf[idx].item())
                x1, y1, x2, y2 = [float(v) for v in boxes.xyxy[idx].tolist()]

                hit_cells = []
                if mask_data is not None and idx < len(mask_data):
                    m = mask_data[idx]
                    mh, mw = m.shape[:2]
                    for r in range(rows):
                        for c in range(cols):
                            if (r == 0 and c == 0) or (r == rows - 1 and c == cols - 1):
                                continue
                            mr0 = int(r * mh / rows)
                            mr1 = max(mr0 + 1, int((r + 1) * mh / rows))
                            mc0 = int(c * mw / cols)
                            mc1 = max(mc0 + 1, int((c + 1) * mw / cols))
                            cell_mask = m[mr0:mr1, mc0:mc1]
                            if cell_mask.size > 0 and float(np.mean(cell_mask > 0.5)) >= 0.16:
                                grid[r][c] = "H"
                                hit_cells.append([r, c])
                else:
                    for r in range(rows):
                        for c in range(cols):
                            if (r == 0 and c == 0) or (r == rows - 1 and c == cols - 1):
                                continue
                            cx1, cy1 = c * cell_w, r * cell_h
                            cx2, cy2 = (c + 1) * cell_w, (r + 1) * cell_h
                            ix = max(0.0, min(x2, cx2) - max(x1, cx1))
                            iy = max(0.0, min(y2, cy2) - max(y1, cy1))
                            if (ix * iy) / max(1.0, cell_w * cell_h) >= 0.18:
                                grid[r][c] = "H"
                                hit_cells.append([r, c])

                if hit_cells:
                    detections.append({
                        "label": label,
                        "confidence": round(score, 3),
                        "bbox": [round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4)],
                        "cells": hit_cells,
                    })

    # Hybrid floor-contrast detector catches non-COCO / top-down objects (e.g., dark mouse, box, shoe)
    contrast_cells = _detect_contrast_blobs(img, rows, cols)
    new_contrast_cells = []
    for r, c in contrast_cells:
        if grid[r][c] == ".":
            grid[r][c] = "H"
            new_contrast_cells.append([r, c])
    if new_contrast_cells:
        detections.append({
            "label": "foreground obstacle",
            "confidence": 0.90,
            "cells": new_contrast_cells,
        })

    return {
        "grid": ["".join(r) for r in grid],
        "detections": detections,
        "model": "yolov8n-seg + contrast",
    }
