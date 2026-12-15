"""
    Zone parsing and geometric helpers. No SDK imports, so the logic can be tested offline.
"""

import json
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import cv2

# COCO-17 keypoint indices produced by Yolo (Pose)
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHOULDER, R_SHOULDER = 5, 6
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
HEAD_POINTS = (NOSE, L_EYE, R_EYE, L_EAR, R_EAR)
WRISTS = {"left": L_WRIST, "right": R_WRIST}

Point = Tuple[float, float]


class Zone:
    """One drawn shape (polyline or box) converted to an image-space polygon."""

    def __init__(self, uid: str, kind: str, polygon: np.ndarray):
        self.uid = uid
        self.kind = kind
        self.polygon = polygon.astype(np.float32)

    def distance(self, point: Point) -> float:
        """Signed distance: positive inside, negative outside (cv2 convention)."""
        return float(cv2.pointPolygonTest(self.polygon, (float(point[0]), float(point[1])), True))

    def touches(self, point: Point, radius: float = 0.0) -> bool:
        return self.distance(point) >= -radius


def parse_zones(raw: Optional[str], kind: str, image_shape: Optional[Tuple[int, int]] = None) -> List[Zone]:
    """
    Parse the ROI widget value: {"polyLines": [{"uid", "points": [x0, y0, ...]}],
    "boxes": [{"uid", "x", "y", "width", "height"}], "config": {"canvasSize": {...}}}.
    Coordinates are scaled from the canvas to the image size when both are known.
    """
    if raw in (None, "", "{}"):
        return []
    data = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(data, dict):
        raise ValueError(f"{kind} zone value must be a JSON object, got {type(data).__name__}")

    sx = sy = 1.0
    canvas = (data.get("config") or {}).get("canvasSize") or {}
    if image_shape and canvas.get("width") and canvas.get("height"):
        h, w = image_shape[:2]
        sx, sy = w / float(canvas["width"]), h / float(canvas["height"])

    zones = []
    for i, poly in enumerate(data.get("polyLines") or []):
        pts = poly.get("points") or []
        if len(pts) < 6:
            continue
        arr = np.array(list(zip(pts[0::2], pts[1::2])), dtype=np.float32) * [sx, sy]
        zones.append(Zone(str(poly.get("uid", f"{kind}{i}")), kind, arr))
    for i, box in enumerate(data.get("boxes") or []):
        x, y, w, h = (float(box[k]) for k in ("x", "y", "width", "height"))
        arr = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float32) * [sx, sy]
        zones.append(Zone(str(box.get("uid", f"{kind}{i}")), kind, arr))
    return zones


def keypoint(kps: Sequence[dict], idx: int, min_conf: float) -> Optional[Point]:
    if not kps or idx >= len(kps):
        return None
    kp = kps[idx]
    conf = kp.get("confidence")
    if conf is not None and conf < min_conf:
        return None
    x, y = kp.get("cx"), kp.get("cy")
    if x is None or y is None or (x <= 0 and y <= 0):
        return None
    return float(x), float(y)


def bbox_xyxy(det: dict) -> Optional[Tuple[float, float, float, float]]:
    b = det.get("boundingBox")
    if not b:
        return None
    return b["left"], b["top"], b["left"] + b["width"], b["top"] + b["height"]


def circle_hits_box(center: Point, radius: float, box: Tuple[float, float, float, float]) -> bool:
    x1, y1, x2, y2 = box
    cx = min(max(center[0], x1), x2)
    cy = min(max(center[1], y1), y2)
    return (center[0] - cx) ** 2 + (center[1] - cy) ** 2 <= radius ** 2


def dist(a: Point, b: Point) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def midpoint(a: Point, b: Point) -> Point:
    return (a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0


def face_box(kps: Sequence[dict], body_box, min_conf: float) -> Optional[Tuple[int, int, int, int]]:
    """Face area estimated from head keypoints; falls back to the top of the body box."""
    pts = [p for p in (keypoint(kps, i, min_conf) for i in HEAD_POINTS) if p]
    if len(pts) >= 2:
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        cx, cy = float(np.mean(xs)), float(np.mean(ys))
        size = max(max(xs) - min(xs), max(ys) - min(ys)) * 1.8
        if body_box:
            size = max(size, (body_box[2] - body_box[0]) * 0.35)
    elif body_box:
        w = body_box[2] - body_box[0]
        cx, cy, size = (body_box[0] + body_box[2]) / 2.0, body_box[1] + w * 0.3, w * 0.6
    else:
        return None
    half = size / 2.0
    return int(cx - half), int(cy - half), int(cx + half), int(cy + half)
