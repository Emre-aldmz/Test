"""
    Rolling frame buffer, candidate clip extraction, face anonymisation and suspect highlight.
    No SDK imports.
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import cv2

from .geometry import face_box, bbox_xyxy

MAX_WIDTH = 640          # frames are stored downscaled; VLMs work at low resolution anyway
MAX_WIDTH_GRID = 960     # several cameras in one frame: each one gets only a part of the width
MAX_FRAMES = 600         # hard memory cap (P-18), ~20 s at 30 fps


@dataclass
class BufferedFrame:
    t: float
    image: np.ndarray                       # downscaled BGR
    scale: float                            # stored / original
    faces: List[Tuple[int, int, int, int]]  # in stored coordinates
    boxes: Dict[int, Tuple[float, float, float, float]] = field(default_factory=dict)


class FrameBuffer:
    def __init__(self, seconds: float, max_width: int = MAX_WIDTH):
        self.seconds = seconds
        self.max_width = max_width
        self.frames: deque = deque(maxlen=MAX_FRAMES)

    def push(self, t: float, image: np.ndarray, persons: List[dict], kp_conf: float):
        h, w = image.shape[:2]
        scale = min(1.0, self.max_width / float(w))
        small = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else image.copy()
        faces, boxes = [], {}
        for p in persons:
            box = bbox_xyxy(p)
            fb = face_box(p.get("keyPoints") or [], box, kp_conf)
            if fb:
                faces.append(tuple(int(v * scale) for v in fb))
            tid = p.get("trackerID")
            if box and tid is not None:
                boxes[int(tid)] = tuple(v * scale for v in box)
        self.frames.append(BufferedFrame(t, small, scale, faces, boxes))
        while self.frames and t - self.frames[0].t > self.seconds:
            self.frames.popleft()

    def clip(self, start: float, end: float, num_frames: int) -> List[BufferedFrame]:
        frames = [f for f in self.frames if start <= f.t <= end]
        if not frames:
            return []
        idx = np.linspace(0, len(frames) - 1, min(num_frames, len(frames))).round().astype(int)
        return [frames[i] for i in sorted(set(idx))]


def anonymize(image: np.ndarray, faces, method: str, strength: float) -> np.ndarray:
    out = image
    h, w = out.shape[:2]
    for x1, y1, x2, y2 in faces:
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        roi = out[y1:y2, x1:x2]
        if method == "Pixelate":
            cells = max(2, int(8 * (1.1 - strength)))
            small = cv2.resize(roi, (cells, cells), interpolation=cv2.INTER_LINEAR)
            out[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
        else:
            k = max(3, int(max(x2 - x1, y2 - y1) * strength) | 1)
            out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
    return out


def render_clip(frames: List[BufferedFrame], tracker_id: int, anonymize_cfg: Optional[Tuple[str, float]],
                highlight: bool, area: Optional[Tuple[float, float, float, float]] = None
                ) -> List[Tuple[float, np.ndarray]]:
    """
    Returns [(t, image)] ready for the VLM. Copies, never mutates the buffer.
    area: part of a grid image (fractions) that belongs to the suspect's camera; the rest is cut off.
    """
    out = []
    for f in frames:
        img = f.image.copy()
        if anonymize_cfg:
            img = anonymize(img, f.faces, anonymize_cfg[0], anonymize_cfg[1])
        if highlight and tracker_id in f.boxes:
            x1, y1, x2, y2 = (int(v) for v in f.boxes[tracker_id])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        if area:
            h, w = img.shape[:2]
            img = img[int(area[1] * h):int(area[3] * h), int(area[0] * w):int(area[2] * w)]
        out.append((f.t, img))
    return out
