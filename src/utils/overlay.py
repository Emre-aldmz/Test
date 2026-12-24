"""
    Optional visualisation for demos (Draw Overlay = Enable). No SDK imports.
"""

import numpy as np
import cv2

from .geometry import WRISTS

ZONE_COLORS = {"shelf": (255, 180, 0), "checkout": (0, 200, 0), "exit": (0, 0, 255)}
STATE_COLORS = {"idle": (200, 200, 200), "inShelf": (255, 180, 0), "withProduct": (0, 215, 255), "inConcealment": (0, 0, 255)}
EVENT_COLORS = {"normal": (0, 200, 0), "candidate": (0, 215, 255), "verifying": (0, 140, 255), "suspect": (0, 100, 255), "alarm": (0, 0, 255)}
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def draw(image: np.ndarray, zones, persons, alarms_by_track, kp_conf: float, banners=()) -> np.ndarray:
    out = image.copy()
    scale = max(1.0, out.shape[1] / 1280.0)
    th = max(1, int(2 * scale))
    for z in zones:
        cv2.polylines(out, [z.polygon.astype(np.int32)], True, ZONE_COLORS.get(z.kind, (255, 255, 255)), th)

    for p in persons:
        b = p.get("boundingBox")
        kps = p.get("keyPoints") or []
        state = p.get("eventState", "normal")
        color = EVENT_COLORS.get(state, (0, 200, 0))
        for a, c in SKELETON:
            if a < len(kps) and c < len(kps) and (kps[a].get("confidence") or 1) >= kp_conf and (kps[c].get("confidence") or 1) >= kp_conf:
                cv2.line(out, (int(kps[a]["cx"]), int(kps[a]["cy"])), (int(kps[c]["cx"]), int(kps[c]["cy"])), (180, 180, 180), th)
        for hand, idx in WRISTS.items():
            if idx < len(kps) and (kps[idx].get("confidence") or 1) >= kp_conf:
                cv2.circle(out, (int(kps[idx]["cx"]), int(kps[idx]["cy"])), int(6 * scale),
                           STATE_COLORS.get(p.get("handState"), (200, 200, 200)), -1)
        if b:
            x1, y1 = int(b["left"]), int(b["top"])
            x2, y2 = int(b["left"] + b["width"]), int(b["top"] + b["height"])
            cv2.rectangle(out, (x1, y1), (x2, y2), color, th)
            label = f"ID {p.get('trackerID')} {p.get('handState')} {p.get('suspicionScore', 0):.2f}"
            alarm = alarms_by_track.get(p.get("trackerID"))
            if alarm:
                label = f"ID {p.get('trackerID')} {alarm['decision'].upper()} {alarm['confidence']:.2f}"
            _label(out, label, (x1, max(0, y1 - 6)), color, scale)
            if alarm and alarm.get("reason"):
                _label(out, _ascii(alarm["reason"])[:70], (x1, y2 + int(18 * scale)), color, scale * 0.8)
    # Alarms of people who have already left the picture.
    for i, alarm in enumerate(banners):
        _label(out, _ascii(f"ALARM - ID {alarm['trackerID']}: {alarm['reason']}")[:90],
               (int(10 * scale), int((30 + 34 * i) * scale)), EVENT_COLORS["alarm"], scale * 1.3)
    return out


def _label(img, text, org, color, scale):
    font, fs, th = cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, max(1, int(scale))
    (w, h), _ = cv2.getTextSize(text, font, fs, th)
    x, y = org
    cv2.rectangle(img, (x, y - h - 4), (x + w + 4, y + 2), color, -1)
    cv2.putText(img, text, (x + 2, y - 2), font, fs, (255, 255, 255), th, cv2.LINE_AA)


def _ascii(text: str) -> str:
    """OpenCV fonts have no Turkish glyphs."""
    table = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
    return text.translate(table).encode("ascii", "ignore").decode()
