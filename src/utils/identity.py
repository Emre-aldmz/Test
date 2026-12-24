"""
    Keeps one person ID across the cameras of a grid image and across lost tracks.
    A new track is compared with recently seen people by clothing colour. No SDK imports.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import cv2

from .geometry import L_HIP, R_HIP, L_SHOULDER, R_SHOULDER, bbox_xyxy, keypoint

LAYOUTS = {"Single": (1, 1), "Grid1x2": (1, 2), "Grid2x2": (2, 2)}      # rows, columns
L_KNEE, R_KNEE = 13, 14
HUE_BINS, SAT_BINS, GREY_BINS = 12, 3, 8


class CameraGrid:
    def __init__(self, layout: str):
        self.rows, self.cols = LAYOUTS[layout]

    def cell(self, box, shape) -> int:
        """Camera index (row by row, from 0) that contains the centre of the box."""
        h, w = shape[:2]
        col = int((box[0] + box[2]) / 2.0 / w * self.cols)
        row = int((box[1] + box[3]) / 2.0 / h * self.rows)
        return min(max(row, 0), self.rows - 1) * self.cols + min(max(col, 0), self.cols - 1)

    def rect(self, cell: int) -> Tuple[float, float, float, float]:
        """Camera area as fractions of the image: x1, y1, x2, y2."""
        row, col = divmod(cell, self.cols)
        return col / self.cols, row / self.rows, (col + 1) / self.cols, (row + 1) / self.rows


def _histogram(img: np.ndarray) -> Optional[np.ndarray]:
    """Coloured pixels vote by hue/saturation, dark and grey ones (no reliable hue) by brightness."""
    if img.size < 3 * 64:
        return None
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.int32)
    coloured = (hsv[:, 1] > 60) & (hsv[:, 2] > 50)
    c, g = hsv[coloured], hsv[~coloured]
    hs = np.bincount((c[:, 0] * HUE_BINS // 180) * SAT_BINS + (c[:, 1] - 61) * SAT_BINS // 195,
                     minlength=HUE_BINS * SAT_BINS).astype(np.float32)
    grey = np.bincount(g[:, 2] * GREY_BINS // 256, minlength=GREY_BINS).astype(np.float32)
    grey = np.convolve(grey, [0.25, 0.5, 0.25], mode="same")     # cameras differ in exposure
    hist = np.concatenate([hs, grey])
    return hist / max(hist.sum(), 1.0)


def describe(frame: np.ndarray, person: dict, kp_conf: float) -> Optional[np.ndarray]:
    """(2, bins) clothing descriptor: upper body and upper legs. None if the body is not visible enough."""
    box = bbox_xyxy(person)
    kps = person.get("keyPoints") or []
    pts = {i: keypoint(kps, i, kp_conf) for i in (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, L_KNEE, R_KNEE)}
    shoulders = [pts[i] for i in (L_SHOULDER, R_SHOULDER) if pts[i]]
    hips = [pts[i] for i in (L_HIP, R_HIP) if pts[i]]
    knees = [pts[i] for i in (L_KNEE, R_KNEE) if pts[i]]
    if not box or not shoulders or not hips:
        return None
    centre = float(np.mean([p[0] for p in shoulders + hips]))
    half = max((box[2] - box[0]) * 0.18, 4.0)       # narrow strip: keeps the background out
    y_sh, y_hip = min(p[1] for p in shoulders), max(p[1] for p in hips)
    y_knee = max(p[1] for p in knees) if knees else y_hip + (y_hip - y_sh) * 0.8
    parts = []
    for y1, y2 in ((y_sh, y_hip), (y_hip, y_knee)):
        x1, x2 = int(max(centre - half, 0)), int(centre + half)
        hist = _histogram(frame[int(max(y1, 0)):int(max(y2, 0)), x1:x2])
        if hist is None:
            return None
        parts.append(hist)
    return np.stack(parts)


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Bhattacharyya coefficient, 0..1; the worse of upper body and legs decides half of it."""
    s = np.sqrt(a * b).sum(axis=1)
    return float(0.5 * s.min() + 0.5 * s.mean())


@dataclass
class Person:
    pid: int
    look: Optional[np.ndarray]
    last_seen: float
    last_cell: int
    exited: bool = False        # left the store; never matched to a new track


@dataclass
class Link:
    pid: int
    since: float
    last_seen: float
    created: bool               # this track created the person (it matched nobody at first)


class IdentityLinker:
    LINK_TTL = 5.0              # seconds a lost tracker ID is remembered
    SETTLE = 1.5                # a new person may still be merged with a known one for this long
    MAX_PEOPLE = 200

    def __init__(self, grid: CameraGrid, memory: float, threshold: float, kp_conf: float):
        self.grid, self.memory, self.threshold, self.kp_conf = grid, float(memory), float(threshold), kp_conf
        self.people: Dict[int, Person] = {}
        self.links: Dict[Tuple[int, int], Link] = {}
        self.next_pid = 1

    def update(self, t: float, frame: np.ndarray, persons: List[dict]):
        """
        persons need 'trackerID' and 'boundingBox'. Returns (ids, cells, merges); ids/cells are parallel
        to persons, merges is a list of (old_pid, kept_pid).
        """
        keys = [(int(p["trackerID"]), self.grid.cell(bbox_xyxy(p), frame.shape)) for p in persons]
        visible = {}            # cell -> person IDs already present there in this frame
        for key in keys:
            link = self._link(key, t)
            if link:
                visible.setdefault(key[1], set()).add(link.pid)

        ids, merges = [], []
        for key, person in zip(keys, persons):
            cell, link = key[1], self._link(key, t)
            look = describe(frame, person, self.kp_conf)
            if link is None:
                pid = self._match(look, t, visible.get(cell, set()))
                link = self.links[key] = Link(pid or self._new(look, t, cell), t, t, created=pid is None)
            elif link.created and t - link.since <= self.SETTLE:
                pid = self._match(look, t, visible.get(cell, set()), before=link.pid)
                if pid:
                    merges.append((link.pid, pid))
                    self.people.pop(link.pid, None)
                    link.pid, link.created = pid, False
            visible.setdefault(cell, set()).add(link.pid)
            link.last_seen = t
            known = self.people[link.pid]
            known.last_seen, known.last_cell = t, cell
            if look is not None:
                known.look = look if known.look is None else 0.9 * known.look + 0.1 * look
            ids.append(link.pid)
        self._forget(t)
        return ids, [k[1] for k in keys], merges

    def mark_exited(self, pid: int):
        if pid in self.people:
            self.people[pid].exited = True

    def _link(self, key, t) -> Optional[Link]:
        link = self.links.get(key)
        if link is None or link.pid not in self.people:
            return None
        # A person who left does not come back on the same track (reused tracker ID, looped video).
        if self.people[link.pid].exited and t - link.last_seen > 1.0:
            return None
        return link

    def _match(self, look, t, present, before: Optional[int] = None) -> Optional[int]:
        """Best known person; one already visible in the same camera cannot be a second track there."""
        if look is None:
            return None
        best, best_score = None, self.threshold
        for p in self.people.values():
            if p.look is None or p.exited or p.pid in present or t - p.last_seen > self.memory:
                continue
            if before is not None and p.pid >= before:
                continue
            score = similarity(look, p.look)
            if score >= best_score:
                best, best_score = p.pid, score
        return best

    def _new(self, look, t, cell) -> int:
        pid, self.next_pid = self.next_pid, self.next_pid + 1
        self.people[pid] = Person(pid, look, t, cell)
        return pid

    def _forget(self, t):
        self.links = {k: l for k, l in self.links.items() if t - l.last_seen <= self.LINK_TTL}
        linked = {l.pid for l in self.links.values()}
        old = [p for p in self.people.values() if p.pid not in linked and t - p.last_seen > self.memory]
        if len(self.people) - len(old) > self.MAX_PEOPLE:
            rest = sorted((p for p in self.people.values() if p.pid not in linked), key=lambda p: p.last_seen)
            old = rest[:len(self.people) - self.MAX_PEOPLE]
        for p in old:
            self.people.pop(p.pid, None)
