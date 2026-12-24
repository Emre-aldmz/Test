"""
    Stage 1: hand / product / concealment interaction encoding per tracked person.
    No SDK imports. Times are seconds (float, e.g. time.time()).
"""

import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .geometry import (
    WRISTS, L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, Zone,
    keypoint, bbox_xyxy, circle_hits_box, dist, midpoint,
)

HAND_STATES = ("idle", "inShelf", "withProduct", "inConcealment")
STATE_RANK = {s: i for i, s in enumerate(HAND_STATES)}
FEATURE_SIZE = 17 * 3 + 2 * len(HAND_STATES) + 3 + 1  # keypoints, hand states, zone flags, basket


@dataclass
class Phase:
    phase: str          # shelf | product | concealment | basket | checkout | exit
    hand: str           # left | right | body
    start: float
    end: float


@dataclass
class FrameSample:
    t: float
    box: Optional[Tuple[float, float, float, float]]
    features: np.ndarray
    keypoints: np.ndarray   # (17, 3) normalised to the body box


@dataclass
class Candidate:
    eventID: str
    trackerID: int
    score: float
    start: float
    end: float
    phases: List[Phase]
    summary: str
    box: Optional[Tuple[float, float, float, float]]
    area: Optional[Tuple[float, float, float, float]] = None     # camera area in a grid image, as fractions


@dataclass
class TrackState:
    trackerID: int
    first_seen: float
    last_seen: float
    hand_state: Dict[str, str] = field(default_factory=lambda: {"left": "idle", "right": "idle"})
    holding: Dict[str, float] = field(default_factory=dict)       # hand -> time it left the shelf / got product
    open_phase: Dict[Tuple[str, str], Phase] = field(default_factory=dict)
    phases: deque = field(default_factory=lambda: deque(maxlen=64))
    samples: deque = field(default_factory=lambda: deque(maxlen=300))
    zones: List[str] = field(default_factory=list)
    score: float = 0.0
    last_eval: float = 0.0
    last_candidate: float = -1e9


class InteractionSettings:
    def __init__(self, product_classes, bag_classes, basket_classes, concealment_regions,
                 kp_conf, hand_radius, max_phase_gap, window_size, window_stride,
                 candidate_threshold, min_track_duration, event_cooldown):
        self.product_classes = _labels(product_classes)
        self.bag_classes = _labels(bag_classes)
        self.basket_classes = _labels(basket_classes)
        self.concealment = set(concealment_regions or ["Waist", "Chest", "Bag"])
        self.kp_conf = float(kp_conf)
        self.hand_radius = float(hand_radius)
        self.max_phase_gap = float(max_phase_gap)
        self.window_size = float(window_size)
        self.window_stride = float(window_stride)
        self.threshold = float(candidate_threshold)
        self.min_track = float(min_track_duration)
        self.cooldown = float(event_cooldown)


def _labels(text) -> set:
    if isinstance(text, (list, tuple)):
        return {str(t).strip().lower() for t in text if str(t).strip()}
    return {t.strip().lower() for t in str(text or "").split(",") if t.strip()}


class InteractionEngine:
    """Keeps per-track interaction state and produces stage-1 candidate events."""

    MAX_TRACKS = 200
    TRACK_TTL = 5.0

    def __init__(self, settings: InteractionSettings, scorer):
        self.s = settings
        self.scorer = scorer            # callable(track, window_samples, window_phases) -> float
        self.tracks: Dict[int, TrackState] = {}
        self.products_seen = False

    # ------------------------------------------------------------------ per frame
    def update(self, t: float, persons: Sequence[dict], objects: Sequence[dict],
               shelf: List[Zone], checkout: List[Zone], exit_: List[Zone]) -> Tuple[List[dict], List[Candidate]]:
        products = [bbox_xyxy(o) for o in objects if str(o.get("classLabel", "")).lower() in self.s.product_classes]
        bags = [bbox_xyxy(o) for o in objects if str(o.get("classLabel", "")).lower() in self.s.bag_classes]
        baskets = [bbox_xyxy(o) for o in objects if str(o.get("classLabel", "")).lower() in self.s.basket_classes]
        # Until a product detection is seen, "hand left the shelf" is used as the product cue.
        self.products_seen = self.products_seen or bool(products)
        use_products = self.products_seen

        enriched, candidates = [], []
        for person in persons:
            tid = _tracker_id(person)
            if tid is None:
                continue
            tr = self.tracks.get(tid)
            if tr is None or self._jumped(tr, t, person):
                # new person, or the same ID now belongs to someone else (ID switch / looped video)
                tr = self.tracks[tid] = TrackState(trackerID=tid, first_seen=t, last_seen=t,
                                                   last_candidate=tr.last_candidate if tr else -1e9)
            tr.last_seen = t
            self._update_track(tr, t, person, products, bags, baskets, use_products, shelf, checkout, exit_)

            cand = self._maybe_evaluate(tr, t)
            if cand:
                candidates.append(cand)

            out = dict(person)
            out["trackerID"] = tid
            out["zones"] = list(tr.zones)
            out["handState"] = max(tr.hand_state.values(), key=lambda s: STATE_RANK[s])
            out["suspicionScore"] = round(tr.score, 3)
            enriched.append(out)

        self._forget(t)
        return enriched, candidates

    @staticmethod
    def _jumped(tr: TrackState, t: float, person: dict) -> bool:
        """Body box moved further than a person can walk since the last sample."""
        box = bbox_xyxy(person)
        last = tr.samples[-1] if tr.samples else None
        if not box or not last or not last.box:
            return False
        dt = max(t - last.t, 1e-3)
        h = max(box[3] - box[1], last.box[3] - last.box[1], 1.0)
        dx = (box[0] + box[2] - last.box[0] - last.box[2]) / 2.0
        dy = (box[1] + box[3] - last.box[1] - last.box[3]) / 2.0
        size = abs((box[3] - box[1]) - (last.box[3] - last.box[1])) / h
        return (np.hypot(dx, dy) / h > 0.5 + 1.5 * dt) or size > 0.35

    def _update_track(self, tr, t, person, products, bags, baskets, use_products, shelf, checkout, exit_):
        kps = person.get("keyPoints") or []
        box = bbox_xyxy(person)
        body_h = (box[3] - box[1]) if box else 200.0
        r = max(4.0, self.s.hand_radius * body_h)

        regions = self._concealment_regions(kps, box, bags, r)
        zones = set()
        flags = {"shelf": 0.0, "checkout": 0.0, "exit": 0.0, "basket": 0.0}

        for hand, idx in WRISTS.items():
            w = keypoint(kps, idx, self.s.kp_conf)
            prev = tr.hand_state[hand]
            if w is None:
                continue
            # Zones are drawn by hand and usually border the walking area, so the wrist itself must be
            # inside them; the hand radius is only used for objects and body regions.
            in_shelf = any(z.touches(w) for z in shelf)
            in_checkout = any(z.touches(w) for z in checkout)
            in_basket = any(circle_hits_box(w, r, b) for b in baskets if b)
            on_product = any(circle_hits_box(w, r, b) for b in products if b)
            in_conceal = any(fn(w) for fn in regions)
            if in_shelf:
                zones.update(z.uid for z in shelf if z.touches(w))
                flags["shelf"] = 1.0
            if in_checkout:
                zones.update(z.uid for z in checkout if z.touches(w))
                flags["checkout"] = 1.0

            # "took" time: hand left the shelf (no product detector) or touched a product.
            # The hand counts as holding an item for max_phase_gap seconds after that.
            if prev == "inShelf" and not in_shelf and (not use_products or on_product):
                tr.holding[hand] = t
            if use_products and on_product and not in_shelf:
                tr.holding[hand] = t
            holding = hand in tr.holding and t - tr.holding[hand] <= self.s.max_phase_gap

            # state machine: idle -> inShelf -> withProduct -> inConcealment
            if in_shelf:
                state = "inShelf"
            elif holding:
                state = "inConcealment" if in_conceal else "withProduct"
            else:
                state = "idle"
                tr.holding.pop(hand, None)

            if in_basket and holding:
                self._mark(tr, t, "basket", hand)      # legitimate container: hard negative
                flags["basket"] = 1.0
                tr.holding.pop(hand, None)
                state = "idle"

            phase = {"inShelf": "shelf", "withProduct": "product", "inConcealment": "concealment"}.get(state)
            for p in ("shelf", "product", "concealment"):
                if p == phase:
                    self._mark(tr, t, p, hand)
                else:
                    self._close(tr, (p, hand))
            tr.hand_state[hand] = state

        # body position (feet) for checkout / exit zones
        if box:
            feet = ((box[0] + box[2]) / 2.0, box[3])
            for z in checkout:
                if z.touches(feet):
                    zones.add(z.uid); flags["checkout"] = 1.0
            for z in exit_:
                if z.touches(feet):
                    zones.add(z.uid); flags["exit"] = 1.0
        for name in ("checkout", "exit"):
            if flags[name]:
                self._mark(tr, t, name, "body")
            else:
                self._close(tr, (name, "body"))
        tr.zones = sorted(zones)
        tr.samples.append(FrameSample(t, box, *self._features(kps, box, tr, flags)))

    def _concealment_regions(self, kps, box, bags, r):
        fns = []
        ls, rs = keypoint(kps, L_SHOULDER, self.s.kp_conf), keypoint(kps, R_SHOULDER, self.s.kp_conf)
        lh, rh = keypoint(kps, L_HIP, self.s.kp_conf), keypoint(kps, R_HIP, self.s.kp_conf)
        if "Waist" in self.s.concealment and (lh or rh):
            # Pocket area: hip points pulled 35% towards the body centre line, so a hand
            # hanging relaxed at the side (lateral to the hip) is not counted.
            hips = [p for p in (lh, rh) if p]
            centre_x = (box[0] + box[2]) / 2.0 if box else float(np.mean([h[0] for h in hips]))
            pockets = [(h[0] + (centre_x - h[0]) * 0.35, h[1] + r * 0.3) for h in hips]
            fns.append(lambda w, pk=pockets: any(dist(w, c) <= r * 1.2 for c in pk))
        if "Chest" in self.s.concealment and ls and rs and (lh or rh):
            hip_mid = midpoint(lh, rh) if lh and rh else (lh or rh)
            sh_mid = midpoint(ls, rs)
            chest = midpoint(sh_mid, midpoint(sh_mid, hip_mid))
            half_w = max(dist(ls, rs) * 0.5, r)
            fns.append(lambda w, c=chest, hw=half_w: abs(w[0] - c[0]) <= hw and abs(w[1] - c[1]) <= hw)
        if "Bag" in self.s.concealment and bags and box:
            near = [b for b in bags if b and _overlap(b, _expand(box, 0.25))]
            fns.append(lambda w, near=near: any(circle_hits_box(w, r, b) for b in near))
        return fns

    def _features(self, kps, box, tr, flags):
        k = np.zeros((17, 3), dtype=np.float32)
        if box and kps:
            w, h = max(box[2] - box[0], 1.0), max(box[3] - box[1], 1.0)
            for i, kp in enumerate(kps[:17]):
                k[i] = ((kp.get("cx", 0) - box[0]) / w, (kp.get("cy", 0) - box[1]) / h, kp.get("confidence", 1.0) or 0.0)
        hands = np.zeros(2 * len(HAND_STATES), dtype=np.float32)
        for j, hand in enumerate(("left", "right")):
            hands[j * len(HAND_STATES) + STATE_RANK[tr.hand_state[hand]]] = 1.0
        z = np.array([flags["shelf"], flags["checkout"], flags["exit"], flags["basket"]], dtype=np.float32)
        return np.concatenate([k.reshape(-1), hands, z]), k

    def _mark(self, tr, t, phase, hand):
        key = (phase, hand)
        p = tr.open_phase.get(key)
        if p and t - p.end <= 0.5:
            p.end = t
        else:
            p = Phase(phase, hand, t, t)
            tr.open_phase[key] = p
            tr.phases.append(p)

    def _close(self, tr, key):
        tr.open_phase.pop(key, None)

    # ------------------------------------------------------------------ evaluation
    def _maybe_evaluate(self, tr: TrackState, t: float) -> Optional[Candidate]:
        if t - tr.first_seen < self.s.min_track or t - tr.last_eval < self.s.window_stride:
            return None
        tr.last_eval = t
        start = t - self.s.window_size
        samples = [s for s in tr.samples if s.t >= start]
        phases = [p for p in tr.phases if p.end >= start]
        tr.score = float(np.clip(self.scorer(tr, samples, phases), 0.0, 1.0))
        if tr.score < self.s.threshold or t - tr.last_candidate < self.s.cooldown:
            return None
        tr.last_candidate = t
        seq = [p for p in phases if p.phase in ("shelf", "product", "concealment", "basket")]
        ev_start = min((p.start for p in seq), default=start)
        return Candidate(
            eventID=str(uuid.uuid4()), trackerID=tr.trackerID, score=tr.score,
            start=ev_start, end=t, phases=[Phase(p.phase, p.hand, p.start, p.end) for p in phases],
            summary=structural_summary(phases, ev_start), box=samples[-1].box if samples else None,
        )

    def _forget(self, t):
        stale = [tid for tid, tr in self.tracks.items() if t - tr.last_seen > self.TRACK_TTL]
        for tid in stale:
            del self.tracks[tid]
        if len(self.tracks) > self.MAX_TRACKS:
            for tid, _ in sorted(self.tracks.items(), key=lambda kv: kv[1].last_seen)[:len(self.tracks) - self.MAX_TRACKS]:
                del self.tracks[tid]

    def event_state(self, tid) -> Optional[TrackState]:
        return self.tracks.get(tid)


# ---------------------------------------------------------------------- rule based scorer
def rule_based_score(max_gap: float):
    """Baseline: shelf -> (product) -> concealment chain within max_gap seconds."""

    def score(track, samples, phases) -> float:
        # Taking a product alone stays below the default threshold (0.3); the concealment chain decides.
        s = 0.0
        shelf = [p for p in phases if p.phase == "shelf"]
        product = [p for p in phases if p.phase == "product"]
        conceal = [p for p in phases if p.phase == "concealment"]
        if shelf:
            s += 0.1
        if product and (not shelf or any(0 <= pr.start - sh.end <= max_gap for pr in product for sh in shelf)):
            s += 0.15
        chained = [c for c in conceal if any(0 <= c.start - pr.start and c.start - pr.end <= max_gap for pr in product)
                   or any(0 <= c.start - sh.end <= max_gap for sh in shelf)]
        if chained:
            s += 0.4
            if max(c.end - c.start for c in chained) >= 0.3:
                s += 0.2
            last_c = max(c.end for c in chained)
            if any(p.phase == "exit" and p.start >= last_c for p in phases):
                s += 0.15
        last_take = max((p.end for p in product + shelf), default=None)
        if last_take is not None:
            if any(p.phase == "basket" and p.start >= last_take - 0.5 for p in phases):
                s -= 0.5
            if any(p.phase == "checkout" and p.start >= last_take for p in phases):
                s -= 0.3
        return s

    return score


def structural_summary(phases: List[Phase], t0: float) -> str:
    names = {"shelf": "hand in shelf", "product": "hand with product", "concealment": "hand in concealment area",
             "basket": "product into basket", "checkout": "at checkout", "exit": "near exit"}
    parts = []
    for p in sorted(phases, key=lambda p: p.start):
        who = "" if p.hand == "body" else f" ({p.hand})"
        parts.append(f"{names.get(p.phase, p.phase)}{who} {p.start - t0:.1f}-{p.end - t0:.1f}s")
    return ", ".join(parts) if parts else "no interaction"


def _tracker_id(person) -> Optional[int]:
    tid = person.get("trackerID")
    if isinstance(tid, list):
        tid = tid[0] if tid else None
    try:
        return int(tid) if tid is not None else None
    except (TypeError, ValueError):
        return None


def _expand(box, ratio):
    w, h = box[2] - box[0], box[3] - box[1]
    return box[0] - w * ratio, box[1] - h * ratio, box[2] + w * ratio, box[3] + h * ratio


def _overlap(a, b) -> bool:
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]
