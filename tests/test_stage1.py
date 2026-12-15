"""
    Offline tests for the SDK-independent logic (P-21).
    Run from the repository root:  python -m pytest tests  (or: python tests/test_stage1.py)
    Synthetic pose tracks: one concealment, one basket (legitimate), one idle shopper.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.utils.geometry import parse_zones
from src.utils.interaction import InteractionEngine, InteractionSettings, rule_based_score
from src.utils.clip import FrameBuffer
from src.utils.events import EventManager, EventSettings
from src.utils.vlm import parse_answer

FPS = 10
SHELF = json.dumps({"boxes": [{"uid": "shelf1", "x": 0, "y": 100, "width": 200, "height": 300}],
                    "config": {"canvasSize": {"width": 1280, "height": 720}}})
EXIT = json.dumps({"boxes": [{"uid": "exit1", "x": 1100, "y": 0, "width": 180, "height": 720}],
                   "config": {"canvasSize": {"width": 1280, "height": 720}}})


def person(tid, x, wrist):
    """Standing person with the body box at x..x+120, y 150..550; right wrist at `wrist`."""
    kps = [{"cx": 0.0, "cy": 0.0, "confidence": 0.0} for _ in range(17)]

    def put(i, px, py):
        kps[i] = {"cx": float(px), "cy": float(py), "confidence": 0.9}

    put(0, x + 60, 180); put(1, x + 55, 175); put(2, x + 65, 175)
    put(5, x + 30, 240); put(6, x + 90, 240)
    put(11, x + 40, 380); put(12, x + 80, 380)
    put(9, x + 30, 400)                       # left wrist resting
    put(10, *wrist)
    return {"boundingBox": {"left": x, "top": 150, "width": 120, "height": 400}, "confidence": 0.9,
            "classLabel": "person", "classId": 0, "trackerID": tid, "keyPoints": kps}


def script(kind):
    """Right-wrist path per frame: approach -> reach shelf -> hand back -> target."""
    x = 220
    frames = []
    for i in range(10):                       # standing
        frames.append((x, (x + 105, 445)))
    for i in range(8):                        # reach into shelf
        frames.append((x, (150, 250)))
    for i in range(4):                        # hand comes back
        frames.append((x, (x + 100, 300)))
    target = {"conceal": (x + 82, 385), "basket": (x + 160, 470), "idle": (x + 95, 420)}[kind]
    for i in range(12):
        frames.append((x, target))
    for i in range(25):                       # walk out (towards exit for the thief)
        nx = x + (i * 35 if kind == "conceal" else 0)
        frames.append((nx, (nx + 105, 445)))
    return frames


def run(kind, vlm_enabled=False):
    settings = InteractionSettings("product", "bag", "basket", ["Waist", "Chest", "Bag"], 0.3, 0.06, 2.0,
                                   3.0, 0.5, 0.3, 1.0, 10.0)
    engine = InteractionEngine(settings, rule_based_score(2.0))
    buf = FrameBuffer(seconds=8)
    ev = EventManager(EventSettings(8, 1.0, 1.0, ("Gaussian", 0.5), True, vlm_enabled, 5.0,
                                    ["theft", "suspicious"], 0.5, False, "tr"))
    shelf = parse_zones(SHELF, "shelf", (720, 1280))
    exit_ = parse_zones(EXIT, "exit", (720, 1280))
    img = np.zeros((720, 1280, 3), np.uint8)
    alarms, max_score = [], 0.0
    for i, (x, wrist) in enumerate(script(kind)):
        t = i / FPS
        objects = [{"boundingBox": {"left": x + 130, "top": 440, "width": 70, "height": 60},
                    "confidence": 0.8, "classLabel": "basket", "classId": 1}] if kind == "basket" else []
        out, cands = engine.update(t, [person(1, x, wrist)], objects, shelf, [], exit_)
        buf.push(t, img, out, 0.3)
        ev.add(cands)
        alarms += ev.step(t, buf)
        max_score = max(max_score, out[0]["suspicionScore"])
    return alarms, max_score


def test_concealment_raises_alarm():
    alarms, score = run("conceal")
    assert alarms and alarms[0]["notify"] and alarms[0]["decision"] == "suspicious", (alarms, score)
    assert "concealment" in alarms[0]["structuralSummary"]


def test_basket_is_not_alarm():
    alarms, score = run("basket")
    assert not alarms, (alarms, score)


def test_idle_is_not_alarm():
    alarms, score = run("idle")
    assert not alarms, (alarms, score)


def test_parse_answer():
    a = parse_answer('```json\n{"decision": "Theft", "confidence": 0.82, "evidence_start": 1.2, '
                     '"evidence_end": 2.5, "reason": "Ürünü cebine koydu."}\n```')
    assert a["decision"] == "theft" and a["confidence"] == 0.82 and a["evidenceEnd"] == 2.5
    b = parse_answer("The person looks normal, nothing hidden.")
    assert b["decision"] == "normal" and not b["parsed"]


if __name__ == "__main__":
    for kind in ("conceal", "basket", "idle"):
        alarms, score = run(kind)
        print(f"{kind:8s} max score {score:.2f}  alarms {len(alarms)}",
              alarms[0]["structuralSummary"] if alarms else "")
    test_parse_answer()
    print("parse_answer ok")
