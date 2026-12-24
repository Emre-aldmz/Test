"""
    Offline tests: same person ID across cameras and the "left without paying" rule (no model, no SDK).
    Run from the repository root:  python tests/test_journey.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.utils.clip import FrameBuffer
from src.utils.events import EventManager, EventSettings
from src.utils.follow import PeopleFollower
from src.utils.geometry import Zone
from src.utils.identity import CameraGrid, IdentityLinker
from src.utils.interaction import Candidate
from src.utils.journey import JourneyManager

RED, BLUE = ((40, 40, 200), (30, 30, 30)), ((200, 60, 30), (120, 160, 170))      # (upper, legs) in BGR
H, W, DT = 720, 1280, 0.1


def square(uid, kind, x1, x2):
    return Zone(uid, kind, np.array([[x1, 500], [x2, 500], [x2, 720], [x1, 720]]))


ZONES = {"shelf": [], "checkout": [square("pay", "checkout", 700, 850)], "exit": [square("door", "exit", 1100, 1280)]}


class World:
    """People are rectangles with clothing colours; x is the body centre in the grid image."""

    def __init__(self, vlm=None, memory=60.0):
        self.events = EventManager(EventSettings(4, 1.0, 0.2, None, False, vlm is not None, 5.0,
                                                 ["theft", "suspicious"], 0.5, False, "tr"), worker=vlm)
        self.follower = PeopleFollower(self.events, CameraGrid("Grid1x2"),
                                       IdentityLinker(CameraGrid("Grid1x2"), memory, 0.8, 0.3),
                                       JourneyManager(memory, False, "tr"))
        self.buffer, self.t, self.log, self.ids = FrameBuffer(8.0), 100.0, [], {}

    def step(self, people, conceal=None):
        """people: {tracker ID: (x, colours)}"""
        self.t += DT
        img = np.full((H, W, 3), 90, np.uint8)
        enriched = []
        for tid, (x, (upper, legs)) in people.items():
            img[250:420, x - 40:x + 40], img[420:600, x - 40:x + 40] = upper, legs
            kps = [{"cx": 0.0, "cy": 0.0, "confidence": 0.0} for _ in range(17)]
            for i, (dx, y) in {5: (-25, 260), 6: (25, 260), 11: (-18, 420), 12: (18, 420), 13: (-18, 520), 14: (18, 520)}.items():
                kps[i] = {"cx": float(x + dx), "cy": float(y), "confidence": 0.9}
            zones = [z.uid for kind in ("checkout", "exit") for z in ZONES[kind] if z.touches((x, 610))]
            enriched.append({"trackerID": tid, "keyPoints": kps, "zones": zones,
                             "boundingBox": {"left": x - 40, "top": 200, "width": 80, "height": 410}})
        cands = [Candidate(f"e{self.t:.1f}", conceal, 0.8, self.t - 1, self.t, [], "gizleme", None)] if conceal else []
        self.buffer.push(self.t, img, enriched, 0.3)
        alarms, _, _ = self.follower.step(self.t, img, enriched, cands, ZONES, self.buffer)
        self.log += alarms
        self.ids = {tid: p["trackerID"] for tid, p in zip(people, enriched)}
        self.states = [p["eventState"] for p in enriched]

    def walk(self, tid, xs, look, conceal_at=None):
        for i, x in enumerate(xs):
            self.step({tid: (x, look)}, conceal=tid if i == conceal_at else None)

    def empty(self, seconds):
        for _ in range(int(seconds / DT)):
            self.step({})

    def notified(self):
        return [a for a in self.log if a["notify"]]


SHELF_WALK, TO_EXIT = [300] * 20, list(range(900, 1080, 20)) + [1180] * 8


def test_suspect_leaves_without_paying():
    w = World()
    w.walk(1, SHELF_WALK, RED, conceal_at=5)
    assert not w.notified() and w.states == ["suspect"]
    w.empty(2.0)
    w.walk(9, TO_EXIT, RED)                                   # new tracker ID in the other camera
    assert w.ids[9] == 1
    assert len(w.notified()) == 1 and w.notified()[0]["trackerID"] == 1
    assert w.notified()[0]["reason"].startswith("Ürünü sakladı, kasaya uğramadan çıktı")


def test_suspect_visits_checkout():
    w = World()
    w.walk(1, SHELF_WALK, RED, conceal_at=5)
    w.empty(2.0)
    w.walk(9, [780] * 15 + TO_EXIT, RED)
    assert not w.notified()
    assert any(a["reason"].startswith("Şüpheli kişi kasaya uğradı") for a in w.log)


def test_walking_past_the_checkout_is_not_a_visit():
    w = World()
    w.walk(1, SHELF_WALK, RED, conceal_at=5)
    w.walk(9, [720, 780, 840] + TO_EXIT, RED)
    assert len(w.notified()) == 1


def test_other_person_does_not_inherit_suspicion():
    w = World()
    w.walk(1, SHELF_WALK, RED, conceal_at=5)
    w.empty(1.0)
    w.walk(9, TO_EXIT, BLUE)
    assert w.ids[9] == 2 and not w.notified()


def test_innocent_person_leaves():
    w = World()
    w.walk(1, SHELF_WALK, RED)
    w.walk(9, TO_EXIT, RED)
    assert not w.log


def test_hiding_after_paying_needs_a_new_visit():
    w = World()
    w.walk(9, [780] * 15, RED)
    w.walk(1, SHELF_WALK, RED, conceal_at=5)
    w.walk(8, TO_EXIT, RED)
    assert len(w.notified()) == 1


class SlowVlm:
    """Answers when told to."""

    def __init__(self):
        self.ids, self.answer = [], None

    def submit(self, event_id, frames, summary):
        self.shape = frames[0][1].shape
        self.ids.append(event_id)
        return True

    def pop_result(self, event_id):
        return dict(self.answer) if self.answer else None


def verdict(decision):
    return {"decision": decision, "confidence": 1.0, "reason": "r", "evidenceStart": None, "evidenceEnd": None}


def test_alarm_at_the_door_does_not_wait_for_the_vlm():
    for decision in ("normal", "suspicious"):
        vlm = SlowVlm()
        w = World(vlm)
        w.walk(1, SHELF_WALK, RED, conceal_at=5)
        w.walk(9, TO_EXIT, RED)
        assert len(w.notified()) == 1 and not w.notified()[0]["verifiedByVlm"]
        vlm.answer = verdict(decision)
        w.empty(1.0)
        assert len(w.notified()) == 1                         # no second alarm
        assert w.log[-1]["verifiedByVlm"] and w.log[-1]["decision"] == decision
        assert vlm.shape == (360, 320, 3)                     # only the suspect's camera is sent


def test_vlm_clears_the_person_before_the_door():
    vlm = SlowVlm()
    w = World(vlm)
    w.walk(1, SHELF_WALK, RED, conceal_at=5)
    vlm.answer = verdict("normal")
    w.empty(1.0)
    w.walk(9, TO_EXIT, RED)
    assert not w.notified()


def test_checkout_visit_while_the_vlm_is_busy():
    w = World(SlowVlm())
    w.walk(1, SHELF_WALK, RED, conceal_at=5)
    w.walk(9, [780] * 15 + TO_EXIT, RED)
    w.empty(6.0)
    assert not w.notified()
    assert any(a["reason"].startswith("Şüpheli kişi kasaya uğradı") for a in w.log)


def test_unverified_suspect_still_alarms_on_exit():
    w = World(SlowVlm())                                      # never answers: time limit
    w.walk(1, SHELF_WALK, RED, conceal_at=5)
    w.walk(9, TO_EXIT, RED)
    w.empty(6.0)
    assert len(w.notified()) == 1


def test_looped_video_starts_a_new_person():
    w = World()
    for _ in range(3):
        w.walk(1, SHELF_WALK, RED, conceal_at=5)
        w.walk(9, TO_EXIT, RED)
    assert [a["trackerID"] for a in w.notified()] == [1, 2, 3]


def test_two_people_in_one_camera_stay_apart():
    w = World()
    for _ in range(20):
        w.step({1: (200, RED), 2: (450, RED)})
    assert w.ids == {1: 1, 2: 2}


def test_forgets_after_memory():
    w = World(memory=3.0)
    w.walk(1, SHELF_WALK, RED, conceal_at=5)
    w.empty(9.0)
    w.walk(9, TO_EXIT, RED)
    assert w.ids[9] == 2 and not w.notified()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
