"""
    Offline tests for the basket check in stage 2 (no model, no SDK).
    Run from the repository root:  python tests/test_vlm.py
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.utils.events import EventManager, EventSettings
from src.utils.interaction import Candidate
from src.utils.vlm import VlmWorker, parse_yes_no

THEFT = '{"decision": "theft", "confidence": 0.9, "reason": "hidden in jacket"}'
NORMAL = '{"decision": "normal", "confidence": 0.9, "reason": "ok"}'


class FakeBackend:
    def __init__(self, answers, judgement=NORMAL, delay=0.0):
        self.answers, self.judgement, self.delay, self.judged = list(answers), judgement, delay, False

    def ask(self, image, question, timeout):
        if self.delay > timeout:            # like requests: gives up at the time limit
            time.sleep(timeout)
            raise RuntimeError("Read timed out")
        time.sleep(self.delay)
        return self.answers.pop(0)

    def generate(self, images, prompt, timeout):
        self.judged = True
        if isinstance(self.judgement, Exception):
            raise self.judgement
        return self.judgement


def verify(backend, timeout=5.0, language="tr"):
    worker = VlmWorker(lambda: backend, language, True, "", timeout, lambda level, msg: None)
    worker.ready.wait(2)
    return worker._verify([(i * 0.5, np.zeros((36, 64, 3), np.uint8)) for i in range(4)], "summary",
                          time.time() + timeout)


def test_parse_yes_no():
    assert parse_yes_no("Yes.") is True and parse_yes_no(" no, he is not") is False
    assert parse_yes_no("not sure") is None and parse_yes_no(None) is None


def test_basket_clears_event():
    backend = FakeBackend(["Yes.", "No", "yes"], THEFT)
    result = verify(backend)
    assert result["decision"] == "normal" and not backend.judged and "2/3" in result["reason"]


def test_no_basket_keeps_alarm():
    assert verify(FakeBackend(["No"] * 3, NORMAL))["decision"] == "suspicious"
    assert verify(FakeBackend(["No"] * 3, THEFT))["decision"] == "theft"
    assert verify(FakeBackend(["No"] * 3, RuntimeError("down")))["decision"] == "suspicious"


def test_slow_model_skips_judgement():
    backend = FakeBackend(["No"] * 3, THEFT, delay=0.1)
    assert verify(backend, timeout=0.6)["decision"] == "suspicious" and not backend.judged


def test_unusable_answers_are_an_error():
    assert "error" in verify(FakeBackend(["maybe"] * 3))
    assert verify(FakeBackend(["maybe", "yes", "no"]))["decision"] == "suspicious"   # tie


def test_expired_job_is_skipped():
    backend = FakeBackend(["No"] * 9, delay=0.1)
    worker = VlmWorker(lambda: backend, "tr", True, "", 0.35, lambda level, msg: None)
    frames = [(0.0, np.zeros((36, 64, 3), np.uint8))] * 3
    for eid in ("a", "b", "c"):
        worker.submit(eid, frames, "")
    time.sleep(1.0)
    results = [worker.pop_result(eid) for eid in ("a", "b", "c")]
    assert any(r and r.get("decision") == "suspicious" for r in results)
    assert any(r is None for r in results)      # one expired in the queue and never reached the model


def test_slow_model_keeps_verifying_under_load():
    """Events arrive 3x faster than the model answers: a steady share must still be verified."""
    worker = VlmWorker(lambda: FakeBackend(["No"] * 500, delay=0.05), "tr", True, "", 0.3, lambda level, msg: None)
    frames = [(0.0, np.zeros((36, 64, 3), np.uint8))] * 3
    ids = [str(i) for i in range(60)]
    for eid in ids:
        worker.submit(eid, frames, "")
        time.sleep(0.05)
    late = [r for r in (worker.pop_result(eid) for eid in ids[30:]) if r]
    assert sum("decision" in r for r in late) >= 5
    assert all(r.get("busy") for r in late if "error" in r)


def test_time_limit_is_busy_not_broken():
    result = verify(FakeBackend(["No"] * 3, delay=1.0), timeout=0.2)
    assert result.get("busy") and notify_for(result) is False
    backend = FakeBackend([])       # pop from an empty list: an immediate failure
    assert notify_for(verify(backend)) is True


def notify_for(result):
    settings = EventSettings(4, 1.0, 1.0, None, False, True, 60.0, ["theft", "suspicious"], 0.5, False, "tr")
    cand = Candidate("e1", 1, 0.65, 0.0, 3.0, [], "summary", None)
    return EventManager(settings)._alarm(cand, result, 5.0)["notify"]


def test_busy_vlm_does_not_notify_but_broken_vlm_does():
    assert notify_for({"error": "not verified: VLM timeout", "busy": True}) is False
    assert notify_for({"error": "ConnectionError"}) is True


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
