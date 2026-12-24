"""
    Offline tests for the basket check in stage 2 (no model, no SDK).
    Run from the repository root:  python tests/test_vlm.py
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.utils.vlm import VlmWorker, parse_yes_no

THEFT = '{"decision": "theft", "confidence": 0.9, "reason": "hidden in jacket"}'
NORMAL = '{"decision": "normal", "confidence": 0.9, "reason": "ok"}'


class FakeBackend:
    def __init__(self, answers, judgement=NORMAL, delay=0.0):
        self.answers, self.judgement, self.delay, self.judged = list(answers), judgement, delay, False

    def ask(self, image, question, timeout):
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
    return worker._verify([(i * 0.5, np.zeros((36, 64, 3), np.uint8)) for i in range(4)], "summary")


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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
