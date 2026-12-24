"""
    Candidate lifecycle: wait for post-event frames -> render clip -> VLM (or stage-1 only)
    -> alarm entry. No SDK imports.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .interaction import Candidate
from .clip import FrameBuffer, render_clip

ALARM_DISPLAY_SECONDS = 10.0
MAX_PENDING = 32


@dataclass
class EventSettings:
    num_frames: int
    pre: float
    post: float
    anonymize: Optional[Tuple[str, float]]     # (method, strength) or None
    highlight: bool
    vlm_enabled: bool
    vlm_timeout: float
    alarm_decisions: List[str]
    alarm_confidence: float
    observation: bool
    language: str


@dataclass
class Pending:
    cand: Candidate
    ready_at: float                 # clip can be cut after this time
    submitted_at: Optional[float] = None
    frame_keys: Optional[List[str]] = None


class EventManager:
    def __init__(self, s: EventSettings, worker=None, log=None):
        self.s = s
        self.worker = worker
        self.log = log or (lambda level, msg: None)
        self.pending: Dict[str, Pending] = {}
        self.last_alarm: Dict[int, Tuple[float, dict]] = {}

    def add(self, cands: List[Candidate]):
        for c in cands:
            if len(self.pending) >= MAX_PENDING:
                oldest = min(self.pending.values(), key=lambda p: p.ready_at)
                self.pending.pop(oldest.cand.eventID)
                self.log("warning", "Too many pending candidates; the oldest one was dropped.")
            self.pending[c.eventID] = Pending(c, ready_at=c.end + self.s.post)

    def step(self, t: float, buffer: FrameBuffer) -> List[dict]:
        alarms = []
        for eid, p in list(self.pending.items()):
            c = p.cand
            if p.submitted_at is None:
                if t < p.ready_at:
                    continue
                frames = buffer.clip(c.start - self.s.pre, c.end + self.s.post, self.s.num_frames)
                if not self.s.vlm_enabled:
                    alarms.append(self._alarm(c, None, t))
                    del self.pending[eid]
                    continue
                if not frames:
                    alarms.append(self._alarm(c, {"error": "no frames in buffer"}, t))
                    del self.pending[eid]
                    continue
                clip = render_clip(frames, c.trackerID, self.s.anonymize, self.s.highlight, c.area)
                p.frame_keys = [f"{c.eventID}:{i}" for i in range(len(clip))]
                if self.worker.submit(eid, clip, c.summary):
                    p.submitted_at = t
                else:
                    alarms.append(self._alarm(c, {"error": "not verified: VLM queue full", "busy": True}, t))
                    del self.pending[eid]
                continue

            result = self.worker.pop_result(eid)
            if result is not None:
                alarms.append(self._alarm(c, result, t, p.frame_keys))
                del self.pending[eid]
            elif t - p.submitted_at > self.s.vlm_timeout:
                alarms.append(self._alarm(c, {"error": f"not verified: VLM timeout ({self.s.vlm_timeout:.0f}s)", "busy": True}, t, p.frame_keys))
                del self.pending[eid]
        for tid, (at, _) in list(self.last_alarm.items()):
            if t - at > ALARM_DISPLAY_SECONDS:
                del self.last_alarm[tid]
        return alarms

    def state_of(self, tid: int) -> str:
        if tid in self.last_alarm and self.last_alarm[tid][1]["notify"]:
            return "alarm"
        for p in self.pending.values():
            if p.cand.trackerID == tid:
                return "verifying" if p.submitted_at is not None else "candidate"
        return "normal"

    def _alarm(self, c: Candidate, result: Optional[dict], t: float, frame_keys=None) -> dict:
        alarm = self.record(c, result, t, frame_keys)
        self.last_alarm[c.trackerID] = (t, alarm)
        return alarm

    def record(self, c: Candidate, result: Optional[dict], t: float, frame_keys=None) -> dict:
        verified = bool(result) and "error" not in result
        if verified:
            decision, conf, reason = result["decision"], result["confidence"], result["reason"]
            ev_s = c.start + result["evidenceStart"] - self.s.pre if result.get("evidenceStart") is not None else c.start
            ev_e = c.start + result["evidenceEnd"] - self.s.pre if result.get("evidenceEnd") is not None else c.end
            notify = decision in self.s.alarm_decisions and decision != "normal" and conf >= self.s.alarm_confidence
        else:
            # stage-1 only, or the VLM failed: never lose the event. If the VLM was only too busy,
            # the event is recorded as unverified but does not notify (it could be a false alarm).
            decision, conf, ev_s, ev_e = "suspicious", c.score, c.start, c.end
            reason = c.summary if not result else f"{c.summary} [{result['error']}]"
            notify = True if not self.s.vlm_enabled else "suspicious" in self.s.alarm_decisions
            if result and result.get("busy"):
                notify = False
        if self.s.observation:
            notify = False
        return {
            "eventID": c.eventID,
            "trackerID": c.trackerID,
            "decision": decision,
            "confidence": round(float(conf), 3),
            "evidenceStart": round(ev_s, 2),
            "evidenceEnd": round(ev_e, 2),
            "reason": reason,
            "language": "en" if not verified else ("tr" if self.s.language in ("tr", "en-tr") else "en"),
            "notify": bool(notify),
            "stage1Score": round(c.score, 3),
            "verifiedByVlm": verified,
            "interactionSequence": [
                {"phase": p.phase, "hand": p.hand, "startTime": round(p.start, 2), "endTime": round(p.end, 2)}
                for p in c.phases
            ],
            "structuralSummary": c.summary,
            "latencyMs": result.get("latencyMs") if result else round((t - c.end) * 1000.0, 1),
            "boundingBox": None if c.box is None else {
                "left": c.box[0], "top": c.box[1], "width": c.box[2] - c.box[0], "height": c.box[3] - c.box[1]},
            "clipFrameKeys": frame_keys or [],
        }
