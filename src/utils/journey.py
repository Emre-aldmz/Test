"""
    "Left without paying" rule. A concealment event only marks the person as a suspect; the alarm is
    raised when the suspect reaches the exit without having been at the checkout. It does not wait for
    the VLM: an event that is still being verified counts as suspicion. No SDK imports.
"""

import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

REASONS = {
    "unpaid": {"tr": "Ürünü sakladı, kasaya uğramadan çıktı. ", "en": "Concealed a product and left without visiting the checkout. "},
    "checkout": {"tr": "Şüpheli kişi kasaya uğradı, alarm verilmedi. ", "en": "The suspect visited the checkout, no alarm. "},
}


@dataclass
class Journey:
    last_seen: float
    pending: Dict[str, dict] = field(default_factory=dict)      # eventID -> record, still being verified
    suspect: Optional[dict] = None                      # last event that was not cleared
    marked_at: float = -1e9                             # time of the last concealment
    checkout_since: Optional[float] = None
    checkout_last: float = -1e9
    paid_at: float = -1e9
    exit_since: Optional[float] = None
    exit_last: float = -1e9
    exited: bool = False
    alarm: Optional[dict] = None
    alarm_at: float = -1e9


class JourneyManager:
    CHECKOUT_DWELL = 1.0        # seconds at the checkout that count as a visit
    EXIT_DWELL = 0.3            # seconds in the exit zone that count as leaving
    GAP = 0.7                   # missed detections tolerated inside a dwell
    ALARM_DISPLAY = 10.0

    def __init__(self, memory: float, observation: bool, language: str):
        self.memory, self.observation = float(memory), observation
        self.language = "en" if language == "en" else "tr"
        self.people: Dict[int, Journey] = {}

    def _get(self, pid: int, t: float) -> Journey:
        return self.people.setdefault(pid, Journey(last_seen=t))

    def merge(self, old: int, kept: int, t: float):
        """The linker found out that two IDs are the same person."""
        a = self.people.pop(old, None)
        if a is None:
            return
        b = self._get(kept, t)
        b.pending.update(a.pending)
        b.suspect = a.suspect or b.suspect
        b.marked_at, b.paid_at = max(a.marked_at, b.marked_at), max(a.paid_at, b.paid_at)
        b.exited = a.exited or b.exited
        if a.alarm and b.alarm is None:
            b.alarm, b.alarm_at = a.alarm, a.alarm_at

    def add_candidate(self, record: dict, pid: int, t: float):
        """record: the event as known before verification."""
        j = self._get(pid, t)
        j.pending[record["eventID"]] = record
        j.marked_at = t

    def resolve(self, alarm: dict, t: float):
        """An event finished verification: keep it as a record, mark the person unless it was cleared."""
        alarm["notify"] = False
        j = self._get(alarm["trackerID"], t)
        j.pending.pop(alarm["eventID"], None)
        if alarm["decision"] != "normal":
            j.suspect = dict(alarm)

    def update(self, t: float, at_checkout: Set[int], at_exit: Set[int], seen: Set[int]) -> List[dict]:
        out = []
        for pid in seen:
            j = self._get(pid, t)
            j.last_seen = t
            if pid in at_checkout:
                if j.checkout_since is None or t - j.checkout_last > self.GAP:
                    j.checkout_since = t
                j.checkout_last = t
                if t - j.checkout_since >= self.CHECKOUT_DWELL:
                    j.paid_at = t
            if pid in at_exit:
                if j.exit_since is None or t - j.exit_last > self.GAP:
                    j.exit_since = t
                j.exit_last = t
                if t - j.exit_since >= self.EXIT_DWELL:
                    j.exited = True

        for pid, j in list(self.people.items()):
            # Hiding something after paying needs a new visit to the checkout.
            if j.suspect and j.paid_at > j.marked_at:
                out.append(self._record(pid, j.suspect, "checkout", notify=False))
                j.suspect = None
            elif j.exited and j.alarm is None and j.paid_at <= j.marked_at and (j.suspect or j.pending):
                event = j.suspect or list(j.pending.values())[-1]
                j.alarm = self._record(pid, event, "unpaid", notify=not self.observation)
                j.alarm_at = t
                out.append(j.alarm)
            if not j.pending and t - j.last_seen > (self.ALARM_DISPLAY if j.exited else self.memory):
                del self.people[pid]
        return out

    def _record(self, pid: int, event: dict, kind: str, notify: bool) -> dict:
        rec = dict(event)
        rec.update(eventID=str(uuid.uuid4()), trackerID=pid, notify=notify, language=self.language,
                   reason=(REASONS[kind][self.language] + str(event.get("reason") or ""))[:400])
        return rec

    def exited(self) -> List[int]:
        return [pid for pid, j in self.people.items() if j.exited]

    def state_of(self, pid: int, t: float) -> str:
        j = self.people.get(pid)
        if j is None:
            return "normal"
        if j.alarm and t - j.alarm_at <= self.ALARM_DISPLAY:
            return "alarm"
        if j.suspect:
            return "suspect"
        return "verifying" if j.pending and j.paid_at <= j.marked_at else "normal"

    def active_alarms(self, t: float) -> List[dict]:
        return [j.alarm for j in self.people.values() if j.alarm and t - j.alarm_at <= self.ALARM_DISPLAY]

    def shown(self) -> Dict[int, dict]:
        """Person ID -> event to print next to the person."""
        return {pid: (j.alarm or j.suspect) for pid, j in self.people.items() if j.alarm or j.suspect}
