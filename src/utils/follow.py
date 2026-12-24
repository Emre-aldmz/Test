"""
    Connects tracks, events and people for one frame: person IDs across cameras, event results and
    the checkout rule. No SDK imports.
"""

from typing import Dict, List, Optional, Tuple

from .events import EventManager
from .identity import CameraGrid, IdentityLinker
from .journey import JourneyManager

NOT_VERIFIED_YET = {"error": "not verified yet", "busy": True}


class PeopleFollower:
    """Without a linker it only runs the event manager and keeps the tracker IDs."""

    def __init__(self, events: EventManager, grid: CameraGrid, linker: Optional[IdentityLinker] = None,
                 journeys: Optional[JourneyManager] = None):
        if journeys and not linker:
            raise ValueError("The checkout rule needs the identity linker.")
        self.events, self.grid, self.linker, self.journeys = events, grid, linker, journeys
        self.person_of: Dict[str, int] = {}         # open eventID -> person ID

    def step(self, t: float, image, enriched: List[dict], candidates, zones: dict, buffer
             ) -> Tuple[List[dict], Dict[int, dict], List[dict]]:
        """
        Updates enriched in place (trackerID, cameraID, eventState).
        Returns (alarms of this frame, person ID -> event to print next to the person, active exit alarms).
        """
        if self.linker is None:
            self.events.add(candidates)
            alarms = self.events.step(t, buffer)
            for p in enriched:
                p["eventState"] = self.events.state_of(p["trackerID"])
            return alarms, {tid: a for tid, (_, a) in self.events.last_alarm.items()}, []

        located = [p for p in enriched if p.get("boundingBox")]
        ids, cells, merges = self.linker.update(t, image, located)
        tracks = {p["trackerID"]: (pid, cell) for p, pid, cell in zip(located, ids, cells)}
        for old, kept in merges:
            self.person_of = {e: kept if pid == old else pid for e, pid in self.person_of.items()}
            if self.journeys:
                self.journeys.merge(old, kept, t)
        # Without a body box there is no camera and no clothing to follow; such candidates are not used.
        candidates = [c for c in candidates if c.trackerID in tracks]
        for c in candidates:
            pid, cell = tracks[c.trackerID]
            c.area = self.grid.rect(cell)
            self.person_of[c.eventID] = pid
            if self.journeys:
                self.journeys.add_candidate(self.events.record(c, NOT_VERIFIED_YET, t), pid, t)
        self.events.add(candidates)

        alarms = self.events.step(t, buffer)
        for a in alarms:
            a["trackerID"] = self.person_of.pop(a["eventID"], a["trackerID"])
        shown = {tracks[tid][0]: a for tid, (_, a) in self.events.last_alarm.items() if tid in tracks}
        banners = []
        if self.journeys:
            for a in alarms:
                self.journeys.resolve(a, t)
            alarms += self.journeys.update(t, self._inside(located, tracks, zones["checkout"]),
                                           self._inside(located, tracks, zones["exit"]), set(ids))
            for pid in self.journeys.exited():
                self.linker.mark_exited(pid)
            shown, banners = self.journeys.shown(), self.journeys.active_alarms(t)

        for p in located:
            tid = p["trackerID"]
            pid, cell = tracks[tid]
            p["eventState"] = self.journeys.state_of(pid, t) if self.journeys else self.events.state_of(tid)
            p["trackerID"], p["cameraID"] = pid, cell + 1
        for p in enriched:
            p.setdefault("eventState", "normal")
        return alarms, shown, banners

    @staticmethod
    def _inside(located, tracks, zones) -> set:
        uids = {z.uid for z in zones}
        return {tracks[p["trackerID"]][0] for p in located if uids & set(p["zones"])}
