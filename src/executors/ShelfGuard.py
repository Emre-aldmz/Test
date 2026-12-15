"""
    ShelfGuard executor: reads inputs, calls the stage-1 / stage-2 logic in src/utils, writes outputs.
    The VLM runs in a background thread created in bootstrap(), so run() never waits for it.
"""

import os
import sys
import time

sys.path.append(os.path.join(os.path.dirname(__file__), '../../../../'))

from sdks.novavision.src.media.image import Image
from sdks.novavision.src.base.capsule import Capsule
from sdks.novavision.src.helper.executor import Executor
from capsules.ShelfGuard.src.utils.response import build_response
from capsules.ShelfGuard.src.utils.loader import Runtime
from capsules.ShelfGuard.src.utils.geometry import parse_zones
from capsules.ShelfGuard.src.utils import overlay
from capsules.ShelfGuard.src.models.PackageModel import PackageModel, ROI, KeyPoints, BoundingBox

SUMMARY_EVERY = 30.0     # seconds between summary log lines (P-19)


class ShelfGuard(Capsule):
    def __init__(self, request, bootstrap):
        super().__init__(request, bootstrap)
        self.request.model = PackageModel(**(self.request.data))
        self.image = self.request.get_param("inputImage")
        self.input_detections = self.request.get_param("inputDetections")
        self.input_objects = self.request.get_param("inputObjects") or []
        self.raw_zones = {
            "shelf": self.request.get_param("configShelfZone"),
            "checkout": self.request.get_param("configCheckoutZone"),
            "exit": self.request.get_param("configExitZone"),
        }
        nodes = self.bootstrap["nodes"]
        self.runtime = nodes.get(self.uID) or nodes.get(self.matchedID) or next(iter(nodes.values()))
        self.detections, self.alarms, self.output_roi = [], [], []

    @staticmethod
    def bootstrap(config: dict) -> dict:
        return {"nodes": {config.get("uID"): Runtime(config)}, "started": time.time()}

    def _zones(self, shape):
        rt = self.runtime
        key = (shape[:2], tuple(str(v) for v in self.raw_zones.values()))
        if rt.zone_cache.get("key") != key:
            rt.zone_cache = {"key": key, "zones": {k: parse_zones(v, k, shape) for k, v in self.raw_zones.items()}}
        return rt.zone_cache["zones"]

    def _select_image(self):
        """The flow sends one frame; if a list arrives, pick the frame the detections belong to."""
        img = self.image
        if isinstance(img, list):
            if not img:
                raise ValueError("ShelfGuard received an empty image list.")
            uid = next((d.get("imgUID") for d in self.input_detections or [] if d.get("imgUID")), None)
            img = next((i for i in img if i.get("uID") == uid), img[0])
        frame = Image.get_frame(img=img, redis_db=self.redis_db)
        if frame is None:
            raise ValueError("ShelfGuard could not read the input frame.")
        return frame

    def _roi(self, zones):
        out = []
        for z in zones:
            pts = z.polygon
            if z.kind and len(pts) == 4 and pts[0][1] == pts[1][1] and pts[1][0] == pts[2][0]:
                out.append(ROI(boundingBox=BoundingBox(left=float(pts[0][0]), top=float(pts[0][1]),
                                                       width=float(pts[2][0] - pts[0][0]), height=float(pts[2][1] - pts[0][1]))))
            else:
                out.append(ROI(keyPoints=[KeyPoints(cx=float(x), cy=float(y)) for x, y in pts]))
        return out

    def run(self):
        rt = self.runtime
        t = time.time()
        frame = self._select_image()
        zones = self._zones(frame.value.shape)
        persons = [d for d in (self.input_detections or []) if d.get("keyPoints")]

        enriched, candidates = rt.engine.update(t, persons, self.input_objects,
                                                zones["shelf"], zones["checkout"], zones["exit"])
        rt.buffer.push(t, frame.value, enriched, rt.kp_conf)
        rt.events.add(candidates)
        self.alarms = rt.events.step(t, rt.buffer)
        for p in enriched:
            p["eventState"] = rt.events.state_of(p["trackerID"])

        rt.frames += 1
        rt.candidates += len(candidates)
        rt.alarms += sum(1 for a in self.alarms if a["notify"])
        for a in self.alarms:
            a["imgUID"] = frame.uID
            rt.log("info", f"Event {a['eventID'][:8]} track {a['trackerID']}: {a['decision']} "
                           f"({a['confidence']:.2f}, vlm={a['verifiedByVlm']}, notify={a['notify']})")
        if t - rt.zone_cache.get("logged", 0) > SUMMARY_EVERY:
            rt.zone_cache["logged"] = t
            rt.log("info", f"{rt.frames} frames, {len(rt.engine.tracks)} tracks, "
                           f"{rt.candidates} candidates, {rt.alarms} alarms so far.")

        all_zones = zones["shelf"] + zones["checkout"] + zones["exit"]
        if rt.draw_overlay:
            shown = {tid: a for tid, (_, a) in rt.events.last_alarm.items()}
            frame.value = overlay.draw(frame.value, all_zones, enriched, shown, rt.kp_conf)
        self.image = Image.set_frame(img=frame, package_uID=self.uID, redis_db=self.redis_db)
        self.detections = enriched
        self.output_roi = self._roi(all_zones)
        return build_response(context=self)


if "__main__" == __name__:
    Executor(sys.argv[1]).run()
