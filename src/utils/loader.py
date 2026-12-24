"""
    Builds the per-node runtime (stage-1 engine, frame buffer, event manager, VLM worker)
    from the node config. Called once from bootstrap(); everything heavy happens here.
"""

import os
import zipfile

from sdks.novavision.src.base.application import Application
from sdks.novavision.src.base.downloader import Download
from sdks.novavision.src.base.logger import LoggerManager
from sdks.novavision.src.helper.package import PackageHelper

from capsules.ShelfGuard.src.utils.interaction import InteractionEngine, InteractionSettings, rule_based_score
from capsules.ShelfGuard.src.utils.temporal import OnnxTemporalScorer
from capsules.ShelfGuard.src.utils.clip import FrameBuffer, MAX_WIDTH, MAX_WIDTH_GRID
from capsules.ShelfGuard.src.utils.follow import PeopleFollower
from capsules.ShelfGuard.src.utils.identity import CameraGrid, IdentityLinker
from capsules.ShelfGuard.src.utils.journey import JourneyManager
from capsules.ShelfGuard.src.utils.events import EventManager, EventSettings
from capsules.ShelfGuard.src.utils.vlm import VlmWorker, ServerBackend, LocalBackend

STORAGE_DIR = "/storage/ShelfGuard"


class Runtime:
    """Per-node state (P-16). Kept in bootstrap()["nodes"][uID]."""

    def __init__(self, config: dict):
        self.app = Application()
        self.logger = LoggerManager()
        self.downloader = Download()
        p = lambda name, default=None: _or(self.app.get_param(config=config, name=name), default)

        self.kp_conf = float(p("configKeyPointConfidence", 0.3))
        settings = InteractionSettings(
            product_classes=p("configProductClasses", "product"),
            bag_classes=p("configBagClasses", "bag, backpack, handbag"),
            basket_classes=p("configBasketClasses", "basket, cart"),
            concealment_regions=p("configConcealmentRegions", ["Waist", "Chest", "Bag"]),
            kp_conf=self.kp_conf,
            hand_radius=p("configHandRadius", 0.06),
            max_phase_gap=p("configMaxPhaseGap", 2.0),
            window_size=p("configWindowSize", 3.0),
            window_stride=p("configWindowStride", 0.5),
            candidate_threshold=p("configCandidateThreshold", 0.3),
            min_track_duration=p("configMinTrackDuration", 1.0),
            event_cooldown=p("configEventCooldown", 10.0),
        )
        self.engine = InteractionEngine(settings, self._scorer(p, settings))

        pre, post = float(p("configClipPreSeconds", 1.0)), float(p("configClipPostSeconds", 1.0))
        layout = p("configCameraLayout", "Single")
        self.buffer = FrameBuffer(seconds=settings.window_size + pre + post + 2.0,
                                  max_width=MAX_WIDTH if layout == "Single" else MAX_WIDTH_GRID)

        vlm_enabled = p("configVlmVerification", "Disable") == "Enable"
        anonymize = None
        if p("configAnonymize", "Enable") == "Enable":
            anonymize = (p("configAnonymizeMethod", "Gaussian"), float(p("configBlurStrength", 0.5)))
        language = p("configOutputLanguage", "tr")
        self.events = EventManager(EventSettings(
            num_frames=int(p("configNumFrames", 8)), pre=pre, post=post, anonymize=anonymize,
            highlight=bool(p("configHighlightSuspect", True)), vlm_enabled=vlm_enabled,
            vlm_timeout=float(p("configVlmTimeout", 5.0)),
            alarm_decisions=list(p("configAlarmDecisions", ["theft", "suspicious"])),
            alarm_confidence=float(p("configAlarmConfidence", 0.5)),
            observation=p("configOperationMode", "Active") == "Observation",
            language=language,
        ), log=self.log)

        if vlm_enabled:
            self.events.worker = VlmWorker(
                backend_factory=self._backend_factory(p),
                language=language,
                use_summary=bool(p("configStructuralSummary", True)),
                extra_prompt=p("configPromptInstruction", "") or "",
                timeout=float(p("configVlmTimeout", 5.0)),
                log=self.log,
            )
        # People are followed across cameras; with the "unpaid exit" rule their suspicion goes with them.
        memory, unpaid_rule = float(p("configPersonMemory", 60.0)), p("configAlarmRule", "Immediate") == "UnpaidExit"
        grid, linker, journeys = CameraGrid(layout), None, None
        if unpaid_rule or layout != "Single":
            linker = IdentityLinker(grid, memory, float(p("configAppearanceThreshold", 0.8)), self.kp_conf)
        if unpaid_rule:
            journeys = JourneyManager(memory, self.events.s.observation, language)
        self.follower = PeopleFollower(self.events, grid, linker, journeys)
        self.draw_overlay = bool(p("configDrawOverlay", True))
        self.zone_cache = {}
        self.frames = 0
        self.candidates = 0
        self.alarms = 0

    def log(self, level: str, message: str):
        getattr(self.logger, level)(f"ShelfGuard - {message}")

    # ------------------------------------------------------------------ stage 1 scorer
    def _scorer(self, p, settings):
        kind = p("configTemporalModel", "RuleBased")
        if kind == "RuleBased":
            return rule_based_score(settings.max_phase_gap)
        path = self._storage_file(p("configTemporalModelFile"), "temporal")
        use_gpu = p("configTemporalDevice", "CPU") == "GPU"
        self.log("info", f"Loading {kind} temporal classifier: {os.path.basename(path)}")
        return OnnxTemporalScorer(path, kind, use_gpu)

    # ------------------------------------------------------------------ stage 2 backend
    def _backend_factory(self, p):
        max_tokens = int(p("configMaxNewTokens", 256))
        temperature = float(p("configTemperature", 0.0))
        if p("configVlmBackend", "Server") == "Server":
            endpoint = p("configVlmEndpoint", "")
            if not endpoint:
                raise ValueError("VLM Endpoint URL is empty.")
            model, key = p("configVlmServedModel", "shelfguard-vlm"), p("configVlmApiKey", "") or ""
            self.log("info", f"VLM backend: inference server, model '{model}'.")
            return lambda: ServerBackend(endpoint, model, key, max_tokens, temperature)

        model_id = p("configVlmModel", "Qwen/Qwen2-VL-2B-Instruct")
        quant = p("configQuantization", "fp16")
        use_gpu = p("configVlmDevice", "GPU") == "GPU"
        lora_id = p("configLoraAdapterFile") if p("configLora", "Disable") == "Enable" else None

        def factory():
            # Runs in the worker thread: the download and model load do not delay the video flow.
            model_dir = self.downloader.download_from_huggingface(model_id, os.path.join(STORAGE_DIR, "hf"))
            if not model_dir:
                raise RuntimeError(f"Could not download {model_id} (no internet and no cached copy).")
            lora_dir = self._lora_dir(lora_id) if lora_id else None
            self.log("info", f"Loading local VLM {model_id} ({quant}).")
            return LocalBackend(model_dir, model_id, quant, use_gpu, lora_dir, max_tokens, temperature, self.log)

        return factory

    # ------------------------------------------------------------------ storage files
    def _storage_file(self, storage_id, sub: str) -> str:
        if storage_id in (None, "", 0):
            raise ValueError(f"No file selected for the {sub} model.")
        details = PackageHelper.get_storage_details(storage_id)
        name = details["data"]["name"]
        path = self.downloader.download_direct(details["data_url"], os.path.join(STORAGE_DIR, sub), name)
        if not path:
            raise RuntimeError(f"Could not download {name} from storage.")
        return path

    def _lora_dir(self, storage_id) -> str:
        path = self._storage_file(storage_id, "lora")
        if path.lower().endswith(".zip"):
            target = os.path.splitext(path)[0]
            if not os.path.isdir(target):
                with zipfile.ZipFile(path) as z:
                    z.extractall(target)
            return target
        return os.path.dirname(path)


def _or(value, default):
    return default if value is None or value == "" else value
