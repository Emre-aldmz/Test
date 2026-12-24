"""
    Stage 2: VLM verification.
      - basket check: one yes/no question per frame; small models answer it far more
        reliably than the full judgement
      - prompt building and robust JSON parsing for the full judgement
      - ServerBackend : OpenAI-compatible endpoint (e.g. vLLM)
      - LocalBackend  : Hugging Face Transformers model loaded in-process
      - VlmWorker     : single background thread, so run() never blocks
    No SDK imports; logging goes through the callable passed in.
"""

import base64
import json
import queue
import re
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import cv2

DECISIONS = ("theft", "suspicious", "normal")

SYSTEM_PROMPT = (
    "You are a retail loss-prevention analyst. You get frames from a store camera, in time order. "
    "Decide whether the person in the red box (or the main person if there is no box) concealed a product "
    "instead of putting it in a basket or paying for it. Putting items into a store basket or cart, "
    "returning them to the shelf or holding them openly is normal behaviour. "
    "Answer with JSON only, no other text:\n"
    '{"decision": "theft | suspicious | normal", "confidence": 0.0-1.0, '
    '"evidence_start": seconds, "evidence_end": seconds, "reason": "one short sentence"}'
)

BASKET_QUESTION = "Is the person carrying a shopping basket? Answer yes or no."
BASKET_FRAMES = 3        # frames asked per clip; the majority decides
CONNECT_TIMEOUT = 5.0    # seconds; an unreachable server must not look like a slow one
JUDGE_MARGIN = 1.5       # the full judgement runs only if this multiple of its estimated time is left

BASKET_REASON = {
    True: {"tr": "Kişi alışveriş sepeti taşıyor ({yes}/{n} kare).",
           "en": "The person is carrying a shopping basket ({yes}/{n} frames)."},
    False: {"tr": "Ürün alındı ama alışveriş sepeti görülmedi ({no}/{n} kare).",
            "en": "A product was taken but no shopping basket is visible ({no}/{n} frames)."},
}

LANGUAGE_HINT = {
    "tr": "Write the reason in Turkish.",
    "en": "Write the reason in English.",
    "en-tr": "Write the reason in English.",
}


def build_prompt(frame_times: List[float], language: str, summary: Optional[str], extra: str) -> str:
    lines = ["Frame times (s): " + ", ".join(f"{t:.1f}" for t in frame_times) + "."]
    if summary:
        lines.append(f"Pose-based pre-analysis (may be wrong): {summary}.")
    if extra:
        lines.append(f"Store note: {extra.strip()}")
    lines.append(LANGUAGE_HINT.get(language, LANGUAGE_HINT["en"]))
    return "\n".join(lines)


def parse_answer(text: str) -> Dict:
    """Extracts the JSON object; tolerant to code fences and extra words."""
    match = re.search(r"\{.*\}", text or "", re.S)
    data = {}
    if match:
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            data = {}
    decision = str(data.get("decision", "")).strip().lower()
    if decision not in DECISIONS:
        low = (text or "").lower()
        decision = next((d for d in DECISIONS if d in low), "suspicious")
    try:
        confidence = float(data.get("confidence", 0.5))
    except (TypeError, ValueError):
        confidence = 0.5
    reason = str(data.get("reason") or (text or "").strip())[:400]

    def _num(key):
        try:
            return float(data.get(key))
        except (TypeError, ValueError):
            return None

    return {
        "decision": decision,
        "confidence": float(np.clip(confidence, 0.0, 1.0)),
        "evidenceStart": _num("evidence_start"),
        "evidenceEnd": _num("evidence_end"),
        "reason": reason,
        "parsed": bool(data),
    }


def parse_yes_no(text: str) -> Optional[bool]:
    """First yes/no word of the answer; None if there is none."""
    match = re.search(r"\b(yes|no)\b", (text or "").lower())
    return None if match is None else match.group(1) == "yes"


def basket_result(answers: List[Optional[bool]], language: str) -> Dict:
    """Majority vote. A tie keeps the alarm; no usable answer is an error (P-20)."""
    valid = [a for a in answers if a is not None]
    if not valid:
        raise ValueError("the model gave no yes/no answer to the basket question")
    yes, n = sum(valid), len(valid)
    basket = yes > n / 2
    template = BASKET_REASON[basket]["en" if language == "en" else "tr"]
    return {
        "decision": "normal" if basket else "suspicious",
        "confidence": max(yes, n - yes) / n,
        "evidenceStart": None,
        "evidenceEnd": None,
        "reason": template.format(yes=yes, no=n - yes, n=n),
        "parsed": True,
    }


def _jpeg_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


# ---------------------------------------------------------------------- backends
class ServerBackend:
    """OpenAI-compatible /chat/completions endpoint."""

    def __init__(self, endpoint: str, model: str, api_key: str, max_tokens: int, temperature: float):
        import requests  # available in the pytorch image
        self.requests = requests
        self.url = endpoint.rstrip("/") + "/chat/completions"
        self.model = model
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        self.max_tokens = max_tokens
        self.temperature = temperature

    def ask(self, image: np.ndarray, question: str, timeout: float) -> str:
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_jpeg_b64(image)}"}},
                {"type": "text", "text": question}]}],
            "max_tokens": 16, "temperature": 0.0,
        }
        r = self.requests.post(self.url, json=body, headers=self.headers,
                               timeout=(min(CONNECT_TIMEOUT, timeout), timeout))
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    def _chat(self, content, timeout: float) -> str:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        r = self.requests.post(self.url, json=body, headers=self.headers,
                               timeout=(min(CONNECT_TIMEOUT, timeout), timeout))
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    def generate(self, images: List[np.ndarray], prompt: str, timeout: float) -> str:
        content = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_jpeg_b64(i)}"}} for i in images]
        content.append({"type": "text", "text": prompt})
        return self._chat(content, timeout)

    def translate(self, text: str, timeout: float) -> str:
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": f"Translate to Turkish. Return only the translation:\n{text}"}],
            "max_tokens": self.max_tokens, "temperature": 0.0,
        }
        r = self.requests.post(self.url, json=body, headers=self.headers,
                               timeout=(min(CONNECT_TIMEOUT, timeout), timeout))
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()


class LocalBackend:
    """Transformers model in this process. Loaded once in bootstrap."""

    def __init__(self, model_dir: str, model_id: str, quantization: str, use_gpu: bool,
                 lora_dir: Optional[str], max_tokens: int, temperature: float, log: Callable[[str, str], None]):
        import torch
        from transformers import AutoProcessor

        self.torch = torch
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.is_video_llava = "video-llava" in model_id.lower()
        self.device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
        if use_gpu and self.device == "cpu":
            log("warning", "VLM device is GPU but CUDA is not available in this container; running on CPU.")

        kwargs = {"torch_dtype": torch.float16 if self.device == "cuda" else torch.float32}
        if quantization in ("4bit", "8bit"):
            if self.device != "cuda":
                log("warning", f"{quantization} quantization needs CUDA; loading without quantization.")
            else:
                try:
                    from transformers import BitsAndBytesConfig
                    import bitsandbytes  # noqa: F401
                    kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=quantization == "4bit", load_in_8bit=quantization == "8bit")
                except ImportError:
                    log("warning", f"bitsandbytes is not installed in this image; {quantization} ignored, using fp16.")

        if self.is_video_llava:
            from transformers import VideoLlavaForConditionalGeneration as ModelClass
        else:
            from transformers import AutoModelForImageTextToText as ModelClass
        self.processor = AutoProcessor.from_pretrained(model_dir)
        self.model = ModelClass.from_pretrained(model_dir, **kwargs)
        if "quantization_config" not in kwargs:
            self.model.to(self.device)
        if lora_dir:
            try:
                from peft import PeftModel
            except ImportError as e:
                raise RuntimeError("LoRA adapter selected but 'peft' is not installed in this image.") from e
            self.model = PeftModel.from_pretrained(self.model, lora_dir)
        self.model.eval()

    def _generate(self, inputs) -> str:
        inputs = {k: (v.to(self.model.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        gen = {"max_new_tokens": self.max_tokens, "do_sample": self.temperature > 0}
        if self.temperature > 0:
            gen["temperature"] = self.temperature
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, **gen)
        new_tokens = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0]

    def ask(self, image: np.ndarray, question: str, timeout: float) -> str:
        from PIL import Image as PILImage
        if self.is_video_llava:
            text = f"USER: <image>\n{question} ASSISTANT:"
        else:
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        rgb = PILImage.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        return self._generate(self.processor(text=[text], images=[rgb], return_tensors="pt"))

    def generate(self, images: List[np.ndarray], prompt: str, timeout: float) -> str:
        from PIL import Image as PILImage
        rgb = [cv2.cvtColor(i, cv2.COLOR_BGR2RGB) for i in images]
        if self.is_video_llava:
            text = f"USER: <video>\n{SYSTEM_PROMPT}\n{prompt} ASSISTANT:"
            inputs = self.processor(text=text, videos=[np.stack(rgb)], return_tensors="pt")
        else:
            content = [{"type": "image"} for _ in rgb] + [{"type": "text", "text": prompt}]
            messages = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                        {"role": "user", "content": content}]
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text], images=[PILImage.fromarray(i) for i in rgb], return_tensors="pt")
        return self._generate(inputs)

    def translate(self, text: str, timeout: float) -> str:
        if self.is_video_llava:
            prompt = f"USER: Translate to Turkish. Return only the translation:\n{text} ASSISTANT:"
        else:
            messages = [{"role": "user", "content": [{"type": "text", "text":
                         f"Translate to Turkish. Return only the translation:\n{text}"}]}]
            prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self._generate(self.processor(text=[prompt], return_tensors="pt")).strip()


# ---------------------------------------------------------------------- worker
class VlmWorker:
    """One background thread (S-13). Jobs that do not fit in the queue are rejected, not blocked on."""

    QUEUE_SIZE = 8
    MAX_RESULTS = 64

    def __init__(self, backend_factory: Callable[[], object], language: str, use_summary: bool,
                 extra_prompt: str, timeout: float, log: Callable[[str, str], None]):
        self.backend_factory = backend_factory
        self.backend = None
        self.language = language
        self.use_summary = use_summary
        self.extra_prompt = extra_prompt
        self.timeout = timeout
        self.log = log
        self.jobs: "queue.Queue" = queue.Queue(maxsize=self.QUEUE_SIZE)
        self.results: Dict[str, Dict] = {}
        self.lock = threading.Lock()
        self.ready = threading.Event()
        self.error: Optional[str] = None
        self.thread = threading.Thread(target=self._loop, name="ShelfGuard-VLM", daemon=True)
        self.thread.start()

    def submit(self, event_id: str, frames: List[Tuple[float, np.ndarray]], summary: str) -> bool:
        try:
            self.jobs.put_nowait((event_id, frames, summary, time.time()))
            return True
        except queue.Full:
            return False

    def pop_result(self, event_id: str) -> Optional[Dict]:
        with self.lock:
            return self.results.pop(event_id, None)

    def _loop(self):
        try:
            self.backend = self.backend_factory()
            self.log("info", "VLM backend ready.")
        except Exception as e:  # reported on every result until fixed
            self.error = f"VLM backend failed to start: {e}"
            self.log("error", self.error)
        self.ready.set()
        waiting: List[tuple] = []
        while True:
            event_id, frames, summary, queued_at = self._next_job(waiting)
            deadline = queued_at + self.timeout
            started = time.time()
            result = self._verify(frames, summary, deadline)
            result["latencyMs"] = round((time.time() - queued_at) * 1000.0, 1)
            result["processMs"] = round((time.time() - started) * 1000.0, 1)
            with self.lock:
                self.results[event_id] = result
                while len(self.results) > self.MAX_RESULTS:
                    self.results.pop(next(iter(self.results)))

    def _next_job(self, waiting: List[tuple]) -> tuple:
        """
        Newest job first. If the model is slower than the events, oldest-first would start every job
        just before its deadline and finish none. Expired jobs are dropped: EventManager has already
        reported them as unverified.
        """
        while True:
            if not waiting:
                waiting.append(self.jobs.get())
            while True:
                try:
                    waiting.append(self.jobs.get_nowait())
                except queue.Empty:
                    break
            now = time.time()
            waiting[:] = [job for job in waiting if now < job[3] + self.timeout][-self.QUEUE_SIZE:]
            if waiting:
                return waiting.pop()

    def _verify(self, frames, summary, deadline: float) -> Dict:
        if self.backend is None:
            return {"error": self.error or "VLM backend not loaded"}
        try:
            result, per_frame = self._check_basket(frames, deadline)
        except Exception as e:
            if time.time() >= deadline - 0.1:
                return {"error": "not verified: VLM time budget used up", "busy": True}
            self.log("warning", f"VLM request failed: {type(e).__name__}: {e}")
            return {"error": f"{type(e).__name__}: {e}"}
        # A basket clears the event. Otherwise the alarm stays; the full judgement can only
        # raise it to "theft" or add a reason, and is skipped when the model is too slow for it.
        remaining = deadline - time.time()
        if result["decision"] == "normal" or per_frame * len(frames) * JUDGE_MARGIN > remaining:
            return result
        try:
            answer = self._judge(frames, summary, deadline)
        except Exception as e:
            self.log("warning", f"VLM judgement failed, basket check result kept: {type(e).__name__}: {e}")
            return result
        return answer if answer["parsed"] and answer["decision"] != "normal" else result

    def _check_basket(self, frames, deadline: float) -> Tuple[Dict, float]:
        """Returns (result, seconds per frame)."""
        idx = np.linspace(0, len(frames) - 1, min(BASKET_FRAMES, len(frames))).round().astype(int)
        started, answers = time.time(), []
        for i in idx:
            answers.append(parse_yes_no(self.backend.ask(frames[i][1], BASKET_QUESTION, _left(deadline))))
        return basket_result(answers, self.language), (time.time() - started) / len(idx)

    def _judge(self, frames, summary, deadline: float) -> Dict:
        t0 = frames[0][0]
        prompt = build_prompt([t - t0 for t, _ in frames], self.language,
                              summary if self.use_summary else None, self.extra_prompt)
        answer = parse_answer(self.backend.generate([img for _, img in frames], prompt, _left(deadline)))
        if self.language == "en-tr" and answer["reason"]:
            answer["reason"] = self.backend.translate(answer["reason"], _left(deadline))
        return answer


def _left(deadline: float) -> float:
    left = deadline - time.time()
    if left <= 0:
        raise TimeoutError("VLM time budget used up")
    return left
