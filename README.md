# ShelfGuard

Two-stage shoplifting detection capsule for NovaVision (course prototype).

## 1. Overview

- **Stage 1 (pose rules / temporal model):** each tracked person's wrists are mapped to the drawn shelf, checkout and exit zones and to body concealment regions (waist, chest, personal bag). The sequence *hand in shelf → hand with product → hand in concealment area* is scored over a sliding window. Windows above the threshold become candidate events.
- **Stage 2 (VLM):** a short clip around each candidate is cut from a rolling buffer, faces are blurred, and the frames are sent to a Vision-Language Model. The model is first asked, on up to 3 frames, whether the person carries a shopping basket. If most answers are yes, the event is `normal`. Otherwise the alarm stays (`suspicious`), and if enough of the VLM timeout is left the model also judges the whole clip, which can raise the decision to `theft` and add a reason but cannot clear the alarm. **Limitation:** a person who carries a basket and still hides a product is reported as `normal`. This runs in a background thread, so the video flow is never blocked; alarms appear a few frames later.

Flow: `VideoFeed → Yolo (Pose) → ObjectTracking → ShelfGuard → VideoView`. Optionally a second `Yolo (Detection)` for products, bags and baskets can be connected to **Objects**.

## 2. Inputs

| Input | Type | Description |
|---|---|---|
| Image | Image | Frame from VideoFeed. |
| Tracked Poses | List[Detection] | Yolo Pose detections with `keyPoints` (COCO-17) and `trackerID` from ObjectTracking. |
| Objects (optional) | List[Detection] | Product / bag / basket detections. Without it, "hand left the shelf" is used as the product cue. |

## 3. Configuration Parameters

- **Zones:** Shelf, Checkout and Exit zones (ROI widget), Concealment Regions (Waist, Chest, Bag).
- **Stage 1:** Product / Bag / Basket class labels, KeyPoint Confidence, Hand Radius (ratio of body height), Temporal Model (Rule Based, or ST-GCN / Transformer ONNX file with device), Window Size / Stride, Candidate Threshold, Min Track Duration, Event Cooldown.
- **Clip:** Frames per Clip, Pre/Post-Event seconds, Face Anonymisation (Gaussian / Pixelate, strength), Highlight Suspect.
- **Camera Layout:** the input image is one camera, 2 cameras side by side, or 4 cameras (2 x 2). A person who walks to another camera keeps the same ID and suspicion.
- **Alarm Rule:** *Immediately*, or *On Exit Without Checkout*: a concealment only marks the person as a suspect, and the alarm is raised when that person reaches the Exit Zone without having spent 1 second in the Checkout Zone. A visit to the checkout is recorded without an alarm. The alarm does not wait for the VLM: events that are not verified (yet) also count as suspicion, so it can also be raised for a person the VLM clears a little later. The VLM result follows as a separate entry with the original event and `notify=false`.
- **Person Memory (s)** and **Appearance Threshold:** how long a person out of view is remembered, and how similar the clothing must be. **Limitation:** people are matched by clothing colour only, so two people dressed alike can be mixed up.
- **VLM Verification:** Disable (stage 1 only) or Enable with:
  - Backend: *Inference Server* (OpenAI-compatible URL, served model name, optional API key) or *Local* (Qwen2-VL 2B/7B, Qwen2.5-VL 3B, Video-LLaVA 7B; LoRA adapter; quantization; device).
  - Reason language (Turkish, English, English + translate), structural summary in prompt, extra instruction, max new tokens, temperature, timeout.
  - Alarm decisions and minimum confidence.
- **Output:** Operation Mode (Active / Observation Only), Draw Overlay.

## 4. Outputs

| Output | Description |
|---|---|
| Image | Input frame; with Draw Overlay, zones, skeletons, hand states and alarm labels are drawn on it. |
| Detections | Input poses enriched with `zones`, `handState` (idle, inShelf, withProduct, inConcealment), `suspicionScore` and `eventState` (normal, candidate, verifying, alarm). |
| Alarms | One entry per candidate when it is resolved: decision, confidence, reason, evidence interval, `notify`, stage-1 score, interaction sequence and latency. |
| Zones | Drawn zones as ROI list. |

## 5. Use Case Examples

- Demo on a recorded store video: stage 1 only, Draw Overlay enabled, to show how the interaction chain is detected.
- Hybrid mode with a vLLM server running Qwen2-VL: the VLM filters stage-1 false positives and writes the reason in Turkish.
- Observation Only mode to log results without notifying staff.

## 6. Limitations and Notes

- Course prototype; thresholds and the rule-based scorer are tuned on synthetic tracks, not on real store data.
- 2D pose cannot see depth: a hand in front of the body may look like a pocket. Camera angle matters; a side or high front view works best.
- Without a product detector, every hand that leaves the shelf is assumed to hold a product.
- ST-GCN / Transformer models must be ONNX (run with OpenCV DNN). Input contracts are documented in `src/utils/temporal.py`. TensorRT engines are not supported in this image.
- **External service:** the Inference Server backend sends anonymised frames to the configured URL. A timeout applies; events the model could not reach in time are recorded as `suspicious` with the stage-1 score and the reason `not verified`, but do not notify. **Limitation:** while the model is busy, a real theft is only recorded, not notified. If the server is unreachable or returns an error, the event still notifies.
- Local backend: the model is downloaded from Hugging Face to `/storage/ShelfGuard/hf` on first start (internet needed once). A GPU is strongly recommended. 4/8-bit quantization needs `bitsandbytes` and LoRA needs `peft`; neither is in the pytorch image (quantization falls back to fp16 with a warning, LoRA raises an error).
- Memory is bounded: frame buffer ≤ 600 frames at ≤ 640 px width, ≤ 200 tracks, ≤ 32 pending events, one VLM thread.

## Development

Stage-1 logic, clip handling and VLM parsing live in `src/utils/` without SDK imports and can be tested offline:

```
python tests/test_stage1.py
```
