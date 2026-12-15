"""
    Trained temporal classifiers (ST-GCN / Transformer) exported to ONNX.
    Runs with OpenCV DNN, so no extra runtime is needed in the pytorch image.

    Input contracts (T = TEMPORAL_FRAMES, samples are resampled uniformly over the window):
      ST-GCN      : float32 [1, 3, T, 17, 1]  keypoints (x, y, conf) normalised to the body box
      Transformer : float32 [1, T, F]         per-frame feature vector (F = interaction.FEATURE_SIZE)
    Output: one logit (sigmoid) or two-class logits (softmax, index 1 = suspicious).
"""

import os
import threading

import numpy as np
import cv2

from .interaction import FEATURE_SIZE

TEMPORAL_FRAMES = 32


class OnnxTemporalScorer:
    def __init__(self, model_path: str, kind: str, use_gpu: bool):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Temporal model file not found: {model_path}")
        if model_path.lower().endswith(".engine"):
            raise ValueError("TensorRT .engine files are not supported by this image; export the classifier to ONNX.")
        self.kind = kind
        self.net = cv2.dnn.readNetFromONNX(model_path)
        if use_gpu and cv2.cuda.getCudaEnabledDeviceCount() > 0:
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
        self.lock = threading.Lock()

    def __call__(self, track, samples, phases) -> float:
        if len(samples) < 2:
            return 0.0
        idx = np.linspace(0, len(samples) - 1, TEMPORAL_FRAMES).round().astype(int)
        picked = [samples[i] for i in idx]
        if self.kind == "STGCN":
            x = np.stack([s.keypoints for s in picked])                  # T, 17, 3
            blob = x.transpose(2, 0, 1)[None, :, :, :, None].astype(np.float32)
        else:
            blob = np.stack([s.features for s in picked])[None].astype(np.float32)
            if blob.shape[-1] != FEATURE_SIZE:
                raise ValueError(f"Feature size {blob.shape[-1]} does not match the model contract {FEATURE_SIZE}")
        with self.lock:
            self.net.setInput(blob)
            out = np.asarray(self.net.forward()).reshape(-1)
        if out.size == 1:
            return float(1.0 / (1.0 + np.exp(-out[0])))
        e = np.exp(out - out.max())
        return float((e / e.sum())[1])
