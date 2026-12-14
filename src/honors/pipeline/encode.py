"""Frozen image encoder: frames -> per-frame CLS embeddings, mean-pooled per clip.

Same model and output as the main project's DINOv2Encoder (CLS token of the last layer, L2
normalised), but it takes the decoded uint8 arrays directly instead of PIL images, so frames need
no second resize. Normalisation uses the model's own image mean and std.
"""

from __future__ import annotations

import time

import numpy as np


def pick_device(name: str = "auto") -> str:
    import torch

    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


class FrameEncoder:
    def __init__(self, model_name: str, device: str = "auto", batch_size: int = 32):
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self.torch = torch
        self.device = pick_device(device)
        self.batch_size = batch_size
        self.model_name = model_name
        proc = AutoImageProcessor.from_pretrained(model_name)
        self.mean = torch.tensor(proc.image_mean, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(proc.image_std, device=self.device).view(1, 3, 1, 1)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        self.dim = int(self.model.config.hidden_size)

    def encode(self, frames: np.ndarray) -> np.ndarray:
        """(N, H, W, 3) uint8 -> (N, D) float32, L2-normalised CLS embeddings."""
        torch = self.torch
        out = []
        with torch.inference_mode():
            for i in range(0, len(frames), self.batch_size):
                x = torch.from_numpy(frames[i:i + self.batch_size]).to(self.device)
                x = x.permute(0, 3, 1, 2).float().div_(255.0).sub_(self.mean).div_(self.std)
                cls = self.model(pixel_values=x).last_hidden_state[:, 0, :]
                out.append(torch.nn.functional.normalize(cls, dim=-1).float().cpu().numpy())
        return np.concatenate(out) if out else np.empty((0, self.dim), np.float32)

    def warmup(self, size: int) -> float:
        t0 = time.perf_counter()
        self.encode(np.zeros((self.batch_size, size, size, 3), np.uint8))
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        return time.perf_counter() - t0


class MeanColorEncoder:
    """Tiny stand-in for tests: the mean RGB of each frame."""

    dim = 3
    model_name = "mean-color"
    device = "cpu"

    def encode(self, frames: np.ndarray) -> np.ndarray:
        return frames.reshape(len(frames), -1, 3).mean(axis=1).astype(np.float32)

    def warmup(self, size: int) -> float:
        return 0.0
