"""Cache a private FLOAT model and portraits for sequential dialogue."""
from collections import OrderedDict
import hashlib
import logging
from pathlib import Path
import threading

import torch

from .weights import ensure_models

NATIVE_FPS = 25
LOG = logging.getLogger("LivingCast")


def _load_agent(directory, device):
    try:
        from .float_runtime.inference import InferenceAgent
        ensure_models(directory)
    except ImportError as exc:
        raise RuntimeError(
            f"LivingCast dependency unavailable ({exc}). Install requirements.txt "
            "with ComfyUI's Python and restart ComfyUI."
        ) from exc
    return InferenceAgent(directory, device)


class Runtime:
    def __init__(self):
        self.lock = threading.Lock()
        self.clear()

    def clear(self):
        self.model_key = self.agent = None
        self.faces = OrderedDict()

    def load(self, models_dir, device):
        directory = Path(models_dir) / "float"
        key = (directory, device)
        if key == self.model_key:
            return True
        self.clear()
        self.agent = _load_agent(directory, device)
        self.model_key = key
        return False

    def portrait(self, source, crop, limit):
        while len(self.faces) > limit:
            self.faces.popitem(last=False)
        if limit:
            if isinstance(source, Path):
                key = ("file", hashlib.sha256(source.read_bytes()).digest(), crop)
            else:
                key = (source.shape, hashlib.sha256(source).digest(), crop)
            if key in self.faces:
                self.faces.move_to_end(key)
                return self.faces[key], True

        agent = self.agent
        tensor = agent.data_processor.portrait(source, crop)
        identity, direction, features = agent.G.encode_image_into_latent(tensor)
        face = identity, agent.G.motion_autoencoder.dec.direction(direction), tuple(features)
        if limit:
            self.faces[key] = face
            if len(self.faces) > limit:
                self.faces.popitem(last=False)
        return face, False


def frame_indices(samples, rate, fps, native_count):
    """Select from native motion by time, rounding clip length up to a full frame."""
    if samples <= 0 or rate <= 0 or native_count <= 0 or not 1 <= fps <= NATIVE_FPS:
        raise ValueError("Invalid audio length, sample rate or output frame rate.")
    count = (samples * fps + rate - 1) // rate
    return [min(native_count - 1, i * NATIVE_FPS // fps) for i in range(count)]


def _decode(decoder, face, motion):
    identity, _, features = face
    size = motion.shape[0]
    if size > 1:
        # grid_sample only reads features. Share portrait storage between frames.
        features = [feature.expand(size, *feature.shape[1:]) for feature in features]
    images, _ = decoder(identity + motion, alpha=None, feats=features)
    pixels = images.clamp(-1, 1).add_(1).mul_(127.5).round_().to(torch.uint8)
    return pixels.permute(0, 2, 3, 1).contiguous().cpu().numpy().tobytes()


def decode_batches(decoder, face, motion, batch_size, check, progress, stats):
    offset = 0
    while offset < len(motion):
        check()
        n = min(batch_size, len(motion) - offset)
        try:
            data = _decode(decoder, face, motion[offset:offset + n])
        except RuntimeError as exc:
            if n == 1:
                raise
            batch_size = n // 2
            LOG.warning("FLOAT batch of %d failed. Retrying with %d. %s", n, batch_size, exc)
            continue
        stats["batch_size"] = batch_size
        yield data
        offset += n
        progress(n)
