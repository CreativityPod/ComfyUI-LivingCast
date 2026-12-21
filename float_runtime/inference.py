"""LivingCast adapter for DeepBrain AI FLOAT. See NOTICE.md for modifications."""
from types import SimpleNamespace

import cv2
import librosa
import numpy as np
import torch
from transformers import Wav2Vec2FeatureExtractor

from ..weights import EMOTION, SPEECH
from .models.float.FLOAT import FLOAT


def options(directory, device):
    """Inference settings for the released 512px checkpoint."""
    return SimpleNamespace(
        rank=device, input_size=512, fps=25.0, sampling_rate=16000, wav2vec_sec=2,
        wav2vec_model_path=str(directory / SPEECH), audio2emotion_path=str(directory / EMOTION),
        fix_noise_seed=True, seed=15, attention_window=2, only_last_features=False,
        audio_dropout_prob=0.1, ref_dropout_prob=0.1, emotion_dropout_prob=0.1,
        dim_a=512, dim_w=512, dim_h=1024, dim_m=20, dim_e=7, fmt_depth=8,
        num_heads=8, mlp_ratio=4.0, num_prev_frames=10, ode_atol=1e-5,
        ode_rtol=1e-5, torchdiffeq_ode_method="euler",
    )


class InferenceAgent:
    def __init__(self, directory, device):
        self.opt = options(directory, device)
        self.rank = device
        self.G = FLOAT(self.opt)
        # Keep parameters on the CPU until the checkpoint is loaded. Both
        # Wav2Vec networks have their own pretrained files.
        state = torch.load(directory / "float.pth", map_location="cpu", weights_only=True)
        params = dict(self.G.named_parameters())
        missing = [key for key in params if key not in state and "wav2vec2" not in key]
        if missing:
            raise ValueError(f"Incompatible FLOAT checkpoint. Missing parameters {missing[:3]}")
        with torch.no_grad():
            for key, value in state.items():
                if key in params:
                    params[key].copy_(value)
        del state, params
        self.G.eval().to(device)
        self.data_processor = Processor(self.opt)


class Processor:
    def __init__(self, opt):
        self.opt = opt
        self.detector = None
        self.audio_processor = Wav2Vec2FeatureExtractor.from_pretrained(
            opt.wav2vec_model_path, local_files_only=True)

    def portrait(self, source, crop):
        if isinstance(source, np.ndarray):
            rgb = source
        else:
            image = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Could not decode portrait {source.name}.")
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if crop:
            rgb = self._crop(rgb)
        side = self.opt.input_size
        resized = cv2.resize(rgb, (side, side), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(resized).float().sub_(127.5).div_(127.5)
        return tensor.permute(2, 0, 1).unsqueeze(0).to(self.opt.rank)

    def _crop(self, rgb):
        # Adapted from DeepBrain's generate.py. Use only the face detector,
        # without loading a landmark network for already prepared portraits.
        if self.detector is None:
            from face_alignment.detection.sfd import FaceDetector
            self.detector = FaceDetector(device=str(self.opt.rank))
        scale = 360.0 / rgb.shape[0]
        mode = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=mode)
        boxes = self.detector.detect_from_image(small)
        box = next((b for b in boxes if b[4] > 0.95), None)
        if box is None:
            raise ValueError("FLOAT found no face. Try a centered square portrait with crop off.")
        x1, y1, x2, y2 = (int(n / scale) for n in box[:4])
        pad = int(max((x2 - x1) // 2, (y2 - y1) // 2) * 1.6)
        x, y = int((x1 + x2) / 2), int((y1 + y2) / 2)
        padded = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
        region = padded[y:y + pad * 2, x:x + pad * 2]
        side = self.opt.input_size
        return cv2.resize(region, (side, side), interpolation=mode)

    def default_aud_loader(self, source):
        rate = self.opt.sampling_rate
        if isinstance(source, dict):
            waveform = source["waveform"]
            source_rate = int(source["sample_rate"])
            if waveform.ndim != 3 or waveform.shape[0] != 1 or source_rate <= 0:
                raise ValueError("Connect a single audio recording with a valid sample rate.")
            # ComfyUI AUDIO has shape [batch, channels, samples].
            audio = waveform[0].detach().to(device="cpu", dtype=torch.float32).mean(dim=0).numpy()
            if source_rate != rate:
                audio = librosa.resample(audio, orig_sr=source_rate, target_sr=rate)
        else:
            audio, _ = librosa.load(str(source), sr=rate, mono=True)
        if audio.size < 400 or not np.isfinite(audio).all():
            raise ValueError("Use a recording containing at least 25 ms of valid audio.")
        return self.audio_processor(audio, sampling_rate=rate, return_tensors="pt").input_values[0]
