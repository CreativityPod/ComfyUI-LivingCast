"""Single-use audio for the workflow queued by POST /api/livingcast/render."""
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from threading import Lock
from uuid import uuid4

import torch

from .node import RenderNode, input_file

MAX_WAV_BYTES = 16 * 1024 * 1024
MAX_SECONDS = 120
MAX_PENDING_BYTES = 128 * 1024 * 1024
MAX_PENDING = 64


@dataclass(frozen=True)
class Upload:
    portrait: str
    wav: bytes
    emotion: str
    fps: int


class UploadStore:
    """The server reserves bytes before enqueue. The ComfyUI worker claims them once."""
    def __init__(self):
        self._lock = Lock()
        self._pending = {}

    def reserve(self, prompt_id, upload):
        with self._lock:
            used = sum(len(item.wav) for item in self._pending.values())
            if len(self._pending) >= MAX_PENDING or used + len(upload.wav) > MAX_PENDING_BYTES:
                raise BufferError("LivingCast audio queue is full. Retry later.")
            self._pending[prompt_id] = upload

    def pop(self, prompt_id):
        with self._lock:
            return self._pending.pop(prompt_id, None)


uploads = UploadStore()


def validate_wav(data):
    import soundfile as sf

    try:
        with sf.SoundFile(BytesIO(data)) as audio:
            if audio.format not in ("WAV", "WAVEX") or audio.channels not in (1, 2):
                raise ValueError("Use a mono or stereo WAV file.")
            if not 8000 <= audio.samplerate <= 96000 or not 0.025 <= audio.frames / audio.samplerate <= MAX_SECONDS:
                raise ValueError(f"Use 8–96 kHz audio between 25 ms and {MAX_SECONDS} seconds.")
    except sf.LibsndfileError as exc:
        raise ValueError("Could not read the WAV file.") from exc


def save_upload(root, data):
    """Keep the exact request bytes. Never use a client-provided filename."""
    root = Path(root).resolve()
    folder = root / "LivingCast" / "audio"
    if folder.resolve() != folder:
        raise ValueError("LivingCast audio directory must not be a symlink.")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{uuid4().hex}.wav"
    stream = target.open("xb")
    try:
        with stream:
            stream.write(data)
    except OSError:
        target.unlink(missing_ok=True)
        raise
    return target.relative_to(root).as_posix()


class LivingCastApi(RenderNode):
    DESCRIPTION = ("Queued by POST /api/livingcast/render. The request supplies the portrait and WAV. "
                   "Use Living Cast • FLOAT to MP4 for manual workflows.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "embed_audio": ("BOOLEAN", {"default": False, "tooltip": "Add AAC audio to the MP4."}),
            "keep_uploaded_audio": ("BOOLEAN", {"default": False, "tooltip":
                "Save the original WAV in ComfyUI/input/LivingCast/audio/ when rendering starts."}),
        }}

    def render(self, embed_audio=False, keep_uploaded_audio=False):
        import folder_paths
        import soundfile as sf
        from comfy_execution.utils import get_executing_context

        context = get_executing_context()
        upload = uploads.pop(context.prompt_id) if context else None
        if upload is None:
            raise ValueError("No pending WAV. Submit a new request to POST /api/livingcast/render.")

        root = folder_paths.get_input_directory()
        image = input_file(root, upload.portrait, (".png", ".jpg", ".jpeg", ".webp"))
        audio = None
        if keep_uploaded_audio:
            audio = save_upload(root, upload.wav)
            speech_source = input_file(root, audio, (".wav",))
        else:
            samples, rate = sf.read(BytesIO(upload.wav), dtype="float32", always_2d=True)
            speech_source = {"waveform": torch.from_numpy(samples.T).unsqueeze(0), "sample_rate": rate}

        # A saved timeline must never pick up another line if a numbered clip is deleted.
        result = self._render(
            image=image, speech_source=speech_source, embed_audio=embed_audio,
            clip_key=f"livingcast_{uuid4().hex}", fps=upload.fps, emotion=upload.emotion,
            crop=False, batch_size=2, keep_model_loaded=True, portrait_cache_size=4, encoder="auto",
            a_cfg_scale=2.0, r_cfg_scale=1.0, e_cfg_scale=5.0, seed=982045898717762)
        stats = result["ui"]["livingcast"][0]
        stats["audio_cleanup"] = "kept" if audio else "in_memory"
        stats["audio_path"] = audio
        return result
