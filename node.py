from contextlib import nullcontext
import logging
from pathlib import Path, PureWindowsPath
import time

import torch

from . import engine
from .audio_io import cleanup_upload, encoder_audio, managed_upload
from .encoder import save_clip, validate_key

_RUNTIME = engine.Runtime()
LOG = logging.getLogger("LivingCast")


def input_file(root, name, extensions):
    root = Path(root).resolve()
    parts = PureWindowsPath(name)
    if parts.anchor or ".." in parts.parts or ":" in name:
        raise ValueError("Use a relative path inside ComfyUI/input.")
    file = root.joinpath(*parts.parts).resolve()
    file.relative_to(root)
    if file.suffix.lower() not in extensions or not file.is_file():
        raise ValueError(f"Expected {', '.join(extensions)} in ComfyUI/input. Check {name!r}.")
    return file


def portrait_pixels(image):
    """Convert a single ComfyUI IMAGE to the RGB bytes used by FLOAT."""
    if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] != 3:
        raise ValueError("Connect one still RGB portrait to portrait_image.")
    return image[0].detach().clamp(0, 1).mul(255).round().to(
        device="cpu", dtype=torch.uint8).contiguous().numpy()


class LivingCast:
    CATEGORY = "Living Cast"
    FUNCTION = "render"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("relative_mp4",)
    DESCRIPTION = "Render a 512×512 MP4 with optional AAC audio. Connected inputs override their file paths. Missing FLOAT weights download on first use."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "portrait": ("STRING", {"default": "portrait.png", "tooltip": "Portrait path under ComfyUI/input. Ignored when portrait_image is connected."}),
            "audio": ("STRING", {"default": "dialogue.wav", "tooltip": "WAV path under ComfyUI/input. Ignored when driving_audio is connected."}),
            "clip_key": ("STRING", {"default": "livingcast"}),
            "crop": ("BOOLEAN", {"default": False}),
            "fps": ("INT", {"default": 25, "min": 1, "max": 25}),
            "batch_size": ("INT", {"default": 2, "min": 1, "max": 8}),
            "keep_model_loaded": ("BOOLEAN", {"default": True}),
            "portrait_cache_size": ("INT", {"default": 4, "min": 0, "max": 16}),
            "encoder": (["auto", "libx264"],),
            "emotion": (["none", "angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"],),
            "a_cfg_scale": ("FLOAT", {"default": 2.0, "min": 1.0, "step": 0.1}),
            "r_cfg_scale": ("FLOAT", {"default": 1.0, "min": 1.0, "step": 0.1}),
            "e_cfg_scale": ("FLOAT", {"default": 5.0, "min": 1.0, "step": 0.1}),
            "seed": ("INT", {"default": 982045898717762, "min": 0, "max": 2**53 - 1,
                             "control_after_generate": False}),
        }, "optional": {
            "portrait_image": ("IMAGE", {"tooltip": "Connect Load Image to override the portrait path."}),
            "driving_audio": ("AUDIO", {"tooltip": "Connect Load Audio to override the audio path."}),
            "embed_audio": ("BOOLEAN", {
                "default": False, "tooltip": "Include the source recording as an AAC track in the MP4."}),
            "keep_uploaded_audio": ("BOOLEAN", {
                "default": True, "tooltip": "Turn off to delete verified LivingCast/audio uploads after a successful render. Connected audio and other files are preserved."}),
        }}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # Input files may be replaced in place. Queueing explicitly creates a new clip.
        return float("nan")

    @torch.inference_mode()
    def render(self, portrait, audio, clip_key, crop, fps, batch_size, keep_model_loaded,
               portrait_cache_size, encoder, emotion, a_cfg_scale, r_cfg_scale, e_cfg_scale, seed,
               portrait_image=None, driving_audio=None, embed_audio=False, keep_uploaded_audio=True):
        import folder_paths
        import comfy.model_management as mm
        from comfy.utils import ProgressBar

        validate_key(clip_key)
        root = folder_paths.get_input_directory()
        image = (portrait_pixels(portrait_image) if portrait_image is not None else
                 input_file(root, portrait, (".png", ".jpg", ".jpeg", ".webp")))
        speech_source = driving_audio if driving_audio is not None else input_file(root, audio, (".wav",))
        device = mm.get_torch_device()
        context = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
        with _RUNTIME.lock, context:
            start = time.perf_counter()
            stats = {"device": str(device), "fps": fps, "embed_audio": embed_audio}
            upload = None
            if keep_uploaded_audio is False and driving_audio is None:
                upload = managed_upload(root, audio, speech_source)
            try:
                mm.throw_exception_if_processing_interrupted()
                stats["model_hit"] = _RUNTIME.load(folder_paths.models_dir, device)
                agent = _RUNTIME.agent
                face, stats["portrait_hit"] = _RUNTIME.portrait(image, crop, portrait_cache_size)
                speech = agent.data_processor.default_aud_loader(speech_source).unsqueeze(0)
                mm.throw_exception_if_processing_interrupted()
                motion = agent.G.sample(
                    {"r_s": face[1], "a": speech}, a_cfg_scale=a_cfg_scale,
                    r_cfg_scale=r_cfg_scale, e_cfg_scale=e_cfg_scale,
                    emo=None if emotion == "none" else emotion, seed=seed, nfe=10)
                indices = engine.frame_indices(speech.shape[-1], agent.opt.sampling_rate, fps, motion.size(1))
                selected = motion[0].index_select(0, torch.tensor(indices, device=device))
                stats["frames"] = len(indices)

                def batches():
                    progress = ProgressBar(len(indices))
                    return engine.decode_batches(agent.G.motion_autoencoder.dec, face, selected,
                                                 batch_size, mm.throw_exception_if_processing_interrupted,
                                                 progress.update, stats)

                with encoder_audio(speech_source, embed_audio) as audio_path:
                    output, stats["encoder"] = save_clip(folder_paths.get_output_directory(), clip_key,
                                                         fps, device.type, encoder, batches, audio_path)
                stats["audio_cleanup"] = "kept"
                if keep_uploaded_audio is False:
                    mm.throw_exception_if_processing_interrupted()
                    stats["audio_cleanup"] = cleanup_upload(speech_source, upload)
            finally:
                if not keep_model_loaded:
                    _RUNTIME.clear()
            elapsed = time.perf_counter() - start
            stats.update(seconds=round(elapsed, 3), render_fps=round(len(indices) / elapsed, 2))
            LOG.info("LivingCast %s %s", output, stats)
            item = {"type": "output", "filename": output.name, "subfolder": output.parent.as_posix()}
            return {"ui": {"images": [item], "animated": [True],
                           "gifs": [dict(item, format="video/h264-mp4", frame_rate=fps)],
                           "livingcast": [stats]}, "result": (output.as_posix(),)}
