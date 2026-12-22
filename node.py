from contextlib import nullcontext
import logging
from pathlib import Path, PureWindowsPath
import time

import torch

from . import engine
from .audio_io import encoder_audio
from .encoder import save_clip, validate_key

_RUNTIME = engine.Runtime()
LOG = logging.getLogger("LivingCast")
EMOTIONS = ["none", "angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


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
    if not isinstance(image, torch.Tensor) or image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] != 3:
        raise ValueError("Connect one still RGB portrait to portrait_image.")
    return image[0].detach().clamp(0, 1).mul(255).round().to(
        device="cpu", dtype=torch.uint8).contiguous().numpy()


class RenderNode:
    CATEGORY = "Living Cast"
    FUNCTION = "render"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("relative_mp4",)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # Each submission produces a new clip, even when widget values are unchanged.
        return float("nan")

    @torch.inference_mode()
    def _render(self, image, speech_source, *, clip_key, crop, fps, batch_size, keep_model_loaded,
                portrait_cache_size, encoder, emotion, a_cfg_scale, r_cfg_scale, e_cfg_scale, seed,
                embed_audio):
        """Render prepared media from either the canvas or the HTTP queue."""
        import folder_paths
        import comfy.model_management as mm
        from comfy.utils import ProgressBar

        validate_key(clip_key)
        device = mm.get_torch_device()
        context = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
        with _RUNTIME.lock, context:
            start = time.perf_counter()
            stats = {"device": str(device), "fps": fps, "embed_audio": embed_audio}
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


class LivingCast(RenderNode):
    DESCRIPTION = "Connect a portrait and audio to render a 512×512 MP4 with optional AAC audio."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "portrait_image": ("IMAGE", {"tooltip": "Connect a single RGB portrait from Load Image."}),
            "driving_audio": ("AUDIO", {"tooltip": "Connect a recording from Load Audio."}),
            "clip_key": ("STRING", {"default": "livingcast"}),
            "crop": ("BOOLEAN", {"default": False}),
            "fps": ("INT", {"default": 25, "min": 1, "max": 25}),
            "batch_size": ("INT", {"default": 2, "min": 1, "max": 8}),
            "keep_model_loaded": ("BOOLEAN", {"default": True}),
            "portrait_cache_size": ("INT", {"default": 4, "min": 0, "max": 16}),
            "encoder": (["auto", "libx264"],),
            "emotion": (EMOTIONS,),
            "a_cfg_scale": ("FLOAT", {"default": 2.0, "min": 1.0, "step": 0.1}),
            "r_cfg_scale": ("FLOAT", {"default": 1.0, "min": 1.0, "step": 0.1}),
            "e_cfg_scale": ("FLOAT", {"default": 5.0, "min": 1.0, "step": 0.1}),
            "seed": ("INT", {"default": 982045898717762, "min": 0, "max": 2**53 - 1,
                             "control_after_generate": False}),
        }, "optional": {
            "embed_audio": ("BOOLEAN", {
                "default": False, "tooltip": "Include the source recording as an AAC track in the MP4."}),
        }}

    def render(self, portrait_image, driving_audio, clip_key, crop, fps, batch_size, keep_model_loaded,
               portrait_cache_size, encoder, emotion, a_cfg_scale, r_cfg_scale, e_cfg_scale, seed,
               embed_audio=False):
        if not isinstance(driving_audio, dict) or not {"waveform", "sample_rate"} <= driving_audio.keys():
            raise ValueError("Connect an AUDIO output to driving_audio.")
        return self._render(
            image=portrait_pixels(portrait_image), speech_source=driving_audio, clip_key=clip_key,
            crop=crop, fps=fps, batch_size=batch_size, keep_model_loaded=keep_model_loaded,
            portrait_cache_size=portrait_cache_size, encoder=encoder, emotion=emotion,
            a_cfg_scale=a_cfg_scale, r_cfg_scale=r_cfg_scale, e_cfg_scale=e_cfg_scale,
            seed=seed, embed_audio=embed_audio)
