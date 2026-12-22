"""Stream RGB batches and optionally encode the source audio into a local MP4."""
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

LOG = logging.getLogger("LivingCast")


class EncoderError(RuntimeError):
    pass


def ffmpeg_path():
    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        return get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:
        raise EncoderError("Install FFmpeg with libx264 on PATH or install imageio-ffmpeg.") from exc


def encoders(device_type, mode):
    if mode == "auto" and device_type == "mps" and sys.platform == "darwin":
        return ("h264_videotoolbox", "libx264")
    return ("libx264",)


def _stream(exe, target, codec, fps, batches, audio_path=None):
    settings = (["-b:v", "4M", "-allow_sw", "0"] if codec == "h264_videotoolbox"
                else ["-preset", "veryfast", "-crf", "19"])
    audio = ["-an"] if audio_path is None else [
        "-f", "wav", "-i", str(audio_path), "-map", "0:v:0", "-map", "1:a:0",
        "-map_metadata", "-1", "-c:a", "aac", "-b:a", "160k",
    ]
    cmd = [exe, "-hide_banner", "-loglevel", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s:v", "512x512",
           "-framerate", str(fps), "-i", "pipe:0", *audio, "-c:v", codec,
           *settings, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)]
    with tempfile.TemporaryFile() as errors:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                              stderr=errors) as process:
            try:
                for batch in batches():
                    process.stdin.write(batch)
                process.stdin.close()
                status = process.wait(timeout=60)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                process.kill()
                process.wait()
            except BaseException:
                process.kill()
                raise
            else:
                if status == 0 and target.stat().st_size > 0:
                    return
        errors.seek(0)
        detail = errors.read(2048).decode("utf-8", "replace")
        raise EncoderError(f"FFmpeg failed with {codec}. {detail}")


def validate_key(clip_key):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,96}", clip_key):
        raise ValueError("Use 1 to 96 letters, digits, underscores or hyphens for clip_key.")


def save_clip(root, clip_key, fps, device_type, mode, batches, audio_path=None):
    """batches is a factory so an encoder retry can reuse the sampled motion."""
    validate_key(clip_key)
    root = Path(root).resolve()
    folder = root / "LivingCast" / "dialogue"
    folder.resolve().relative_to(root)
    folder.mkdir(parents=True, exist_ok=True)
    exe = ffmpeg_path()
    with tempfile.NamedTemporaryFile(dir=folder, suffix=".mp4", prefix=".render-", delete=False) as f:
        temp = Path(f.name)
    try:
        for codec in encoders(device_type, mode):
            try:
                _stream(exe, temp, codec, fps, batches, audio_path)
                break
            except EncoderError as exc:
                if codec == "libx264":
                    raise
                LOG.warning("LivingCast hardware encoding unavailable. Retrying with libx264. %s", exc)

        # Reserve a fresh name even if another worker publishes at the same time.
        for counter in range(1, 1_000_000_000):
            dest = folder / f"{clip_key}_{counter:05}.mp4"
            try:
                dest.touch(exist_ok=False)
            except FileExistsError:
                continue
            try:
                os.replace(temp, dest)
            except BaseException:
                dest.unlink(missing_ok=True)
                raise
            return dest.relative_to(root), codec
        raise EncoderError("Too many clips with this key.")
    finally:
        temp.unlink(missing_ok=True)
