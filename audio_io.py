"""Prepare optional MP4 audio and manage disposable Living Cast uploads."""
from contextlib import contextmanager
import hashlib
import logging
from pathlib import Path, PureWindowsPath
import re
import sys
import tempfile

LOG = logging.getLogger("LivingCast")
UPLOAD = re.compile(r"([a-f0-9]{64})(?: \(\d+\))?\.wav")


@contextmanager
def encoder_audio(source, embed):
    """Use the original recording, independent of FLOAT's mono 16 kHz input."""
    if not embed:
        yield None
    elif isinstance(source, Path):
        yield source
    else:
        import soundfile

        # FFmpeg already uses stdin for RGB. Keep this WAV through encoder
        # retries and close it before FFmpeg opens it (including on Windows).
        with tempfile.TemporaryDirectory(prefix="livingcast-") as directory:
            path = Path(directory) / "voice.wav"
            samples = source["waveform"][0].detach().float().cpu().transpose(0, 1).numpy()
            soundfile.write(path, samples, int(source["sample_rate"]), subtype="FLOAT")
            yield path


def _identity(path):
    info = path.lstat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def managed_upload(root, name, source):
    """Only a direct, hash-named WAV in the uploader's reserved directory qualifies."""
    if not isinstance(source, Path) or not UPLOAD.fullmatch(source.name):
        return None
    relative = PureWindowsPath(name)
    if relative.parts != ("LivingCast", "audio", source.name):
        return None
    expected = Path(root).resolve().joinpath(*relative.parts)
    # input_file has already resolved the source, including any symlinks.
    if source != expected or expected.is_symlink():
        return None
    return _identity(source)


def _other_job_uses(path):
    """Check direct file references visible in ComfyUI's queue before unlinking."""
    server = getattr(sys.modules.get("server"), "PromptServer", None)
    queue = getattr(getattr(server, "instance", None), "prompt_queue", None)
    if queue is None:
        return False
    from comfy_execution.utils import get_executing_context

    current = get_executing_context()
    snapshot = getattr(queue, "get_current_queue_volatile", None) or queue.get_current_queue
    running, pending = snapshot()
    for job in [*running, *pending]:
        for node_id, node in job[2].items():
            if current and job[1] == current.prompt_id and node_id == current.node_id:
                continue
            for value in node.get("inputs", {}).values():
                if isinstance(value, str) and value.removesuffix(" [input]").replace("\\", "/").endswith(path.name):
                    return True
    return False


def cleanup_upload(path, identity):
    """Call only after the complete MP4 has been published successfully."""
    if identity is None:
        return "not_managed"
    try:
        if _other_job_uses(path):
            return "in_use"
        if path.resolve() != path or _identity(path) != identity:
            return "changed"
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != UPLOAD.fullmatch(path.name)[1]:
            return "hash_mismatch"
        if path.resolve() != path or _identity(path) != identity:
            return "changed"
        path.unlink()
        return "deleted"
    except Exception as exc:
        # A cleanup failure should never invalidate the finished clip.
        LOG.warning("LivingCast saved the MP4 but could not clean up the upload. %s", exc)
        return "cleanup_failed"
