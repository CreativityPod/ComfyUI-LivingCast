"""Prepare optional source audio for FFmpeg."""
from contextlib import contextmanager
from pathlib import Path
import tempfile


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
