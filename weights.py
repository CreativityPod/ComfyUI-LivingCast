"""Install only the required FLOAT files and verify the pinned snapshot."""
from functools import lru_cache
import hashlib
import logging
import os

REPOSITORY = "yuvraj108c/float"
REVISION = "91fe8ad510ca97ebd75bdfadb16b973daa1c903c"
SPEECH = "wav2vec2-base-960h"
EMOTION = "wav2vec-english-speech-emotion-recognition"
SHA256 = {
    "float.pth": "f5cd815510908284eca7c5b9e81bdd63fc4cbef761f83bfb8fbe5e2880b2b830",
    f"{SPEECH}/config.json": "e18816d9f4bdce9a7e76fff558f5c8761ee0ee56c8a426cd3ce6462dce170e21",
    f"{SPEECH}/preprocessor_config.json": "b225d617c025463b9e157e06afea8b90dc7078fc70b013c533328423e0486b4a",
    f"{SPEECH}/model.safetensors": "8aa76ab2243c81747a1f832954586bc566090c83a0ac167df6f31f0fa917d74a",
    f"{EMOTION}/config.json": "23f6cb8a08a91322d67d9f0f6741bc26ad5b87fde2aece61b0f8ff1d094767e2",
    f"{EMOTION}/preprocessor_config.json": "2c594304e9d9832162bedd5345051df29e8daf458a845cbed58c6ede23ceeae3",
    f"{EMOTION}/pytorch_model.bin": "f6470434ecf20ae93b22284ac83877984fb8765e332037c36a54df6607e3a206",
}


@lru_cache(maxsize=32)
def _digest(path, size, modified_ns, inode):
    # The stat fields invalidate this process-local cache when a file changes.
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_models(directory):
    missing = [name for name in SHA256 if not (directory / name).is_file()]
    if missing:
        if os.environ.get("HF_HUB_OFFLINE", "").upper() in {"1", "TRUE", "YES", "ON"}:
            raise FileNotFoundError(f"LivingCast is offline. Install {missing} under {directory}.")
        from huggingface_hub import snapshot_download

        logging.getLogger("LivingCast").info("Downloading %d FLOAT files to %s", len(missing), directory)
        try:
            snapshot_download(repo_id=REPOSITORY, revision=REVISION, local_dir=str(directory),
                              allow_patterns=missing, token=False)
        except Exception as exc:
            raise RuntimeError(
                f"FLOAT download failed. Check network access and disk space or install "
                f"https://huggingface.co/{REPOSITORY}/tree/{REVISION} in {directory}. {exc}"
            ) from exc

    for name, expected in SHA256.items():
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"FLOAT download incomplete. Missing {path}.")
        info = path.stat()
        if _digest(path, info.st_size, info.st_mtime_ns, info.st_ino) != expected:
            raise ValueError(
                f"FLOAT checksum mismatch for {path}. Move this file aside and queue again "
                "to download the supported version. Existing files are never overwritten."
            )
