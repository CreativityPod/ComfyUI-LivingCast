# ComfyUI-LivingCast

Turn a portrait and a spoken WAV file into a **512 × 512 H.264 MP4** with one ComfyUI node. LivingCast uses [FLOAT](https://github.com/deepbrainai-research/float) to animate the portrait. Clips are silent by default so your player can control dialogue timing. Enable `embed_audio` for a standalone video with sound.

[Installation](#installation) · [FLOAT models](#install-the-float-models) · [First clip](#render-your-first-clip) · [Settings](#settings) · [API](#comfyui-api) · [Troubleshooting](#troubleshooting) · [License](#license)

```text
Load Image ── IMAGE ──┐
                      ├── Living Cast • FLOAT to MP4 ──► MP4 with optional AAC audio
Load Audio ── AUDIO ──┘
```

LivingCast renders a complete clip before playback. For repeated dialogue, it can keep FLOAT loaded, reuse portrait features and decode frames in batches. It accepts media from other nodes or reads files from ComfyUI's input directory, then streams decoded frames to FFmpeg.

## Installation

This package includes the FLOAT inference code. It runs as one manually installed ComfyUI node. No other custom nodes or registry account are required. Python libraries and model weights are installed separately.

1. Start with a working ComfyUI environment and its device-specific PyTorch installation. Use Python 3.10 or newer and PyTorch 2.6 or newer. Keep the existing CUDA or MPS build.
2. Place the extracted folder at `ComfyUI/custom_nodes/ComfyUI-LivingCast`. Check that `__init__.py`, `requirements.txt` and `float_runtime/` are directly inside it.
3. Install the [dependencies](requirements.txt) with the same Python interpreter that starts ComfyUI. Run the command below from the directory containing ComfyUI's `main.py`.
4. Restart ComfyUI and refresh the browser. Search for **Living Cast • FLOAT to MP4** or open the [example workflow](example_workflows/LivingCast-test.json).

```bash
python -m pip install -r custom_nodes/ComfyUI-LivingCast/requirements.txt
```

For Windows Portable, run this command from the portable root containing the `ComfyUI` and `python_embeded` folders.

```powershell
.\python_embeded\python.exe -m pip install -r .\ComfyUI\custom_nodes\ComfyUI-LivingCast\requirements.txt
```

LivingCast uses FFmpeg on the server's PATH when available and otherwise uses the executable from `imageio-ffmpeg`. Software encoding requires `libx264`.

## Install the FLOAT models

**Queue the first render while connected to the internet.** LivingCast automatically downloads missing files from a [pinned Hugging Face snapshot](https://huggingface.co/yuvraj108c/float/tree/91fe8ad510ca97ebd75bdfadb16b973daa1c903c). The complete set is about 2.5 GB. The destination is `float/` under ComfyUI's configured models directory. Existing matching files are reused.

LivingCast checks the SHA-256 digest of each file before loading the model and caches the results for unchanged files during the session. A mismatch stops the render and identifies the file. Move that file aside, then queue again. Changing the contents of a loaded model requires restarting ComfyUI.

### Offline setup

Copy the seven files from the pinned snapshot or a working installation. Set `HF_HUB_OFFLINE=1` before starting ComfyUI to disable Hugging Face downloads. Keep `crop` off for fully offline use unless you have already run the optional SFD face detector once with internet access. Its weights are cached separately by the face alignment library.

```text
ComfyUI/models/float/
├── float.pth
├── wav2vec2-base-960h/
│   ├── config.json
│   ├── model.safetensors
│   └── preprocessor_config.json
└── wav2vec-english-speech-emotion-recognition/
    ├── config.json
    ├── preprocessor_config.json
    └── pytorch_model.bin
```

The main checkpoint animates the portrait. The two Wav2Vec folders supply the speech and emotion encoders. Keep both folders even if you select an emotion manually.

## Render your first clip

1. Drag [LivingCast-test.json](example_workflows/LivingCast-test.json) onto the ComfyUI canvas after installing or updating LivingCast and restarting ComfyUI.
2. In **1 · Load portrait** (Load Image), upload or select a single still image. A square, centered portrait works best.
3. In **2 · Load speech** (Load Audio), upload or select a short recording. The example filenames are placeholders. You can use your own filenames.
4. Leave the `portrait` and `audio` text fields blank in **3 · Living Cast**. The two connected loaders supply the media directly.
5. For a clip with sound, turn on `embed_audio`. Queue the workflow and open `ComfyUI/output/LivingCast/dialogue/livingcast_00001.mp4` in a media player. Each run creates a new numbered clip. The canvas preview may be muted.

To build the workflow manually, connect **Load Image → IMAGE** to `portrait_image` and **Load Audio → AUDIO** to `driving_audio` on **Living Cast → Living Cast • FLOAT to MP4**. Connected audio is mixed to mono and resampled to 16 kHz for FLOAT.

Each connected input overrides its corresponding path independently. With a socket disconnected, enter a path **relative to the server's ComfyUI input directory** in the corresponding text field. The file inputs accept PNG, JPEG or WebP portraits and WAV recordings, such as `portraits/amy.webp` and `voices/line-01.wav`.

## Settings

| Control | Default | What it does |
| --- | --- | --- |
| `clip_key` | `livingcast` | Sets the output basename. Use 1–96 ASCII letters, digits, underscores or hyphens. |
| `embed_audio` | Off | Encode the source recording as an AAC track in the MP4. Leave off if your player already plays the speech. |
| `keep_uploaded_audio` | On | Turn off to delete the verified LivingCast WAV upload after the MP4 is saved. See [audio handling](#audio-handling). |
| `crop` | Off | Enables FLOAT face detection and cropping. With cropping off, non-square images stretch to fit the square frame. |
| `fps` | 25 | Selects 1–25 output fps. FLOAT samples motion at 25 fps. At 20 fps, LivingCast decodes about 20% fewer frames. Duration rounds up by less than one output frame. |
| `batch_size` | 2 | Decodes 1–8 frames at a time. Try 1 for lower memory use or 4 for throughput. Failed batches retry at smaller sizes. |
| `keep_model_loaded` | On | Retains a private FLOAT instance between jobs. Turn it off and run once to release the model and cached portraits after the job. |
| `portrait_cache_size` | 4 | Remembers up to 16 portraits by image content and crop setting. Set to 0 to clear and disable the cache. |
| `encoder` | `auto` | Tries VideoToolbox on macOS with MPS and falls back to `libx264`. Select `libx264` to force software encoding. |
| `emotion` | `none` | Predicts emotion from speech. Choose an explicit emotion to override prediction. |
| `a_cfg_scale`, `r_cfg_scale`, `e_cfg_scale` | 2, 1, 5 | Adjust audio and emotion guidance. The reference control is preserved for workflow compatibility. The upstream guided sampling equation does not independently weight the reference. |
| `seed` | Fixed | Keep this constant when comparing settings. |

### Audio handling

The toggles are independent. Both are optional in API prompts. Omitting them produces a silent video and keeps the recording.

- **Embedding** uses the source recording before FLOAT converts it to 16 kHz mono. FFmpeg encodes the voice and video in one pass. For a connected `driving_audio` input, LivingCast creates a temporary WAV for FFmpeg and removes it after encoding, including retries or errors. With a file path, FFmpeg reads the WAV directly.
- **Cleanup** applies only to the `audio` path under `ComfyUI/input/LivingCast/audio/`. The filename must match the SHA-256 digest of the WAV contents, such as `<64 lowercase hex digits>.wav`. ComfyUI's numbered duplicate suffix is accepted. Both the path and the file must remain unchanged during rendering.
- **Protected inputs** include ordinary files, symlinks and connected audio, including **Load Audio** uploads. A connected waveform has no reliable source path. Failed renders leave the source in place. When another visible queued or running job directly references the upload, LivingCast skips cleanup. Keep retention on if other clients may reuse the file.

For a disposable upload, pass the relative path in `audio`, leave `driving_audio` disconnected and set `keep_uploaded_audio` to `false`. To rerun after deletion, upload the WAV again. No other files in the folder are removed.

### Hardware and performance

| ComfyUI device | FLOAT inference | H.264 encoder in auto mode |
| --- | --- | --- |
| Apple Silicon | MPS | VideoToolbox, then `libx264` if unavailable |
| NVIDIA | CUDA | CPU `libx264` without an NVENC requirement |
| CPU | PyTorch CPU | CPU `libx264` |

CPU rendering, MPS decoding and VideoToolbox encoding have been tested with Python 3.12, PyTorch 2.13 and Transformers 5.12. CUDA device selection has automated coverage. End-to-end NVIDIA hardware testing is pending.

Queue a second line with the same portrait to check reuse. The ComfyUI console reports `model_hit`, `portrait_hit`, `seconds`, `render_fps`, the encoder and the actual batch size. Compare repeated runs with identical inputs to measure throughput without including the initial model load.

The decoder reuses a coordinate grid at each resolution and shares read-only portrait features across frames in a batch. LivingCast's private cache sits outside ComfyUI's normal model offloading. Keeping it loaded alongside other workflows can consume extra GPU memory, especially if another workflow loads large models.

## ComfyUI API

[LivingCast-api.json](examples/LivingCast-api.json) uses a single node with file paths, so API clients can skip the canvas loaders. The node class is `LivingCastFLOAT`. The example uses node ID `6`.

1. Place the media in the server's input directory. Set `graph["6"]["inputs"]["portrait"]` and `graph["6"]["inputs"]["audio"]` to their relative paths.
2. Wrap the graph in a JSON object under the `prompt` key and send it to `POST /prompt`.
3. Use the returned `prompt_id` to poll `GET /history/{prompt_id}` until the job finishes. Read `history[prompt_id]["outputs"]["6"]`.
4. Use the `filename`, `subfolder` and `type` from `images[0]` as query parameters for `GET /view` to retrieve the MP4.

The node also returns a video descriptor in `gifs[0]`, run statistics in `livingcast[0]` and the relative MP4 path through its `relative_mp4` string socket. The statistics include `embed_audio` and `audio_cleanup`. The cleanup result is `kept`, `deleted`, `not_managed`, `in_use`, `changed`, `hash_mismatch` or `cleanup_failed`.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Missing `LivingCastFLOAT` | Check for a nested ZIP folder, restart ComfyUI and inspect startup import errors. |
| Dependency import error | Rerun the installation command using the Python interpreter that launches ComfyUI. Check the server log for the missing package. |
| Model download failed | Check network access, free space and permissions on the configured models directory. For offline setup, use the exact pinned snapshot. |
| Checksum mismatch | Move the reported file out of the model folder and queue again while online. A different model revision may have different hashes. |
| Device mismatch on macOS | Confirm that ComfyUI selected MPS and that the current LivingCast folder has its own `float_runtime/` directory. |
| No face detected | Use a centered square portrait with `crop` off. |
| Out of GPU memory | Set `batch_size` to 1, reduce the portrait cache and disable model retention. Restart ComfyUI to release existing cached models immediately. |
| FFmpeg reports an unknown encoder | Check the FFmpeg executable on ComfyUI's `PATH`. It takes precedence over `imageio-ffmpeg`. Use a build with `libx264`. |

## Development and credits

Run `python -m unittest discover -s tests -v` from the LivingCast repository with ComfyUI's Python. The unit tests require no model weights. Use the [test workflow](example_workflows/LivingCast-test.json) to check actual rendering on your hardware.

After the first render, run the [decoder benchmark](tests/benchmark_decoder.py) from the ComfyUI root. Replace `mps` with `cuda` or `cpu` to select another device.

```bash
python custom_nodes/ComfyUI-LivingCast/tests/benchmark_decoder.py models --device mps
```

The benchmark measures two-frame batches with synthetic inputs. It compares rebuilding the coordinate grids, caching them and sharing portrait features with the grids cached. It checks for byte-identical RGB output. Timings include conversion to CPU RGB bytes and exclude model loading, motion sampling and MP4 encoding.

Model architecture and inference are adapted from [DeepBrain AI FLOAT](https://github.com/deepbrainai-research/float/tree/3b5b2dfc3e65df26e7fbba17d9adb3f43747851c) by Taekyung Ki, Dongchan Min and Gyeongsu Chae. See [source attribution and changes](float_runtime/NOTICE.md).

## License

LivingCast's original contributions are licensed under [CC BY-NC 4.0](LICENSE.md). You may share and adapt these contributions for noncommercial purposes with attribution and notice of changes.

