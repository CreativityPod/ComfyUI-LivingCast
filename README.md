# ComfyUI-LivingCast

Turn a portrait and a voice recording into a **512 × 512 MP4** in ComfyUI. Clips are silent by default. Turn on `embed_audio` to include the voice.

## Installation

Use a working ComfyUI installation with Python 3.10+ and PyTorch 2.6+.

In **ComfyUI Manager**, search for **LivingCast** (package ID `comfyui-livingcast`), install it, then restart ComfyUI. See the [ComfyUI Manager installation guide](https://docs.comfy.org/installation/install_custom_node).

For a manual installation:

1. Place the extracted folder at `ComfyUI/custom_nodes/ComfyUI-LivingCast/`.
2. From the ComfyUI directory, install the [dependencies](requirements.txt) with the Python interpreter that runs ComfyUI.

   ```bash
   python -m pip install -r custom_nodes/ComfyUI-LivingCast/requirements.txt
   ```

   For Windows Portable, run this from the portable installation folder instead.

   ```powershell
   .\python_embeded\python.exe -m pip install -r .\ComfyUI\custom_nodes\ComfyUI-LivingCast\requirements.txt
   ```

3. Restart ComfyUI and refresh the browser.

**First run** — Stay online for the automatic model download. Allow about 2.5 GB of free space in your ComfyUI models directory.

## Render your first clip

1. Drag the [example workflow](example_workflows/LivingCast-test.json) onto the ComfyUI canvas.
2. In **Load Image**, choose a single portrait. A square image with a centered face works best.
3. In **Load Audio**, choose a short WAV recording.
4. Connect both loaders to **Living Cast • FLOAT to MP4** as shown in the example. Turn on `embed_audio` for sound.
5. Click **Queue**. Open the finished MP4 in `ComfyUI/output/LivingCast/dialogue/`. Each run creates a new numbered file.

**Upgrading an older workflow?** Use the updated example or replace the Living Cast node and reconnect both loaders. Check your settings before queuing.

If you run out of memory, set `batch_size` to `1` and turn off `keep_model_loaded`.

## LivingCast render API

Submit a portrait and a WAV directly to a running ComfyUI server. No workflow file is required. Open [`GET /api/livingcast/info`](http://127.0.0.1:8188/api/livingcast/info) to check that `render` is `true` and see the supported emotions and upload limits.

To reuse portraits saved by Story Continuity Engine, call `GET /api/livingcast/portraits`. The response contains a `portraits` array of filenames from `input/LivingCast/portraits/`, newest first by modification time. Only hash-named PNG, JPEG and WebP files directly in that folder are listed. A missing folder returns an empty list. Prefix the chosen filename with `LivingCast/portraits/` for the render request. Listing and reusing a portrait leave the original file in place.

### 1. Submit a clip

Place `portrait.png` in **the server’s** `ComfyUI/input/` folder. Run this command from **the client folder** containing `dialogue.wav`. The example produces a video with sound.

```bash
curl --fail-with-body http://127.0.0.1:8188/api/livingcast/render \
  -F portrait=portrait.png \
  -F audio=@dialogue.wav \
  -F embed_audio=true
```

| Form field | What to send |
| --- | --- |
| `portrait` | Required. PNG, JPEG or WebP path relative to `ComfyUI/input/`. |
| `audio` | Required. Mono or stereo WAV, 8–96 kHz, 25 ms to 120 seconds, up to 16 MiB. |
| `embed_audio` | Set to `true` for sound in the MP4. Defaults to `false`. |
| `keep_uploaded_audio` | Set to `true` to save the original WAV in `ComfyUI/input/LivingCast/audio/`. Defaults to `false`. |
| `fps` | Integer from 1 to 25. Defaults to 25. |
| `emotion` | An emotion such as `happy`, or `none` for automatic detection (default). |

### 2. Check progress

HTTP `202 Accepted` means the job is queued. Copy the `job_id` from the response.

```json
{"job_id": "a24e71c8-904a-4354-94fd-933992670253", "status": "queued"}
```

Replace the example ID below with yours. Repeat the status request while the job is `queued` or `running`. Stop if it reports `failed` or `cancelled`.

```bash
job_id=a24e71c8-904a-4354-94fd-933992670253
curl --fail-with-body "http://127.0.0.1:8188/api/livingcast/jobs/$job_id"
```

### 3. Download the MP4

When the status is `completed`, use the returned `video_url` relative to the server address, or run this in the same shell.

```bash
curl --fail "http://127.0.0.1:8188/api/livingcast/jobs/$job_id/video" -o clip.mp4
```

For later playback, save the completed job’s `video_path` alongside the server address. The path is relative to ComfyUI’s output folder. Use ComfyUI’s `/api/view` endpoint with `type=output`, `subfolder=LivingCast/dialogue` and the filename from that path. This works after the job URL expires as long as the MP4 stays in place.

To cancel a pending or running render, send `DELETE /api/livingcast/jobs/{job_id}` and check the status again. Use a trusted server and keep job URLs private.

For app integration, see the [JavaScript client](examples/livingcast-render.mjs). If your app submits workflows to ComfyUI’s `/api/prompt` endpoint, use the [three-node workflow example](examples/LivingCast-api.json) instead.

## Credits and license

LivingCast uses [FLOAT](https://github.com/deepbrainai-research/float) by Taekyung Ki, Dongchan Min and Gyeongsu Chae. LivingCast’s original contributions are licensed under [CC BY-NC 4.0](LICENSE.md). Review the [FLOAT licensing notice](float_runtime/NOTICE.md) before redistribution.
