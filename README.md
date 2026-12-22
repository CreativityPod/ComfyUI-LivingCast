# ComfyUI-LivingCast

Turn a portrait and a voice recording into a **512 × 512 MP4** in ComfyUI. Clips are silent by default. Turn on `embed_audio` to include the voice.

## Installation

Use a working ComfyUI installation with Python 3.10+ and PyTorch 2.6+.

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
4. In **Living Cast • FLOAT to MP4**, leave the `portrait` and `audio` paths blank. Enable `embed_audio` if you want sound.
5. Click **Queue**. Open the finished MP4 in `ComfyUI/output/LivingCast/dialogue/`. Each run creates a new numbered file.

If you run out of memory, set `batch_size` to `1` and turn off `keep_model_loaded`.

## Use an external app

Check [LivingCast on your local ComfyUI server](http://127.0.0.1:8188/livingcast/info) and use the [JavaScript client](examples/livingcast-render.mjs) to submit a portrait path and WAV. Both audio options default to off. Enable `keep_uploaded_audio` to save the original WAV in `ComfyUI/input/LivingCast/audio/`. Use a trusted server and keep job URLs private.

If your app already submits ComfyUI workflows, use the [API workflow example](examples/LivingCast-api.json).

## Credits and license

LivingCast uses [FLOAT](https://github.com/deepbrainai-research/float) by Taekyung Ki, Dongchan Min and Gyeongsu Chae. LivingCast’s original contributions are licensed under [CC BY-NC 4.0](LICENSE.md). Review the [FLOAT licensing notice](float_runtime/NOTICE.md) before redistribution.
