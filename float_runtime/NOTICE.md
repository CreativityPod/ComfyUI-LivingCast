# FLOAT source attribution and permissions

This directory contains local adaptations of [FLOAT, Generative Motion Latent Flow Matching for Audio-driven Talking Portrait](https://github.com/deepbrainai-research/float/tree/3b5b2dfc3e65df26e7fbba17d9adb3f43747851c) by Taekyung Ki, Dongchan Min and Gyeongsu Chae, DeepBrain AI, ICCV 2025.

The original [LICENSE.md](LICENSE.md) is preserved verbatim and states [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The authors' [README at the same revision](https://github.com/deepbrainai-research/float/blob/3b5b2dfc3e65df26e7fbba17d9adb3f43747851c/README.md#license) instead specifies [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) and research use only. Its restriction covers inference code and checkpoints. Resolve this discrepancy with DeepBrain AI before distributing adaptations. The authors list daniel@deepbrain.io for licensing inquiries.

## Changes in this research build

- Adapted the upstream model modules for package-relative imports, PyTorch module initialization and current Transformers APIs.
- Replaced the command-line entry point and preprocessing in generate.py with a ComfyUI adapter, optional SFD detection, explicit device selection and CPU checkpoint loading.
- Retained the original motion and speech architectures. Removed unused inference paths, cached decoder coordinate grids, shared tensors across batches and used LivingCast's streamed output path.
- Kept checkpoint files external. The [pinned model snapshot](https://huggingface.co/yuvraj108c/float/tree/91fe8ad510ca97ebd75bdfadb16b973daa1c903c) includes the FLOAT checkpoint, [Wav2Vec2](https://huggingface.co/facebook/wav2vec2-base-960h) and [Rob Field's emotion model](https://huggingface.co/r-f/wav2vec-english-speech-emotion-recognition). Third-party materials retain their own terms.
