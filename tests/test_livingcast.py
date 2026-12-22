"""Run with the ComfyUI Python environment. No weights or server required."""
import importlib
import json
from pathlib import Path
import sys
import tempfile
import hashlib
import os
import shutil
import subprocess
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
pkg = importlib.import_module(ROOT.name)
node, engine, encoder = pkg.node, pkg.engine, pkg.encoder
audio_io = pkg.audio_io


class AudioTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        folder = self.root / "LivingCast" / "audio"
        folder.mkdir(parents=True)
        content = b"test upload"
        self.wav = folder / (hashlib.sha256(content).hexdigest() + ".wav")
        self.wav.write_bytes(content)
        self.name = self.wav.relative_to(self.root).as_posix()

    def test_cleanup_only_verified_uploads(self):
        for path in (self.root / self.wav.name, self.wav.parent / "manual.wav"):
            path.write_bytes(self.wav.read_bytes())
            name = path.relative_to(self.root).as_posix()
            self.assertIsNone(audio_io.managed_upload(self.root, name, path))
        self.assertIsNone(audio_io.managed_upload(self.root, self.name, {}))
        self.assertIsNone(audio_io.managed_upload(self.root, "alias.wav", self.wav))
        identity = audio_io.managed_upload(self.root, self.name, self.wav)
        self.assertEqual(audio_io.cleanup_upload(self.wav, identity), "deleted")
        self.assertFalse(self.wav.exists())

    def test_replaced_or_unverified_upload_survives(self):
        identity = audio_io.managed_upload(self.root, self.name, self.wav)
        self.wav.write_bytes(b"changed during rendering")
        self.assertEqual(audio_io.cleanup_upload(self.wav, identity), "changed")
        identity = audio_io.managed_upload(self.root, self.name, self.wav)
        self.assertEqual(audio_io.cleanup_upload(self.wav, identity), "hash_mismatch")
        self.assertTrue(self.wav.exists())

    def test_queued_upload_survives(self):
        identity = audio_io.managed_upload(self.root, self.name, self.wav)
        current = SimpleNamespace(prompt_id="current", node_id="6")
        context = SimpleNamespace(get_executing_context=lambda: current)
        job = {"6": {"inputs": {"audio": self.name}}}
        queue = Mock()
        server = SimpleNamespace(PromptServer=SimpleNamespace(instance=SimpleNamespace(prompt_queue=queue)))
        running = [(0, "current", job)]
        with patch.dict(sys.modules, {"server": server, "comfy_execution.utils": context}):
            queue.get_current_queue_volatile.return_value = (running, [(1, "next", job)])
            self.assertEqual(audio_io.cleanup_upload(self.wav, identity), "in_use")
            self.assertTrue(self.wav.exists())
            queue.get_current_queue_volatile.return_value = (running, [])
            self.assertEqual(audio_io.cleanup_upload(self.wav, identity), "deleted")

    def test_render_failure_preserves_upload(self):
        params = json.loads((ROOT / "examples/LivingCast-api.json").read_text())["6"]["inputs"]
        params.update(audio=self.name, keep_uploaded_audio=False, embed_audio=True)
        (self.root / params["portrait"]).touch()
        paths = Mock(models_dir=self.root)
        paths.get_input_directory.return_value = self.root
        comfy = Mock()
        comfy.model_management.get_torch_device.return_value = torch.device("cpu")
        modules = {"folder_paths": paths, "comfy": comfy, "comfy.model_management": comfy.model_management,
                   "comfy.utils": comfy.utils}
        runtime = Mock(lock=threading.Lock())
        runtime.portrait.return_value = ((None, None, []), False)
        runtime.agent.data_processor.default_aud_loader.return_value = torch.zeros(1600)
        runtime.agent.opt.sampling_rate = 16000
        runtime.agent.G.sample.return_value = torch.zeros(1, 3, 512)
        with patch.dict(sys.modules, modules), patch.object(node, "_RUNTIME", runtime), \
                patch.object(node, "save_clip", side_effect=encoder.EncoderError("failed")):
            with self.assertRaises(encoder.EncoderError):
                node.LivingCast().render(**params)
        self.assertTrue(self.wav.exists())

    def test_connected_audio_temp_cleanup_on_exception(self):
        source = {"waveform": torch.zeros(1, 1, 1600), "sample_rate": 16000}
        with audio_io.encoder_audio(source, False) as path:
            self.assertIsNone(path)
        with self.assertRaises(InterruptedError):
            with audio_io.encoder_audio(source, True) as path:
                self.assertTrue(path.is_file())
                raise InterruptedError()
        self.assertFalse(path.exists())

    @unittest.skipUnless(shutil.which("ffprobe"), "ffprobe required for stream inspection")
    def test_real_mp4_tracks(self):
        source = {"waveform": torch.zeros(1, 2, 4800), "sample_rate": 24000}
        for embed in (False, True):
            with audio_io.encoder_audio(source, embed) as path:
                out, _ = encoder.save_clip(self.root, "test", 25, "cpu", "auto",
                                           lambda: [bytes(512 * 512 * 3 * 5)], path)
            streams = json.loads(subprocess.check_output([
                "ffprobe", "-v", "error", "-show_streams", "-of", "json", str(self.root / out)
            ]))["streams"]
            self.assertEqual([s["codec_name"] for s in streams], ["h264", "aac"] if embed else ["h264"])
            if embed:
                self.assertEqual(streams[1]["channels"], 2)
                self.assertEqual(streams[1]["sample_rate"], "24000")
                self.assertAlmostEqual(float(streams[1]["duration"]), 0.2, delta=0.04)


class LivingCastTests(unittest.TestCase):
    def test_examples(self):
        spec = node.LivingCast.INPUT_TYPES()
        ui = json.loads((ROOT / "example_workflows/LivingCast-test.json").read_text())
        api = json.loads((ROOT / "examples/LivingCast-api.json").read_text())
        nodes = {n["id"]: n for n in ui["nodes"]}
        self.assertCountEqual([n["type"] for n in ui["nodes"]], ["LoadImage", "LoadAudio", "LivingCastFLOAT"])
        item = next(n for n in nodes.values() if n["type"] == "LivingCastFLOAT")
        prompt = api[str(item["id"])]
        self.assertEqual(item["type"], prompt["class_type"])
        self.assertEqual(pkg.NODE_CLASS_MAPPINGS[item["type"]], node.LivingCast)
        widgets = list(spec["required"]) + ["embed_audio", "keep_uploaded_audio"]
        self.assertEqual(set(prompt["inputs"]), set(widgets))
        for name, default in (("embed_audio", False), ("keep_uploaded_audio", True)):
            self.assertIs(spec["optional"][name][1]["default"], default)
            self.assertIs(prompt["inputs"][name], default)
        expected = dict(prompt["inputs"], portrait="", audio="")
        self.assertEqual(item["widgets_values"], [expected[k] for k in widgets])

        loaders = {"LoadImage": ("portrait_image", "portrait"), "LoadAudio": ("driving_audio", "audio")}
        self.assertEqual(len(ui["links"]), 2)
        for link, src, output, dst, slot, kind in ui["links"]:
            loader = nodes[src]
            socket, field = loaders.pop(loader["type"])
            self.assertEqual(dst, item["id"])
            self.assertEqual(item["inputs"][slot], {"name": socket, "type": kind, "link": link})
            self.assertEqual(kind, spec["optional"][socket][0])
            self.assertEqual(loader["outputs"][output]["type"], kind)
            self.assertIn(link, loader["outputs"][output]["links"])
            self.assertEqual(loader["widgets_values"][0], prompt["inputs"][field])
        self.assertFalse(loaders)

    def test_connected_portrait_pixels_and_cache(self):
        runtime = engine.Runtime()
        runtime.agent = Mock()
        runtime.agent.G.encode_image_into_latent.return_value = (None, None, [])
        image = torch.tensor([[[[0.0, 0.5, 1.0], [1.0, 0.0, 0.0]]]])
        rgb = node.portrait_pixels(image)
        self.assertEqual(rgb.tolist(), [[[0, 128, 255], [255, 0, 0]]])
        self.assertFalse(runtime.portrait(rgb, False, 2)[1])
        self.assertTrue(runtime.portrait(rgb.copy(), False, 2)[1])
        self.assertFalse(runtime.portrait(rgb.reshape(2, 1, 3), False, 2)[1])
        with self.assertRaisesRegex(ValueError, "one still"):
            node.portrait_pixels(image.repeat(2, 1, 1, 1))

    def test_connected_audio_downmix_and_resample(self):
        inference = importlib.import_module(ROOT.name + ".float_runtime.inference")
        processor = inference.Processor.__new__(inference.Processor)
        processor.opt = Mock(sampling_rate=16000)
        processor.audio_processor = inference.Wav2Vec2FeatureExtractor(sampling_rate=16000, do_normalize=False)
        stereo = torch.stack([torch.ones(2400), torch.zeros(2400)]).unsqueeze(0)
        mono = processor.default_aud_loader({"waveform": stereo, "sample_rate": 24000})
        self.assertEqual(mono.shape, (1600,))
        self.assertAlmostEqual(float(mono[800]), 0.5, places=4)
        with self.assertRaisesRegex(ValueError, "single audio"):
            processor.default_aud_loader({"waveform": stereo.repeat(2, 1, 1), "sample_rate": 24000})

    def test_motion_clock(self):
        for fps in (12, 15, 20, 25):
            for samples in (777, 5120, 16000, 32901, 154002):
                indices = engine.frame_indices(samples, 16000, fps, (samples + 639) // 640)
                self.assertTrue(0 <= len(indices) * 16000 - samples * fps < 16000)
                self.assertEqual(indices, sorted(set(indices)))
                for frame, index in enumerate(indices):
                    self.assertTrue(0 <= frame * 25 - index * fps < fps)

    def test_device_routing(self):
        with patch.object(encoder.sys, "platform", "darwin"):
            self.assertEqual(encoder.encoders("mps", "auto"), ("h264_videotoolbox", "libx264"))
            for device in ("cuda", "cpu"):
                self.assertEqual(encoder.encoders(device, "auto"), ("libx264",))
            self.assertEqual(encoder.encoders("mps", "libx264"), ("libx264",))
        with patch.object(encoder.sys, "platform", "win32"):
            self.assertEqual(encoder.encoders("cuda", "auto"), ("libx264",))

    def test_model_device_and_cache(self):
        runtime = engine.Runtime()
        with patch.object(engine, "_load_agent") as load:
            for name in ("cuda:1", "mps"):
                device = torch.device(name)
                self.assertFalse(runtime.load("models", device))
                load.assert_called_with(Path("models/float"), device)
                self.assertTrue(runtime.load("models", device))
            self.assertEqual(load.call_count, 2)

    def test_download_only_missing_and_reuse(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"HF_HUB_OFFLINE": "0"}):
            root = Path(tmp)
            files = {"float.pth": b"test", "speech/config.json": b"{}"}
            hashes = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
            (root / "float.pth").write_bytes(files["float.pth"])

            def download(**kwargs):
                self.assertEqual(kwargs["revision"], pkg.weights.REVISION)
                self.assertEqual(kwargs["allow_patterns"], ["speech/config.json"])
                folder = Path(kwargs["local_dir"]) / "speech"
                folder.mkdir()
                (folder / "config.json").write_bytes(b"{}")

            with patch.object(pkg.weights, "SHA256", hashes), patch(
                    "huggingface_hub.snapshot_download", side_effect=download) as fetch:
                pkg.weights.ensure_models(root)
                pkg.weights.ensure_models(root)
                fetch.assert_called_once()
                (root / "float.pth").write_bytes(b"broken")
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    pkg.weights.ensure_models(root)
                self.assertEqual((root / "float.pth").read_bytes(), b"broken")

    def test_offline_missing(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}):
            with self.assertRaisesRegex(FileNotFoundError, "offline"):
                pkg.weights.ensure_models(Path(tmp))

    def test_flow_grid_cache(self):
        decoder = importlib.import_module(ROOT.name + ".float_runtime.models.float.styledecoder")
        layer = decoder.ToFlow(4, 8)
        x = torch.randn(2, 4, 8, 8)
        style = torch.randn(2, 8)
        features = torch.randn(1, 4, 8, 8).expand_as(x)
        with torch.inference_mode(), patch.object(decoder, "make_flow_grid", wraps=decoder.make_flow_grid) as make:
            first = layer(x, style, features)
            second = layer(x, style, features.contiguous())
            make.assert_called_once()
            self.assertEqual(layer.base_grid.shape, (1, 8, 8, 2))
            self.assertNotIn("base_grid", layer.state_dict())
            for a, b in zip(first, second):
                torch.testing.assert_close(a, b)

    def test_retry_and_no_overwrite(self):
        def write(exe, temp, codec, fps, batches, audio_path):
            self.assertEqual(audio_path, Path("voice.wav"))
            temp.write_bytes(b"partial")
            if codec != "libx264":
                raise encoder.EncoderError("test hardware failure")
            temp.write_bytes(b"complete")

        with tempfile.TemporaryDirectory() as root, patch.object(encoder, "_stream", side_effect=write), \
                patch.object(encoder, "ffmpeg_path", return_value="ffmpeg"), \
                patch.object(encoder.sys, "platform", "darwin"):
            for i in (1, 2):
                with self.assertLogs("LivingCast", "WARNING"):
                    path, codec = encoder.save_clip(root, "test", 25, "mps", "auto", None, Path("voice.wav"))
                self.assertEqual(path.name, f"test_{i:05}.mp4")
                self.assertEqual(codec, "libx264")
                self.assertEqual((root / path).read_bytes(), b"complete")
            with patch.object(encoder, "_stream", side_effect=encoder.EncoderError("failed")):
                with self.assertRaises(encoder.EncoderError):
                    encoder.save_clip(root, "test", 25, "cuda", "auto", None)
            self.assertEqual(len(list((root / path).parent.iterdir())), 2)

    def test_reject_untrusted_paths(self):
        with tempfile.TemporaryDirectory() as root:
            valid = Path(root) / "input"
            valid.mkdir()
            (valid / "valid.wav").touch()
            (Path(root) / "outside.wav").touch()
            self.assertEqual(node.input_file(valid, "valid.wav", (".wav",)), valid.resolve() / "valid.wav")
            for path in ("../outside.wav", r"..\outside.wav", "/outside.wav", "C:/outside.wav", "valid.wav:ads"):
                with self.assertRaises(ValueError):
                    node.input_file(valid, path, (".wav",))
            with self.assertRaises(ValueError):
                encoder.save_clip(root, "../key", 25, "cpu", "auto", None)

    def test_batch_retry_and_interruption(self):
        motion = torch.arange(5).reshape(-1, 1)
        stats = {}

        def decode(dec, face, chunk):
            if len(chunk) > 2:
                raise RuntimeError("simulated memory limit")
            return chunk.flatten().tolist()

        with patch.object(engine, "_decode", side_effect=decode), self.assertLogs("LivingCast", "WARNING"):
            result = list(engine.decode_batches(None, None, motion, 4, Mock(), Mock(), stats))
            self.assertEqual(result, [[0, 1], [2, 3], [4]])
            self.assertEqual(stats["batch_size"], 2)
            with self.assertRaises(InterruptedError):
                list(engine.decode_batches(None, None, motion, 4, Mock(side_effect=InterruptedError), Mock(), {}))

    def test_face_cache_content_crop_and_limit(self):
        runtime = engine.Runtime()
        agent = runtime.agent = Mock(rank=torch.device("cpu"))
        agent.G.encode_image_into_latent.return_value = (None, None, [])
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "image.png"
            path.write_bytes(b"a")
            for crop, hit in ((False, False), (False, True), (True, False), (False, False)):
                self.assertEqual(runtime.portrait(path, crop, 1)[1], hit)
            path.write_bytes(b"b")
            self.assertFalse(runtime.portrait(path, False, 1)[1])
            self.assertFalse(runtime.portrait(path, False, 0)[1])
            self.assertFalse(runtime.faces)
