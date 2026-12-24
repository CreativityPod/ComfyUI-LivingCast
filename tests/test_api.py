"""Exercise multipart submissions and worker handoff without weights or a listening socket."""
import importlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch
import wave

from aiohttp import StreamReader, web
from aiohttp.test_utils import make_mocked_request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
pkg = importlib.import_module(ROOT.name)
api = importlib.import_module(ROOT.name + ".api")


def wav_bytes():
    stream = io.BytesIO()
    with wave.open(stream, "wb") as f:
        f.setparams((2, 2, 24000, 0, "NONE", ""))
        f.writeframes(bytes(2400 * 4))
    return stream.getvalue()


def form(**overrides):
    fields = {"portrait": "amy.png", "audio": wav_bytes(), **overrides}
    body = bytearray()
    for name, value in fields.items():
        header = f'--boundary\r\nContent-Disposition: form-data; name="{name}"'
        if name == "audio":
            header += '; filename="../../outside.wav"'
        body.extend((header + "\r\n\r\n").encode())
        body.extend(value if isinstance(value, bytes) else value.encode())
        body.extend(b"\r\n")
    body.extend(b"--boundary--\r\n")
    payload = StreamReader(Mock(_reading_paused=False), 65536)
    payload.feed_data(bytes(body))
    payload.feed_eof()
    return make_mocked_request("POST", "/api/livingcast/render", payload=payload,
                               headers={"Content-Type": "multipart/form-data; boundary=boundary"})


class ApiTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        (self.root / "amy.png").touch()
        self.context = SimpleNamespace(prompt_id="")
        self.validate = AsyncMock(return_value=(True, None, ["1"], {}))
        modules = {
            "folder_paths": SimpleNamespace(get_input_directory=lambda: self.root,
                                            get_output_directory=lambda: self.root),
            "execution": SimpleNamespace(validate_prompt=self.validate),
            "comfy_execution.utils": SimpleNamespace(get_executing_context=lambda: self.context),
            "comfy_execution": SimpleNamespace(progress=SimpleNamespace(progress_registries={})),
        }
        p = patch.dict(sys.modules, modules)
        p.start()
        self.addCleanup(p.stop)
        self.queue = Mock()
        self.queue.get_current_queue_volatile.return_value = ([], [])
        self.queue.get_history.return_value = {}
        self.server = SimpleNamespace(app=web.Application(), routes=web.RouteTableDef(),
                                      prompt_queue=self.queue, number=8)
        self.api = api.register_routes(self.server)
        self.addCleanup(self.api.collect)

    async def submit(self, **fields):
        response = await self.api.render(form(**fields))
        self.assertEqual(response.status, 202, response.text)
        self.job_id = json.loads(response.text)["job_id"]
        item = self.queue.put.call_args.args[0]
        self.context.prompt_id = item[1]
        self.assertNotEqual(item[1], self.job_id)
        self.assertEqual(item[4], ["1"])
        self.assertEqual(item[2]["1"]["class_type"], "LivingCastApi")
        self.validate.assert_awaited_with(item[1], item[2], None)
        return item

    async def job(self, method="GET", suffix="", prefix="/api"):
        request = make_mocked_request(method, prefix + "/livingcast/jobs/" + self.job_id + suffix,
                                      match_info={"job_id": self.job_id})
        return await self.api.job(request)

    async def test_saved_portraits_read_only_and_newest_first(self):
        self.assertIn(("GET", "/livingcast/portraits"), [(r.method, r.path) for r in self.server.routes])
        folder = self.root / "LivingCast" / "portraits"
        response = await self.api.portraits(None)
        self.assertEqual(json.loads(response.text), {"portraits": []})
        self.assertFalse(folder.exists())
        folder.mkdir(parents=True)
        names = ["a" * 64 + ".png", "b" * 64 + " (1).jpg", "c" * 64 + ".webp", "d" * 64 + ".jpeg"]
        for n, name in enumerate(names, 1):
            path = folder / name
            path.touch()
            os.utime(path, (n, n))
        (folder / "other.png").touch()
        (folder / ("e" * 64 + ".txt")).touch()
        nested = folder / ("f" * 64 + ".png")
        nested.mkdir()
        (nested / ("0" * 64 + ".png")).touch()
        response = await self.api.portraits(None)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        self.assertEqual(json.loads(response.text), {"portraits": names[::-1]})
        self.queue.put.assert_not_called()

    async def test_saved_portraits_skip_symlinks(self):
        folder = self.root / "LivingCast" / "portraits"
        folder.mkdir(parents=True)
        name = "a" * 64 + ".png"
        try:
            (folder / name).symlink_to(self.root / "amy.png")
        except OSError:
            self.skipTest("Symlinks unavailable")
        self.assertEqual(api.saved_portraits(self.root), [])
        other = folder.rename(self.root / "other")
        (other / ("b" * 64 + ".png")).touch()
        folder.symlink_to(other, target_is_directory=True)
        self.assertEqual(api.saved_portraits(self.root), [])

    async def test_toggles_and_original_wav(self):
        cls = pkg.NODE_CLASS_MAPPINGS["LivingCastApi"]
        clip_keys = set()
        self.assertEqual(set(cls.INPUT_TYPES()["required"]), {"embed_audio", "keep_uploaded_audio"})
        for keep in (False, True):
            for embed in (False, True):
                item = await self.submit(keep_uploaded_audio=str(keep), embed_audio=str(embed),
                                         fps="20", emotion="happy")
                options = item[2]["1"]["inputs"]
                self.assertEqual(options, {"embed_audio": embed, "keep_uploaded_audio": keep})
                with patch.object(cls, "_render", return_value={"ui": {"livingcast": [{}]}}) as render:
                    result = cls().render(**options)
                    with self.assertRaisesRegex(ValueError, "No pending WAV"):
                        cls().render(**options)
                args = render.call_args.kwargs
                self.assertRegex(args["clip_key"], r"^livingcast_[0-9a-f]{32}$")
                self.assertNotIn(args["clip_key"], clip_keys)
                clip_keys.add(args["clip_key"])
                self.assertIs(args["embed_audio"], embed)
                self.assertEqual((args["image"], args["fps"], args["emotion"]), (self.root / "amy.png", 20, "happy"))
                path = result["ui"]["livingcast"][0]["audio_path"]
                if keep:
                    self.assertEqual(Path(path).parent.as_posix(), "LivingCast/audio")
                    self.assertEqual(args["speech_source"], self.root / path)
                    self.assertEqual((self.root / path).read_bytes(), wav_bytes())
                else:
                    self.assertIsNone(path)
                    self.assertEqual(args["speech_source"]["waveform"].shape, (1, 2, 2400))
                    self.assertEqual(args["speech_source"]["sample_rate"], 24000)
                    self.assertFalse((self.root / "LivingCast").exists())
        self.assertEqual(len(list(self.root.rglob("*.wav"))), 2)

    async def test_default_graph_and_retention_on_failure(self):
        item = await self.submit()
        self.assertEqual(item[2], {"1": {"class_type": "LivingCastApi",
                                         "inputs": {"embed_audio": False, "keep_uploaded_audio": False}}})
        saved = await self.submit(keep_uploaded_audio="true")
        with patch.object(pkg.LivingCastApi, "_render", side_effect=RuntimeError("failed")):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                pkg.LivingCastApi().render(**saved[2]["1"]["inputs"])
        self.assertEqual([p.read_bytes() for p in self.root.rglob("*.wav")], [wav_bytes()])

    async def test_invalid_input_and_limits(self):
        for fields in ({"portrait": "../amy.png"}, {"portrait": "/bad.png"}, {"audio": b"bad"},
                       {"embed_audio": "1"}, {"keep_uploaded_audio": "maybe"}, {"emotion": "bad"},
                       {"fps": "0"}, {"fps": "26"}, {"fps": "1.5"}, {"prompt": "{}"}):
            self.assertEqual((await self.api.render(form(**fields))).status, 400, fields)
        with patch.object(api, "MAX_WAV_BYTES", 1024):
            self.assertEqual((await self.api.render(form())).status, 413)
        with patch.object(pkg.api_node, "MAX_PENDING_BYTES", 1):
            self.assertEqual((await self.api.render(form())).status, 429)
        self.queue.put.assert_not_called()

    async def test_validation_and_queue_failure(self):
        self.validate.return_value = (False, {"message": "bad graph"}, [], {})
        self.assertEqual((await self.api.render(form())).status, 400)
        self.queue.put.assert_not_called()
        self.validate.return_value = (True, None, ["1"], {})
        self.queue.put.side_effect = RuntimeError("queue unavailable")
        with self.assertRaisesRegex(RuntimeError, "queue unavailable"):
            await self.api.render(form())
        self.assertIsNone(api.uploads.pop(self.queue.put.call_args.args[0][1]))

    async def test_cancel_only_matching_job_and_external_queue_clear(self):
        first = await self.submit()
        second = await self.submit()
        self.assertEqual(second[2]["1"]["inputs"], {"keep_uploaded_audio": False, "embed_audio": False})
        self.queue.get_current_queue_volatile.return_value = ([], [first, second])
        self.assertEqual(json.loads((await self.job()).text)["status"], "queued")
        self.queue.delete_queue_item.side_effect = lambda predicate: predicate(second) and not predicate(first)
        self.assertEqual(json.loads((await self.job("DELETE")).text)["status"], "cancelled")
        self.queue.interrupt_if_running.assert_not_called()
        self.assertIsNone(api.uploads.pop(second[1]))
        self.queue.get_current_queue_volatile.return_value = ([], [])
        self.api.collect()
        self.assertIsNone(api.uploads.pop(first[1]))
        with patch.object(api.time, "monotonic", return_value=float("inf")):
            self.api.collect()
        self.assertEqual((await self.job()).status, 404)

    async def test_running_interrupt_and_failure(self):
        item = await self.submit()
        self.queue.get_current_queue_volatile.return_value = ([item], [])
        self.assertEqual(json.loads((await self.job()).text)["status"], "running")
        self.assertEqual((await self.job(suffix="/video")).status, 409)
        self.queue.delete_queue_item.return_value = False
        self.assertEqual((await self.job("DELETE")).status, 202)
        self.queue.interrupt_if_running.assert_called_once_with(item[1])
        self.queue.get_current_queue_volatile.return_value = ([], [])
        for event, state in (("execution_interrupted", "cancelled"), ("execution_error", "failed")):
            self.queue.get_history.return_value = {item[1]: {"status": {"messages": [(event, {})]}}}
            self.assertEqual(json.loads((await self.job()).text)["status"], state)

    async def test_completed_video_and_output_boundary(self):
        self.assertTrue(json.loads((await self.api.info(None)).text)["video_path"])
        item = await self.submit()
        target = self.root / "LivingCast/dialogue/clip.mp4"
        target.parent.mkdir(parents=True)
        target.touch()
        image = {"subfolder": "LivingCast/dialogue", "filename": target.name}
        stats = {"frames": 100, "fps": 25, "seconds": 1.5, "embed_audio": False, "audio_path": None}
        output = {"livingcast": [stats], "images": [image]}
        self.queue.get_history.return_value = {
            item[1]: {"status": {"completed": True}, "outputs": {"1": output}}}
        result = json.loads((await self.job()).text)
        self.assertEqual(result["duration"], 4)
        self.assertEqual(result["video_url"], f"/api/livingcast/jobs/{self.job_id}/video")
        legacy = json.loads((await self.job(prefix="")).text)
        self.assertEqual(legacy["video_url"], f"/livingcast/jobs/{self.job_id}/video")
        self.assertEqual(result["video_path"], "LivingCast/dialogue/clip.mp4")
        self.assertIsInstance(await self.job(suffix="/video"), web.FileResponse)
        image["filename"] = "../../outside.mp4"
        (self.root / "outside.mp4").touch()
        self.assertEqual((await self.job()).status, 404)
        self.assertEqual((await self.job(suffix="/video")).status, 404)
        image["filename"] = target.name
        self.api.collect()
        with patch.object(api.time, "monotonic", return_value=float("inf")):
            self.api.collect()
        self.assertEqual((await self.job(suffix="/video")).status, 404)
        self.assertTrue((self.root / result["video_path"]).is_file())
