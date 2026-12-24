"""LivingCast HTTP adapter for ComfyUI's validated prompt queue."""
import asyncio
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
import re
import stat
import time
from uuid import uuid4

from aiohttp import web

from .api_node import MAX_SECONDS, MAX_WAV_BYTES, Upload, uploads, validate_wav
from .node import EMOTIONS, input_file

# ComfyUI adds /api when it mounts the custom-node route table.
ROUTE_BASE = "/livingcast"
API_BASE = "/api" + ROUTE_BASE
NODE_ID = "1"
FIELDS = {"portrait", "audio", "fps", "emotion", "embed_audio", "keep_uploaded_audio"}
MAX_READERS = 4
JOB_TTL = 3600
PORTRAIT_NAME = re.compile(r"[a-f0-9]{64}(?: \([0-9]+\))?\.(?:png|jpe?g|webp)")


def saved_portraits(input_directory):
    """List only SCE-managed files, newest first, without following symlinks."""
    directory = Path(input_directory).resolve() / "LivingCast" / "portraits"
    if directory.resolve() != directory or not directory.is_dir():
        return []
    entries = []
    for path in directory.iterdir():
        if not PORTRAIT_NAME.fullmatch(path.name):
            continue
        try:
            metadata = path.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISREG(metadata.st_mode):
            entries.append((-metadata.st_mtime_ns, path.name))
    return [name for _, name in sorted(entries)]


@dataclass
class Job:
    prompt_id: str
    expires: float | None = None
    cancelled: bool = False


def error(message, status=400):
    return web.json_response({"error": str(message)}, status=status)


async def read_form(request):
    import folder_paths

    if request.content_type != "multipart/form-data":
        raise ValueError("Expected multipart/form-data.")
    reader = await request.multipart()
    fields = {}
    async for part in reader:
        name = getattr(part, "name", None)
        if name not in FIELDS or name in fields:
            raise ValueError("Unknown or duplicate form field.")
        limit = MAX_WAV_BYTES if name == "audio" else 1024
        data = bytearray()
        while chunk := await part.read_chunk(65536):
            if len(data) + len(chunk) > limit:
                raise web.HTTPRequestEntityTooLarge(max_size=limit, actual_size=len(data) + len(chunk))
            data.extend(chunk)
        fields[name] = bytes(data) if name == "audio" else data.decode("utf-8")

    if not fields.get("portrait") or not fields.get("audio"):
        raise ValueError("Provide portrait and audio.")
    try:
        input_file(folder_paths.get_input_directory(), fields["portrait"], (".png", ".jpg", ".jpeg", ".webp"))
    except (ValueError, OSError, RuntimeError) as exc:
        raise ValueError("Expected a portrait under ComfyUI/input.") from exc
    try:
        fps = int(fields.get("fps", "25"))
    except ValueError as exc:
        raise ValueError("fps must be an integer from 1 to 25.") from exc
    emotion = fields.get("emotion", "none")
    if not 1 <= fps <= 25 or emotion not in EMOTIONS:
        raise ValueError(f"Invalid fps or emotion. See {API_BASE}/info.")
    options = {}
    for name in ("embed_audio", "keep_uploaded_audio"):
        value = fields.get(name, "false").lower()
        if value not in ("true", "false"):
            raise ValueError(f"{name} must be true or false.")
        options[name] = value == "true"
    await asyncio.to_thread(validate_wav, fields["audio"])
    return Upload(fields["portrait"], fields["audio"], emotion, fps), options


class RenderAPI:
    def __init__(self, server):
        self.server = server
        self.queue = server.prompt_queue
        # Client job IDs are private bearer capabilities, never part of the queued prompt.
        self.jobs = {}
        self.readers = 0

    async def info(self, request):
        return web.json_response({
            "version": 1, "render": True, "node": "LivingCastApi", "video_path": True,
            "defaults": {"embed_audio": False, "keep_uploaded_audio": False, "fps": 25, "emotion": "none"},
            "emotions": EMOTIONS, "fps": [1, 25], "max_wav_bytes": MAX_WAV_BYTES,
            "max_seconds": MAX_SECONDS, "job_ttl_seconds": JOB_TTL,
            "cancel_running": hasattr(self.queue, "interrupt_if_running"),
        })

    async def portraits(self, request):
        import folder_paths

        try:
            names = await asyncio.to_thread(saved_portraits, folder_paths.get_input_directory())
        except (OSError, RuntimeError):
            return error("Cannot read saved portraits.", 500)
        return web.json_response({"portraits": names}, headers={"Cache-Control": "no-store"})

    async def render(self, request):
        import execution

        if self.readers >= MAX_READERS:
            return error("Too many simultaneous uploads. Retry later.", 429)
        self.readers += 1
        try:
            upload, options = await asyncio.wait_for(read_form(request), timeout=60)
        except asyncio.TimeoutError:
            return error("Upload timed out.", 408)
        except web.HTTPRequestEntityTooLarge as exc:
            return error(exc.text, 413)
        except (ValueError, OSError, AssertionError) as exc:
            return error(str(exc) if isinstance(exc, ValueError) else "Invalid multipart upload.")
        finally:
            self.readers -= 1

        # Match ComfyUI 0.49's /prompt validation and queue tuple. No client graph is accepted.
        prompt_id, job_id = str(uuid4()), str(uuid4())
        graph = {NODE_ID: {"class_type": "LivingCastApi", "inputs": options}}
        valid, reason, outputs, _ = await execution.validate_prompt(prompt_id, graph, None)
        if not valid:
            return error(reason["message"])
        try:
            uploads.reserve(prompt_id, upload)
        except BufferError as exc:
            return error(exc, 429)
        number = self.server.number
        self.server.number += 1
        try:
            extra = {"create_time": int(time.time() * 1000)}
            self.queue.put((number, prompt_id, graph, extra, outputs, {}))
        except Exception:
            uploads.pop(prompt_id)
            raise
        self.jobs[job_id] = Job(prompt_id)
        return web.json_response({"job_id": job_id, "status": "queued"}, status=202)

    def snapshot(self):
        snapshot = getattr(self.queue, "get_current_queue_volatile", None) or self.queue.get_current_queue
        running, pending = snapshot()
        return {item[1] for item in running}, {item[1] for item in pending}

    def collect(self):
        # Also handles queue wipes and failures before node execution, even without polling.
        running, pending = self.snapshot()
        active = running | pending
        now = time.monotonic()
        for job_id, job in list(self.jobs.items()):
            if job.prompt_id in active:
                continue
            if job.expires is None:
                job.expires = now + JOB_TTL
                if uploads.pop(job.prompt_id) is not None:
                    job.cancelled = not self.queue.get_history(prompt_id=job.prompt_id)
            elif job.expires <= now:
                del self.jobs[job_id]

    async def lifecycle(self, app):
        async def cleanup():
            while True:
                await asyncio.sleep(15)
                if self.jobs:
                    self.collect()

        task = asyncio.create_task(cleanup())
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            for job in self.jobs.values():
                uploads.pop(job.prompt_id)
            self.jobs.clear()

    async def job(self, request):
        import folder_paths

        job_id = request.match_info["job_id"]
        if job_id not in self.jobs:
            return error("Job not found or expired.", 404)
        job = self.jobs[job_id]
        prompt_id = job.prompt_id
        if request.method == "DELETE":
            if self.queue.delete_queue_item(lambda item: item[1] == prompt_id):
                uploads.pop(prompt_id)
                job.cancelled = True
                return web.json_response({"status": "cancelled"})
            interrupt = getattr(self.queue, "interrupt_if_running", None)
            if interrupt and interrupt(prompt_id):
                return web.json_response({"status": "cancelling"}, status=202)
            return error("Job is no longer queued or cannot be interrupted individually.", 409)

        video = request.path.endswith("/video")
        running, pending = self.snapshot()
        if prompt_id in running or prompt_id in pending:
            if video:
                return error("Video is not ready.", 409)
            if prompt_id in pending:
                return web.json_response({"status": "queued"})
            from comfy_execution import progress
            registry = getattr(progress, "progress_registries", {}).get(prompt_id)
            state = registry.nodes.get(NODE_ID) if registry else None
            return web.json_response({"status": "running",
                                      "progress": state["value"] / state["max"] if state and state["max"] else 0})

        history = self.queue.get_history(prompt_id=prompt_id).get(prompt_id)
        if uploads.pop(prompt_id) is not None and history is None:
            job.cancelled = True
        if history is None:
            if job.cancelled and not video:
                return web.json_response({"status": "cancelled"})
            return error("Job history unavailable.", 404)
        status = history.get("status") or {}
        output = history.get("outputs", {}).get(NODE_ID, {})
        if not status.get("completed") or not output.get("livingcast"):
            if video:
                return error("Video unavailable.", 404)
            messages = dict(status.get("messages", []))
            if "execution_interrupted" in messages:
                return web.json_response({"status": "cancelled"})
            detail = messages.get("execution_error", {}).get("exception_message", "Render failed.")
            return web.json_response({"status": "failed", "error": detail})

        stats = output["livingcast"][0]
        item = output["images"][0]
        if item["subfolder"] != "LivingCast/dialogue" or not re.fullmatch(r"[A-Za-z0-9_-]+\.mp4", item["filename"]):
            return error("Video unavailable.", 404)
        root = Path(folder_paths.get_output_directory()).resolve()
        relative = Path(item["subfolder"]) / item["filename"]
        path = root / relative
        if path.resolve() != path or not path.is_file():
            return error("Video unavailable.", 404)
        if video:
            return web.FileResponse(path, headers={"Content-Type": "video/mp4"})
        # Older clients expect video links to use the same route prefix as job status.
        base = API_BASE if request.path.startswith(API_BASE + "/") else ROUTE_BASE
        return web.json_response({
            "status": "completed", "video_url": f"{base}/jobs/{job_id}/video",
            "video_path": relative.as_posix(),
            "duration": stats["frames"] / stats["fps"], "frames": stats["frames"],
            "render_seconds": stats["seconds"], "embed_audio": stats["embed_audio"],
            "audio_path": stats["audio_path"],
        })


def register_routes(server):
    api = RenderAPI(server)
    server.app.cleanup_ctx.append(api.lifecycle)
    server.routes.get(ROUTE_BASE + "/info")(api.info)
    server.routes.get(ROUTE_BASE + "/portraits")(api.portraits)
    server.routes.post(ROUTE_BASE + "/render")(api.render)
    jobs = ROUTE_BASE + "/jobs/{job_id}"
    server.routes.get(jobs)(api.job)
    server.routes.delete(jobs)(api.job)
    server.routes.get(jobs + "/video")(api.job)
    return api
