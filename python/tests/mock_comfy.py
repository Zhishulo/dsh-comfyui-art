"""Tiny stdlib mock of the ComfyUI HTTP API used by the test-suite and smoke tools.

Implements /system_stats, /object_info, /queue, /prompt, /history/{id}, /view and
/upload/image with a real (tiny, generated) PNG. No third-party web framework is required and
the mock never touches a GPU or the network outside 127.0.0.1.
"""

from __future__ import annotations

import json
import struct
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

PNG_SIGNATURE = bytes([137, 80, 78, 71, 13, 10, 26, 10])

MODEL_CLASS_INPUTS = {
    "UNETLoader": "unet_name",
    "CLIPLoader": "clip_name",
    "VAELoader": "vae_name",
    "LoraLoader": "lora_name",
    "CheckpointLoaderSimple": "ckpt_name",
}


def tiny_png(width: int = 2, height: int = 2) -> bytes:
    """Build a valid RGBA PNG in pure stdlib code."""

    def chunk(kind: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)

    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    row = bytes([0]) + bytes([30, 60, 90, 255]) * width
    pixels = row * height
    return (
        PNG_SIGNATURE
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(pixels))
        + chunk(b"IEND", b"")
    )


class MockComfy:
    """Configurable in-process stand-in for a ComfyUI server."""

    def __init__(
        self,
        workflow_path: str | Path | None = None,
        *,
        ready_after_polls: int = 1,
        never_ready: bool = False,
        hide_models: bool = False,
        output_node: str = "71",
        queue_running: int = 0,
        queue_pending: int = 0,
        comfyui_version: str = "0.3.40-mock",
        prompt_error_status: int = 0,
        prompt_error_body: dict[str, Any] | None = None,
    ) -> None:
        self.workflow_path = Path(workflow_path) if workflow_path else None
        self.ready_after_polls = max(0, int(ready_after_polls))
        self.never_ready = bool(never_ready)
        self.hide_models = bool(hide_models)
        self.output_node = str(output_node)
        self.queue_running = int(queue_running)
        self.queue_pending = int(queue_pending)
        self.comfyui_version = comfyui_version
        self.prompt_error_status = int(prompt_error_status)
        self.prompt_error_body = prompt_error_body or {}
        self.upload_status = 0
        self.requests: list[tuple[str, str]] = []
        self.submitted: list[dict[str, Any]] = []
        self.uploads: list[dict[str, Any]] = []
        self._polls: dict[str, int] = {}
        self._lock = threading.Lock()
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.url = ""
        self.port = 0

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> "MockComfy":
        mock = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
                return

            def do_GET(self) -> None:  # noqa: N802
                mock._handle_get(self, urlparse(self.path))

            def do_POST(self) -> None:  # noqa: N802
                mock._handle_post(self, urlparse(self.path))

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        self.port = int(self._httpd.server_address[1])
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="mock-comfy", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def __enter__(self) -> "MockComfy":
        return self.start()

    def __exit__(self, *exc_info: Any) -> None:
        self.stop()

    # -- HTTP plumbing -----------------------------------------------------
    @staticmethod
    def _json(handler: BaseHTTPRequestHandler, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        try:
            handler.send_response(status)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    @staticmethod
    def _bytes(
        handler: BaseHTTPRequestHandler,
        payload: bytes,
        content_type: str = "image/png",
        status: int = 200,
    ) -> None:
        try:
            handler.send_response(status)
            handler.send_header("Content-Type", content_type)
            handler.send_header("Content-Length", str(len(payload)))
            handler.end_headers()
            handler.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _handle_get(self, handler: BaseHTTPRequestHandler, parsed: Any) -> None:
        path = parsed.path
        self.requests.append(("GET", path))
        if path == "/system_stats":
            self._json(
                handler,
                {
                    "system": {
                        "comfyui_version": self.comfyui_version,
                        "python_version": "3.12.0",
                        "os": "mock",
                    },
                    "devices": [{"name": "mock-gpu", "type": "cuda", "vram_total": 0, "vram_free": 0}],
                },
            )
        elif path == "/object_info":
            self._json(handler, self._object_info())
        elif path == "/queue":
            running = [[index, f"run-{index}", {}, {}, []] for index in range(self.queue_running)]
            pending = [[index, f"pend-{index}", {}, {}, []] for index in range(self.queue_pending)]
            self._json(handler, {"queue_running": running, "queue_pending": pending})
        elif path.startswith("/history/"):
            prompt_id = path[len("/history/"):]
            self._json(handler, self._history(prompt_id))
        elif path == "/view":
            query = parse_qs(parsed.query)
            if not query.get("filename"):
                self._json(handler, {"error": "missing filename parameter"}, status=400)
                return
            self._bytes(handler, tiny_png())
        else:
            self._json(handler, {"error": "not found", "path": path}, status=404)

    def _handle_post(self, handler: BaseHTTPRequestHandler, parsed: Any) -> None:
        path = parsed.path
        self.requests.append(("POST", path))
        length = int(handler.headers.get("Content-Length") or 0)
        raw_body = handler.rfile.read(length) if length else b""
        if path == "/upload/image":
            self._handle_upload(handler, raw_body, str(handler.headers.get("Content-Type") or ""))
            return
        try:
            payload = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._json(handler, {"error": "invalid JSON body"}, status=400)
            return
        if path != "/prompt":
            self._json(handler, {"error": "not found", "path": path}, status=404)
            return
        if self.prompt_error_status:
            self._json(handler, self.prompt_error_body, status=self.prompt_error_status)
            return
        with self._lock:
            self.submitted.append({"prompt": (payload or {}).get("prompt") or {}, "raw": payload})
            prompt_id = f"mock-{len(self.submitted):04d}"
            number = len(self.submitted)
        self._json(handler, {"prompt_id": prompt_id, "number": number, "node_errors": {}})

    def _handle_upload(
        self, handler: BaseHTTPRequestHandler, raw_body: bytes, content_type: str
    ) -> None:
        if self.upload_status:
            self._json(handler, {"error": "upload rejected by mock"}, status=self.upload_status)
            return
        boundary = ""
        for token in content_type.split(";"):
            token = token.strip()
            if token.lower().startswith("boundary="):
                boundary = token.split("=", 1)[1].strip('"')
        if not boundary or not raw_body:
            self._json(handler, {"error": "missing multipart boundary"}, status=400)
            return
        separator = b"--" + boundary.encode("latin-1")
        filename = ""
        image_bytes = 0
        found = False
        for part in raw_body.split(separator):
            if b'name="image"' not in part:
                continue
            found = True
            headers, _, body = part.partition(b"\r\n\r\n")
            text = headers.decode("latin-1", "replace")
            marker = 'filename="'
            if marker in text:
                filename = text.split(marker, 1)[1].split('"', 1)[0]
            image_bytes = len(body.rstrip(b"\r\n"))
            break
        if not found:
            self._json(handler, {"error": "no 'image' field in upload"}, status=400)
            return
        stored = filename or "upload.png"
        with self._lock:
            self.uploads.append({"filename": stored, "bytes": image_bytes})
        self._json(handler, {"name": stored, "subfolder": "", "type": "input"})

    # -- ComfyUI state -----------------------------------------------------
    def _history(self, prompt_id: str) -> dict[str, Any]:
        with self._lock:
            self._polls[prompt_id] = self._polls.get(prompt_id, 0) + 1
            polls = self._polls[prompt_id]
            known = {f"mock-{index:04d}" for index in range(1, len(self.submitted) + 1)}
        if prompt_id not in known or self.never_ready:
            return {}
        if polls < self.ready_after_polls:
            return {}
        return {
            prompt_id: {
                "prompt_id": prompt_id,
                "outputs": {
                    self.output_node: {
                        "images": [
                            {"filename": f"{prompt_id}.png", "subfolder": "mock", "type": "output"}
                        ]
                    }
                },
                "status": {"status_str": "success", "completed": True, "messages": []},
            }
        }

    def _required_models(self) -> list[dict[str, str]]:
        if self.workflow_path is None or not self.workflow_path.is_file():
            return []
        try:
            workflow = json.loads(self.workflow_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        requirements: list[dict[str, str]] = []
        for node in workflow.values():
            if not isinstance(node, dict):
                continue
            class_type = str(node.get("class_type") or "")
            input_key = MODEL_CLASS_INPUTS.get(class_type)
            if input_key is None:
                continue
            value = (node.get("inputs") or {}).get(input_key)
            if isinstance(value, str):
                requirements.append({"class_type": class_type, "file": value})
        return requirements

    def _object_info(self) -> dict[str, Any]:
        requirements = self._required_models()
        payload: dict[str, Any] = {}
        for class_type, input_key in MODEL_CLASS_INPUTS.items():
            values = [item["file"] for item in requirements if item["class_type"] == class_type]
            if self.hide_models:
                values = ["__mock_placeholder_not_installed__.safetensors"]
            payload[class_type] = {
                "input": {
                    "required": {
                        input_key: [values, {"tooltip": "mock inventory"}],
                        "strength_model": ["FLOAT", {"default": 1.0}],
                    }
                },
                "output": [],
                "name": class_type,
            }
        payload["UNETLoader"]["input"]["required"]["weight_dtype"] = [["default", "fp8_e4m3fn"], {}]
        payload["CLIPLoader"]["input"]["required"]["type"] = [["krea2", "stable_diffusion"], {}]
        payload["LoraLoader"]["input"]["required"]["strength_clip"] = ["FLOAT", {"default": 1.0}]
        return payload