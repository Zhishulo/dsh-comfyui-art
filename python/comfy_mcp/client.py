"""Minimal async client for the ComfyUI HTTP API with typed error mapping."""

from __future__ import annotations

from typing import Any

import httpx

from .errors import ComfyMCPError, ComfyServerError, ComfyUnreachable, MissingModels
from .workflow import required_models

REQUEST_TIMEOUT_SECONDS = 30.0
CONNECT_TIMEOUT_SECONDS = 5.0


def _extract_error_message(payload: Any) -> str:
    if not isinstance(payload, dict):
        return ""
    error = payload.get("error")
    if isinstance(error, dict):
        message = error.get("message") or error.get("type") or ""
        if message:
            return str(message)
    elif isinstance(error, str) and error:
        return error
    node_errors = payload.get("node_errors")
    if isinstance(node_errors, dict) and node_errors:
        parts: list[str] = []
        for node_id, node_error in node_errors.items():
            if not isinstance(node_error, dict):
                continue
            for item in node_error.get("errors") or []:
                if isinstance(item, dict):
                    detail = item.get("details") or item.get("message") or ""
                    if detail:
                        parts.append(f"node {node_id}: {detail}")
        if parts:
            return "; ".join(parts[:6])
    return ""


def _collect_model_mismatches(payload: Any) -> list[str]:
    found: list[str] = []
    if not isinstance(payload, dict):
        return found
    node_errors = payload.get("node_errors")
    if not isinstance(node_errors, dict):
        return found
    for node_error in node_errors.values():
        if not isinstance(node_error, dict):
            continue
        for item in node_error.get("errors") or []:
            if not isinstance(item, dict):
                continue
            text = " ".join(str(part) for part in (item.get("message"), item.get("details")) if part)
            lowered = text.lower()
            if "not in list" in lowered or "value not in" in lowered:
                found.append(text.strip())
    return found


def _allowed_values(info: dict[str, Any], class_type: str, input_key: str) -> list[str] | None:
    """Return the enumerated filename list for a loader input, or None if unverifiable."""
    entry = info.get(class_type)
    if not isinstance(entry, dict):
        return None
    raw_inputs = entry.get("input")
    if not isinstance(raw_inputs, dict):
        return None
    for section in ("required", "optional"):
        section_value = raw_inputs.get(section)
        if not isinstance(section_value, dict):
            continue
        spec = section_value.get(input_key)
        if spec is None:
            continue
        if not isinstance(spec, (list, tuple)) or not spec:
            return None
        first = spec[0]
        if isinstance(first, (list, tuple)):
            return [str(item) for item in first]
        return None
    return None


async def check_models(
    client: "ComfyClient",
    workflow: dict[str, Any],
    *,
    strict: bool,
) -> dict[str, Any]:
    """Compare workflow model references with ComfyUI's /object_info inventory."""
    return await check_model_requirements(
        client, required_models(workflow), strict=strict
    )


async def check_model_requirements(
    client: "ComfyClient",
    requirements: list[dict[str, Any]],
    *,
    strict: bool,
) -> dict[str, Any]:
    """Compare an explicit model-reference list with the /object_info inventory."""
    if not requirements:
        return {
            "status": "skipped",
            "reason": "workflow declares no model/VAE/clip loader inputs",
            "checked": 0,
            "missing": [],
            "unverified": [],
        }
    try:
        info = await client.object_info()
    except ComfyMCPError as exc:
        return {
            "status": "unknown",
            "reason": f"/object_info unavailable: {exc.message}",
            "checked": len(requirements),
            "missing": [],
            "unverified": requirements,
        }

    missing: list[dict[str, Any]] = []
    unverified: list[dict[str, Any]] = []
    for requirement in requirements:
        allowed = _allowed_values(info, requirement["class_type"], requirement["input"])
        if allowed is None:
            unverified.append(requirement)
        elif requirement["file"] not in allowed:
            missing.append({**requirement, "reason": "not reported by /object_info"})

    if missing and strict:
        names = sorted({item["file"] for item in missing})
        raise MissingModels(
            "Workflow references model files this ComfyUI install does not report: "
            + ", ".join(names),
            details={"missing": missing, "unverified": unverified, "checked": requirements.__len__()},
        )

    status = "ok"
    if missing:
        status = "missing"
    elif unverified:
        status = "partial"
    return {
        "status": status,
        "checked": len(requirements),
        "missing": missing,
        "unverified": unverified,
    }


class ComfyClient:
    """Small wrapper around the ComfyUI REST endpoints used by the server."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 600.0,
        poll_interval: float = 2.0,
    ) -> None:
        self.base_url = str(base_url).rstrip("/")
        self.timeout_seconds = float(timeout_seconds)
        self.poll_interval = float(poll_interval)
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "ComfyClient":
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(REQUEST_TIMEOUT_SECONDS, connect=CONNECT_TIMEOUT_SECONDS),
            follow_redirects=True,
            trust_env=False,
        )
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise RuntimeError("ComfyClient must be used inside 'async with'")
        return self._client

    async def _send(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: Any = None,
        timeout: float | None = None,
    ) -> httpx.Response:
        try:
            return await self.client.request(
                method, path, params=params, json=json_body, timeout=timeout
            )
        except httpx.HTTPError as exc:
            raise ComfyUnreachable(
                f"Cannot reach ComfyUI at {self.base_url}{path} ({type(exc).__name__}: {exc}).",
                details={"url": self.base_url, "path": path},
            ) from exc

    @staticmethod
    def _decode_json(response: httpx.Response, what: str) -> Any:
        try:
            return response.json()
        except ValueError as exc:
            raise ComfyServerError(
                f"{what} returned non-JSON content (HTTP {response.status_code}).",
                details={"body": response.text[:500]},
            ) from exc

    def _raise_for_status(self, response: httpx.Response, what: str) -> None:
        if response.status_code < 400:
            return
        try:
            payload: Any = response.json()
        except ValueError:
            payload = {"body": response.text[:500]}
        raise ComfyServerError(
            f"{what} failed with HTTP {response.status_code}: "
            f"{_extract_error_message(payload) or 'no error message'}.",
            details={"status_code": response.status_code, "response": payload},
        )

    async def system_stats(self) -> dict[str, Any]:
        response = await self._send("GET", "/system_stats")
        self._raise_for_status(response, "GET /system_stats")
        payload = self._decode_json(response, "GET /system_stats")
        return payload if isinstance(payload, dict) else {}

    async def object_info(self) -> dict[str, Any]:
        response = await self._send(
            "GET", "/object_info", timeout=max(REQUEST_TIMEOUT_SECONDS, 60.0)
        )
        self._raise_for_status(response, "GET /object_info")
        payload = self._decode_json(response, "GET /object_info")
        return payload if isinstance(payload, dict) else {}

    async def queue_state(self) -> dict[str, int]:
        response = await self._send("GET", "/queue")
        self._raise_for_status(response, "GET /queue")
        payload = self._decode_json(response, "GET /queue")
        running = payload.get("queue_running") if isinstance(payload, dict) else None
        pending = payload.get("queue_pending") if isinstance(payload, dict) else None
        return {
            "running": len(running) if isinstance(running, list) else 0,
            "pending": len(pending) if isinstance(pending, list) else 0,
        }

    async def submit(self, workflow: dict[str, Any]) -> str:
        response = await self._send("POST", "/prompt", json_body={"prompt": workflow})
        if response.status_code >= 400:
            try:
                payload: Any = response.json()
            except ValueError:
                payload = {"body": response.text[:500]}
            mismatches = _collect_model_mismatches(payload)
            if mismatches:
                raise MissingModels(
                    "ComfyUI rejected the workflow because model files are missing or unknown: "
                    + "; ".join(mismatches[:5]),
                    details={
                        "node_errors": payload.get("node_errors")
                        if isinstance(payload, dict)
                        else None
                    },
                )
            raise ComfyServerError(
                f"ComfyUI rejected the workflow (HTTP {response.status_code}): "
                f"{_extract_error_message(payload) or 'no error message'}.",
                details={"status_code": response.status_code, "response": payload},
            )
        payload = self._decode_json(response, "POST /prompt")
        if not isinstance(payload, dict) or not payload.get("prompt_id"):
            raise ComfyServerError(
                "ComfyUI accepted /prompt but returned no prompt_id.",
                details={"response": payload},
            )
        return str(payload["prompt_id"])

    async def get_history(
        self, prompt_id: str, *, timeout: float | None = None
    ) -> dict[str, Any] | None:
        """Return the /history entry, or None while the prompt is still running."""
        try:
            response = await self.client.get(f"/history/{prompt_id}", timeout=timeout)
        except httpx.ConnectError as exc:
            raise ComfyUnreachable(
                f"Lost connection to ComfyUI at {self.base_url} while polling /history.",
                details={"url": self.base_url},
            ) from exc
        except httpx.HTTPError:
            return None
        if response.status_code >= 500:
            return None
        if response.status_code >= 400:
            self._raise_for_status(response, f"GET /history/{prompt_id}")
        payload = self._decode_json(response, "GET /history")
        return payload if isinstance(payload, dict) else None

    async def fetch_image(self, image: dict[str, Any]) -> bytes:
        params = {
            "filename": str(image.get("filename") or ""),
            "subfolder": str(image.get("subfolder") or ""),
            "type": str(image.get("type") or "output"),
        }
        response = await self._send("GET", "/view", params=params)
        if response.status_code >= 400:
            self._raise_for_status(response, "GET /view")
        return response.content
    async def upload_image(
        self,
        payload: bytes,
        filename: str,
        mime_type: str = "image/png",
    ) -> str:
        """Upload a reference image to ComfyUI's input folder.

        Returns the reference to put into a LoadImage node ('' or 'sub/name').
        """
        try:
            response = await self.client.post(
                "/upload/image",
                files={"image": (filename, payload, mime_type)},
                data={"overwrite": "true", "type": "input"},
                timeout=max(REQUEST_TIMEOUT_SECONDS, 120.0),
            )
        except httpx.HTTPError as exc:
            raise ComfyUnreachable(
                f"Cannot reach ComfyUI at {self.base_url}/upload/image "
                f"({type(exc).__name__}: {exc}).",
                details={"url": self.base_url, "path": "/upload/image"},
            ) from exc
        if response.status_code >= 400:
            self._raise_for_status(response, "POST /upload/image")
        try:
            body = response.json()
        except ValueError as exc:
            raise ComfyServerError(
                "POST /upload/image returned non-JSON content "
                f"(HTTP {response.status_code}).",
                details={"body": response.text[:500]},
            ) from exc
        name = str((body or {}).get("name") or "").strip() if isinstance(body, dict) else ""
        subfolder = str((body or {}).get("subfolder") or "").strip() if isinstance(body, dict) else ""
        if not name:
            raise ComfyServerError(
                "POST /upload/image did not report the stored filename.",
                details={"response": body},
            )
        return f"{subfolder}/{name}" if subfolder else name
