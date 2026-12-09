"""Typed error taxonomy for the ComfyUI Krea MCP server.

Every error raised by the package is a :class:`ComfyMCPError` subclass carrying a
stable machine-readable `kind`, a human message, an actionable `hint` and optional
structured `details`. The MCP tools serialise these to JSON so clients never see a
raw traceback.
"""

from __future__ import annotations

from typing import Any


class ComfyMCPError(Exception):
    """Base class for every error surfaced to MCP clients."""

    kind = "ComfyMCPError"
    default_hint = ""

    def __init__(
        self,
        message: str,
        *,
        hint: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint if hint is not None else self.default_hint
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        error: dict[str, Any] = {"type": self.kind, "message": self.message}
        if self.hint:
            error["hint"] = self.hint
        if self.details:
            error["details"] = self.details
        return {"status": "error", "error": error}

    def __str__(self) -> str:
        return self.message


class ConfigError(ComfyMCPError):
    """The configuration (env vars / COMFY_CONFIG file) cannot be resolved."""

    kind = "ConfigError"
    default_hint = "Check the COMFY_* environment variables or the COMFY_CONFIG JSON file."


class InvalidArgument(ComfyMCPError):
    """A tool argument is out of range or inconsistent."""

    kind = "InvalidArgument"
    default_hint = "Fix the tool arguments and retry."


class InvalidSavePath(ComfyMCPError):
    """save_path would escape ASSET_ROOT or is not a .png path."""

    kind = "InvalidSavePath"
    default_hint = (
        "save_path must be a relative .png path inside ASSET_ROOT "
        "(for example 'icons/cube.png'); '..' escapes are rejected."
    )


class WorkflowInvalid(ComfyMCPError):
    """The workflow file is missing, unparsable or lacks required nodes."""

    kind = "WorkflowInvalid"
    default_hint = "Point WORKFLOW_PATH at a valid ComfyUI API-format workflow JSON."


class MissingModels(ComfyMCPError):
    """The workflow references model / LoRA / VAE / clip files ComfyUI does not report."""

    kind = "MissingModels"
    default_hint = (
        "Install the missing files under the ComfyUI models folders, "
        "or edit the workflow to reference installed files."
    )


class InvalidImage(ComfyMCPError):
    """init_image could not be read, decoded or was not a supported image."""

    kind = "InvalidImage"
    default_hint = (
        "Pass a PNG/JPEG/WEBP file path, a path relative to ASSET_ROOT, "
        "an http(s) URL or a data:image/...;base64,... string."
    )


class ComfyUnreachable(ComfyMCPError):
    """ComfyUI is not answering on COMFY_URL."""

    kind = "ComfyUnreachable"
    default_hint = "Start ComfyUI and confirm COMFY_URL points at it (default http://127.0.0.1:8188)."


class QueueTimeout(ComfyMCPError):
    """ComfyUI accepted the prompt but did not produce an image before the deadline."""

    kind = "QueueTimeout"
    default_hint = "Raise COMFY_TIMEOUT_SECONDS, lower resolution/steps, or check the ComfyUI queue."


class ComfyServerError(ComfyMCPError):
    """ComfyUI answered but rejected the workflow or returned an invalid response."""

    kind = "ComfyServerError"
    default_hint = "Inspect the ComfyUI console log for the failing node."