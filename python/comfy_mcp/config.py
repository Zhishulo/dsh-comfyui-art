"""Configuration resolution for the ComfyUI Krea MCP server.

Resolution order (later wins):

1. built-in defaults,
2. an optional JSON file referenced by `COMFY_CONFIG`,
3. environment variables.

Two generation modes are configured independently:

* `txt2img` - text to image, workflow from `WORKFLOW_TXT2IMG` (legacy alias:
  `WORKFLOW_PATH` / `COMFY_WORKFLOW`), default bundled `krea2_turbo.json`;
* `img2img` - image to image, workflow from `WORKFLOW_IMG2IMG`, default bundled
  `krea2_turbo_img2img.json`.

The configuration is resolved lazily on every tool call, so changing the
environment (or editing the config file) never requires restarting a server that
was imported in-process.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .errors import ConfigError

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_DIR = PACKAGE_DIR.parent
BUNDLED_WORKFLOW_DIR = REPO_DIR / "workflows"

MODES = ("txt2img", "img2img")
DEFAULT_WORKFLOW_FILES = {
    "txt2img": "krea2_turbo.json",
    "img2img": "krea2_turbo_img2img.json",
}

DEFAULT_COMFY_URL = "http://127.0.0.1:8188"
DEFAULT_TIMEOUT_SECONDS = 600.0
DEFAULT_POLL_INTERVAL = 2.0
DEFAULT_OUTPUT_PREFIX = "comfy-mcp"
DEFAULT_ASSET_ROOT = str(Path.home() / ".dsh" / "comfyui-art" / "generated")

PATH_FIELDS = (
    "workflow_path",
    "workflow_txt2img",
    "workflow_img2img",
    "workflow_dir",
    "asset_root",
)

FILE_KEY_ALIASES = {
    "comfy_url": "comfy_url",
    "url": "comfy_url",
    "base_url": "comfy_url",
    "workflow_path": "workflow_path",
    "workflow": "workflow_path",
    "workflow_txt2img": "workflow_txt2img",
    "txt2img_workflow": "workflow_txt2img",
    "workflow_img2img": "workflow_img2img",
    "img2img_workflow": "workflow_img2img",
    "workflow_inpaint": "workflow_img2img",
    "workflow_dir": "workflow_dir",
    "workflows_dir": "workflow_dir",
    "asset_root": "asset_root",
    "assets": "asset_root",
    "output_root": "asset_root",
    "timeout_seconds": "timeout_seconds",
    "timeout": "timeout_seconds",
    "poll_interval": "poll_interval",
    "poll": "poll_interval",
    "output_prefix": "output_prefix",
    "filename_prefix": "output_prefix",
}

ENV_VARS = {
    "comfy_url": "COMFY_URL",
    "workflow_path": "WORKFLOW_PATH",
    "workflow_txt2img": "WORKFLOW_TXT2IMG",
    "workflow_img2img": "WORKFLOW_IMG2IMG",
    "workflow_dir": "WORKFLOW_DIR",
    "asset_root": "ASSET_ROOT",
    "timeout_seconds": "COMFY_TIMEOUT_SECONDS",
    "poll_interval": "COMFY_POLL_INTERVAL",
    "output_prefix": "COMFY_OUTPUT_PREFIX",
}


@dataclass(frozen=True)
class Config:
    """Fully resolved server configuration."""

    comfy_url: str
    workflow_path: Path
    workflow_dir: Path
    asset_root: Path
    timeout_seconds: float
    poll_interval: float
    output_prefix: str
    config_file: Path | None = None
    workflows: dict[str, Path] = field(default_factory=dict)

    def workflow_for(self, mode: str) -> Path:
        """Return the workflow path configured for a generation mode."""
        key = str(mode or "").strip().lower()
        if key not in MODES:
            raise ConfigError(f"Unknown generation mode '{mode}'. Supported modes: {', '.join(MODES)}.")
        return self.workflows.get(key) or self.workflow_path

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "comfy_url": self.comfy_url,
            "workflow_path": str(self.workflow_path),
            "workflow_exists": self.workflow_path.is_file(),
            "workflow_dir": str(self.workflow_dir),
            "workflow_dir_exists": self.workflow_dir.is_dir(),
            "modes": {
                mode: {
                    "workflow_path": str(path),
                    "exists": path.is_file(),
                }
                for mode, path in self.workflows.items()
            },
            "asset_root": str(self.asset_root),
            "timeout_seconds": self.timeout_seconds,
            "poll_interval": self.poll_interval,
            "output_prefix": self.output_prefix,
            "config_file": str(self.config_file) if self.config_file is not None else None,
        }


def _resolve_path(value: str | os.PathLike[str], base: Path) -> Path:
    candidate = Path(str(value)).expanduser()
    if not candidate.is_absolute():
        candidate = base / candidate
    return candidate.resolve()


def _as_float(field_name: str, value: Any, source: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(
            f"{field_name} must be a number (from {source}), got {value!r}"
        ) from exc
    if result <= 0:
        raise ConfigError(f"{field_name} must be greater than 0 (from {source}), got {result}")
    return result


def _read_config_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"COMFY_CONFIG points at a missing file: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"COMFY_CONFIG is not readable JSON ({path}): {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(
            f"COMFY_CONFIG must contain a JSON object, got {type(raw).__name__}"
        )

    values: dict[str, Any] = {}
    for raw_key, raw_value in raw.items():
        key = FILE_KEY_ALIASES.get(str(raw_key).strip().lower())
        if key is None:
            continue
        if raw_value is None:
            continue
        if key in PATH_FIELDS:
            values[key] = _resolve_path(raw_value, path.parent)
        elif key in ("timeout_seconds", "poll_interval"):
            values[key] = _as_float(key, raw_value, str(path))
        else:
            values[key] = str(raw_value).strip()
    return values


def _workflow_candidates(mode: str, base_dir: Path) -> list[Path]:
    filename = DEFAULT_WORKFLOW_FILES[mode]
    candidates = [
        BUNDLED_WORKFLOW_DIR / filename,
        PACKAGE_DIR / filename,
        base_dir / "workflows" / filename,
        base_dir / filename,
    ]
    if mode == "txt2img":
        candidates += [PACKAGE_DIR / "workflow.json", base_dir / "workflow.json", base_dir / "krea2_api.json"]
    return candidates


def _default_workflow_path(mode: str, base_dir: Path) -> Path:
    for candidate in _workflow_candidates(mode, base_dir):
        if candidate.is_file():
            return candidate.resolve()
    return (BUNDLED_WORKFLOW_DIR / DEFAULT_WORKFLOW_FILES[mode]).resolve()


def _default_workflow_dir(base_dir: Path) -> Path:
    for candidate in (BUNDLED_WORKFLOW_DIR, base_dir / "workflows"):
        if candidate.is_dir():
            return candidate.resolve()
    return BUNDLED_WORKFLOW_DIR.resolve()


def load_config(
    env: Mapping[str, str] | None = None,
    *,
    cwd: Path | None = None,
) -> Config:
    """Resolve configuration from env vars, an optional JSON file and defaults."""
    environ: Mapping[str, str] = os.environ if env is None else env
    base_dir = Path(cwd).resolve() if cwd is not None else Path.cwd().resolve()

    config_file: Path | None = None
    file_values: dict[str, Any] = {}
    raw_config_path = str(environ.get("COMFY_CONFIG", "") or "").strip()
    if raw_config_path:
        config_file = _resolve_path(raw_config_path, base_dir)
        file_values = _read_config_file(config_file)

    def env_value(name: str) -> str | None:
        raw = environ.get(name)
        if raw is None:
            return None
        text = str(raw).strip()
        return text or None

    comfy_url = env_value("COMFY_URL") or file_values.get("comfy_url") or DEFAULT_COMFY_URL
    comfy_url = str(comfy_url).strip().rstrip("/")

    env_timeout = env_value("COMFY_TIMEOUT_SECONDS")
    if env_timeout is not None:
        timeout_seconds = _as_float("timeout_seconds", env_timeout, "COMFY_TIMEOUT_SECONDS")
    else:
        timeout_seconds = float(file_values.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS))

    env_poll = env_value("COMFY_POLL_INTERVAL")
    if env_poll is not None:
        poll_interval = _as_float("poll_interval", env_poll, "COMFY_POLL_INTERVAL")
    else:
        poll_interval = float(file_values.get("poll_interval", DEFAULT_POLL_INTERVAL))

    # txt2img keeps the historical WORKFLOW_PATH / COMFY_WORKFLOW precedence.
    txt2img_env = (
        env_value("WORKFLOW_TXT2IMG")
        or env_value("WORKFLOW_PATH")
        or env_value("COMFY_WORKFLOW")
    )
    if txt2img_env is not None:
        txt2img_path = _resolve_path(txt2img_env, base_dir)
    elif "workflow_txt2img" in file_values:
        txt2img_path = file_values["workflow_txt2img"]
    elif "workflow_path" in file_values:
        txt2img_path = file_values["workflow_path"]
    else:
        txt2img_path = _default_workflow_path("txt2img", base_dir)

    img2img_env = env_value("WORKFLOW_IMG2IMG")
    if img2img_env is not None:
        img2img_path = _resolve_path(img2img_env, base_dir)
    elif "workflow_img2img" in file_values:
        img2img_path = file_values["workflow_img2img"]
    else:
        img2img_path = _default_workflow_path("img2img", base_dir)

    workflow_dir_env = env_value("WORKFLOW_DIR")
    if workflow_dir_env is not None:
        workflow_dir = _resolve_path(workflow_dir_env, base_dir)
    elif "workflow_dir" in file_values:
        workflow_dir = file_values["workflow_dir"]
    else:
        workflow_dir = _default_workflow_dir(base_dir)

    asset_env = env_value("ASSET_ROOT")
    if asset_env is not None:
        asset_root = _resolve_path(asset_env, base_dir)
    elif "asset_root" in file_values:
        asset_root = file_values["asset_root"]
    else:
        # User-scoped default: survives npm/pip upgrades and never lands in cwd.
        asset_root = Path(DEFAULT_ASSET_ROOT).expanduser().resolve()

    output_prefix = (
        env_value("COMFY_OUTPUT_PREFIX")
        or file_values.get("output_prefix")
        or DEFAULT_OUTPUT_PREFIX
    )
    output_prefix = str(output_prefix).replace(chr(92), "/").strip().strip("/")
    if not output_prefix:
        output_prefix = DEFAULT_OUTPUT_PREFIX

    return Config(
        comfy_url=comfy_url,
        workflow_path=txt2img_path,
        workflow_dir=workflow_dir,
        asset_root=asset_root,
        timeout_seconds=timeout_seconds,
        poll_interval=poll_interval,
        output_prefix=output_prefix,
        config_file=config_file,
        workflows={"txt2img": txt2img_path, "img2img": img2img_path},
    )
