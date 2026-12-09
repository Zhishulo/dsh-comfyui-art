"""Generation / health / workflow-listing operations used by the MCP tools and CLI.

Two generation modes share one pipeline:

* `txt2img` - prompt only, canvas from EmptyLatentImage;
* `img2img` - prompt + reference image, uploaded to ComfyUI and encoded into the
  latent space, with a `strength` controlling how much of the reference survives.

The mode is chosen automatically from whether an init image is supplied, and the
workflow for each mode is resolved independently by :mod:`comfy_mcp.config`.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .client import (
    REQUEST_TIMEOUT_SECONDS,
    ComfyClient,
    check_model_requirements,
    check_models,
)
from .config import Config, load_config
from .errors import (
    ComfyMCPError,
    ComfyServerError,
    InvalidArgument,
    InvalidImage,
    InvalidSavePath,
    QueueTimeout,
    WorkflowInvalid,
)
from .images import InitImage, load_init_image
from .workflow import (
    MODES,
    WorkflowSpec,
    apply_generation,
    detect_nodes,
    load_workflow,
    required_models,
    validate_spec,
)

SERVER_NAME = "comfyui-krea-mcp"

PNG_SIGNATURE = bytes([137, 80, 78, 71, 13, 10, 26, 10])

ASPECT_RATIOS: dict[str, tuple[int, int]] = {
    "1:1": (1280, 1280),
    "16:9": (1920, 1080),
    "9:16": (1080, 1920),
    "4:3": (1280, 960),
    "3:4": (960, 1280),
    "3:2": (1344, 896),
    "2:3": (896, 1344),
    "21:9": (1536, 640),
}

MIN_DIMENSION = 64
MAX_DIMENSION = 4096
MAX_STEPS = 200
DEFAULT_STRENGTH = 0.55
MIN_STRENGTH = 0.05
MAX_STRENGTH = 1.0

CRITICAL_CHECKS = ("config", "workflow", "comfyui")

_LOCKS: dict[int, asyncio.Lock] = {}

_LAST_IMAGE: dict[str, Any] = {}


def gpu_lock() -> asyncio.Lock:
    """A per-event-loop lock so one GPU is never driven by two concurrent requests."""
    loop = asyncio.get_running_loop()
    key = id(loop)
    lock = _LOCKS.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _LOCKS[key] = lock
    return lock


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def last_image() -> dict[str, Any]:
    """Metadata of the most recent successful render (used by MCP resources)."""
    return dict(_LAST_IMAGE)


def _remember_image(path: Path, payload: bytes, meta: dict[str, Any]) -> None:
    _LAST_IMAGE.clear()
    _LAST_IMAGE.update(
        {
            "path": str(path),
            "bytes": len(payload),
            "mode": meta.get("mode"),
            "prompt": meta.get("prompt"),
        }
    )


def _to_multiple_of_8(value: int) -> int:
    size = int(round(int(value) / 8.0)) * 8
    return max(MIN_DIMENSION, min(MAX_DIMENSION, size))


def resolve_mode(mode: str | None, init_image: str | None) -> str:
    """Resolve 'auto' into a concrete mode and reject contradictory requests."""
    requested = str(mode or "auto").strip().lower()
    supported = ", ".join(("auto",) + MODES)
    if requested not in ("auto",) + MODES:
        raise InvalidArgument(
            f"Unknown mode '{mode}'. Supported modes: {supported}.",
            details={"supported": ["auto", *MODES]},
        )
    has_init = bool(str(init_image or "").strip())
    if requested == "auto":
        return "img2img" if has_init else "txt2img"
    if requested == "img2img" and not has_init:
        raise InvalidArgument(
            "mode='img2img' requires an init_image (path, URL or data URL).",
            hint="Pass init_image, or use mode='auto' for prompt-only generation.",
        )
    if requested == "txt2img" and has_init:
        raise InvalidArgument(
            "init_image was provided but mode='txt2img' cannot use it.",
            hint="Use mode='auto' or mode='img2img' to render from the reference image.",
        )
    return requested


def resolve_size(
    aspect_ratio: str | None, width: int | None, height: int | None
) -> tuple[int, int]:
    """Resolve and validate the output size."""
    if (width is None) != (height is None):
        raise InvalidArgument("width and height must be provided together.")
    if width is not None and height is not None:
        final_width, final_height = int(width), int(height)
    else:
        ratio = str(aspect_ratio or "1:1").strip()
        if ratio not in ASPECT_RATIOS:
            supported = ", ".join(ASPECT_RATIOS)
            raise InvalidArgument(
                f"Unknown aspect_ratio '{aspect_ratio}'. Supported: {supported}.",
                details={"supported": supported},
            )
        final_width, final_height = ASPECT_RATIOS[ratio]
    for name, value in (("width", final_width), ("height", final_height)):
        if value < MIN_DIMENSION or value > MAX_DIMENSION:
            raise InvalidArgument(
                f"{name}={value} is outside the supported range "
                f"[{MIN_DIMENSION}, {MAX_DIMENSION}]."
            )
        if value % 8 != 0:
            raise InvalidArgument(
                f"{name}={value} must be a multiple of 8 (SDXL/Krea latents require it)."
            )
    return final_width, final_height


def size_from_init_image(init: InitImage) -> tuple[int, int]:
    """Default the img2img canvas to the reference image's size."""
    if not init.width or not init.height:
        raise InvalidArgument(
            "Could not read the init_image pixel size from its header.",
            hint="Pass width and height together to choose the canvas explicitly.",
            details={"init_image": init.summary()},
        )
    return _to_multiple_of_8(init.width), _to_multiple_of_8(init.height)


def resolve_save_path(asset_root: Path, save_path: str) -> Path:
    """Resolve save_path under ASSET_ROOT, rejecting traversal and non-PNG paths."""
    raw = str(save_path or "").strip()
    if not raw:
        raise InvalidSavePath("save_path must not be empty.")
    if chr(0) in raw:
        raise InvalidSavePath("save_path must not contain NUL bytes.")
    candidate = Path(raw)
    if candidate.is_absolute() or candidate.drive:
        raise InvalidSavePath(
            f"save_path must be relative to ASSET_ROOT, got an absolute path: {raw}"
        )
    if any(part == ".." for part in candidate.parts):
        raise InvalidSavePath(
            f"save_path must not contain '..' path components: {raw}"
        )
    if candidate.suffix.lower() != ".png":
        raise InvalidSavePath(
            f"save_path must end with '.png' (ComfyUI SaveImage output), got: {raw}"
        )
    root = Path(asset_root).resolve()
    target = (root / candidate).resolve()
    if target == root or not target.is_relative_to(root):
        raise InvalidSavePath(
            f"save_path escapes ASSET_ROOT ({root}): {raw}"
        )
    return target


def normalise_seed(seed: int | None) -> int:
    if seed is None:
        return random.randint(1, 2 ** 48 - 1)
    try:
        value = int(seed)
    except (TypeError, ValueError) as exc:
        raise InvalidArgument(f"seed must be an integer, got {seed!r}.") from exc
    if value < 0 or value > 2 ** 63 - 1:
        raise InvalidArgument(f"seed={value} is outside the supported range [0, 2^63-1].")
    return value


def normalise_steps(spec: WorkflowSpec, steps: int | None) -> int | None:
    if steps is None:
        return None
    try:
        value = int(steps)
    except (TypeError, ValueError) as exc:
        raise InvalidArgument(f"steps must be an integer, got {steps!r}.") from exc
    if value < 1 or value > MAX_STEPS:
        raise InvalidArgument(f"steps={value} is outside the supported range [1, {MAX_STEPS}].")
    if spec.steps_key is None:
        raise InvalidArgument(
            f"Workflow sampler node {spec.seed_node} has no 'steps' input to override."
        )
    return value


def normalise_strength(
    mode: str, strength: float | None, spec: WorkflowSpec
) -> float | None:
    """Validate the img2img diffusion strength (1.0 = ignore the reference)."""
    if mode != "img2img":
        if strength is not None:
            raise InvalidArgument(
                "strength only applies to mode='img2img'; text-to-image has no reference image.",
                hint="Drop strength, or pass an init_image and use mode='img2img'.",
            )
        return None
    if spec.strength_mode is None:
        raise WorkflowInvalid(
            "The img2img workflow exposes no strength control "
            "(needs KSampler.denoise or KSamplerAdvanced.start_at_step).",
            details={"parameters": spec.summary()},
        )
    if strength is None:
        return DEFAULT_STRENGTH
    try:
        value = float(strength)
    except (TypeError, ValueError) as exc:
        raise InvalidArgument(f"strength must be a number, got {strength!r}.") from exc
    if value < MIN_STRENGTH or value > MAX_STRENGTH:
        raise InvalidArgument(
            f"strength={value} is outside the supported range "
            f"[{MIN_STRENGTH}, {MAX_STRENGTH}]."
        )
    return value


def _sanitise_name(value: str, fallback: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in "-_") else "-" for ch in str(value))
    cleaned = "-".join(part for part in cleaned.split("-") if part)
    return cleaned or fallback


def _combo_prefix(output_prefix: str, stem: str) -> str:
    root = _sanitise_name(output_prefix, "comfy-mcp")
    leaf = _sanitise_name(stem, "image")
    return f"{root}/{leaf}"


def _pick_image_output(
    outputs: dict[str, Any], spec: WorkflowSpec
) -> dict[str, Any] | None:
    """Prefer the configured SaveImage node, then any node that produced images."""
    order: list[str] = []
    if spec.save_node:
        order.append(str(spec.save_node))
    for node_id in spec.save_image_nodes:
        if str(node_id) not in order:
            order.append(str(node_id))
    for node_id in outputs:
        if str(node_id) not in order:
            order.append(str(node_id))
    for node_id in order:
        node_output = outputs.get(node_id)
        if isinstance(node_output, dict):
            images = node_output.get("images")
            if isinstance(images, list) and images and isinstance(images[0], dict):
                return {**images[0], "node": node_id}
    return None


def _status_messages(status: dict[str, Any]) -> str:
    messages = status.get("messages")
    if not isinstance(messages, list):
        return ""
    parts: list[str] = []
    for entry in messages:
        if isinstance(entry, (list, tuple)) and len(entry) >= 2:
            kind, payload = entry[0], entry[1]
            if isinstance(payload, dict):
                text = payload.get("message") or payload.get("exception_message")
                if text:
                    parts.append(f"{kind}: {text}")
    return "; ".join(parts[:4])


async def _wait_for_result(
    client: ComfyClient,
    prompt_id: str,
    spec: WorkflowSpec,
    deadline: float,
    timeout_seconds: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    polls = 0
    last_error: str | None = None
    while True:
        polls += 1
        remaining = deadline - time.monotonic()
        history = None
        try:
            history = await client.get_history(
                prompt_id,
                timeout=min(REQUEST_TIMEOUT_SECONDS, max(1.0, remaining)),
            )
        except ComfyMCPError as exc:
            last_error = exc.message
        if history and prompt_id in history:
            entry = history.get(prompt_id) or {}
            outputs = entry.get("outputs") if isinstance(entry, dict) else None
            status = entry.get("status") if isinstance(entry, dict) else None
            if isinstance(status, dict) and status.get("status_str") == "error":
                raise ComfyServerError(
                    f"ComfyUI reported a generation error for prompt {prompt_id}: "
                    f"{_status_messages(status) or 'see the ComfyUI console log'}.",
                    details={"prompt_id": prompt_id, "status": status},
                )
            image = _pick_image_output(outputs or {}, spec)
            if image is not None:
                return image, {"poll_count": polls, "status": status}
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        await asyncio.sleep(min(client.poll_interval, remaining))

    queue_info = None
    try:
        queue_info = await client.queue_state()
    except ComfyMCPError:
        queue_info = None
    details: dict[str, Any] = {
        "prompt_id": prompt_id,
        "timeout_seconds": timeout_seconds,
        "polls": polls,
    }
    if last_error:
        details["last_poll_error"] = last_error
    if queue_info:
        details["queue"] = queue_info
    raise QueueTimeout(
        f"Timed out after {timeout_seconds:g}s waiting for ComfyUI prompt {prompt_id}.",
        details=details,
    )


async def generate_game_art(
    config: Config | None = None,
    *,
    prompt: str,
    save_path: str,
    mode: str | None = "auto",
    init_image: str | None = None,
    strength: float | None = None,
    aspect_ratio: str | None = None,
    width: int | None = None,
    height: int | None = None,
    style_prefix: str | None = None,
    negative_prompt: str | None = None,
    seed: int | None = None,
    steps: int | None = None,
) -> dict[str, Any]:
    """Generate one image (text-to-image or image-to-image) and persist it."""
    cfg = config or load_config()
    started_wall = _utc_now()
    started = time.monotonic()

    prompt_text = str(prompt or "").strip()
    if not prompt_text:
        raise InvalidArgument("prompt must not be empty.")

    resolved_mode = resolve_mode(mode, init_image)
    workflow_path = cfg.workflow_for(resolved_mode)
    target = resolve_save_path(cfg.asset_root, save_path)

    workflow = load_workflow(workflow_path)
    spec = detect_nodes(workflow)
    validate_spec(spec, resolved_mode)
    actual_steps = normalise_steps(spec, steps)
    actual_seed = normalise_seed(seed)
    actual_strength = normalise_strength(resolved_mode, strength, spec)

    reference: InitImage | None = None
    if resolved_mode == "img2img":
        reference = await load_init_image(str(init_image), cfg.asset_root)
        if width is not None or height is not None:
            final_width, final_height = resolve_size(aspect_ratio, width, height)
            size_source = "explicit"
        elif aspect_ratio:
            final_width, final_height = resolve_size(aspect_ratio, None, None)
            size_source = "aspect_ratio"
        else:
            final_width, final_height = size_from_init_image(reference)
            size_source = "init_image"
    else:
        final_width, final_height = resolve_size(aspect_ratio, width, height)
        if width is not None or height is not None:
            size_source = "explicit"
        else:
            size_source = "aspect_ratio" if aspect_ratio else "default"

    if aspect_ratio:
        ratio_label = str(aspect_ratio).strip()
    elif width is not None or height is not None:
        ratio_label = f"{final_width}x{final_height}"
    else:
        ratio_label = "1:1" if resolved_mode == "txt2img" else f"{final_width}x{final_height}"

    relative = target.relative_to(Path(cfg.asset_root).resolve()).as_posix()
    filename_prefix = _combo_prefix(cfg.output_prefix, target.stem)

    async with gpu_lock():
        async with ComfyClient(
            cfg.comfy_url,
            timeout_seconds=cfg.timeout_seconds,
            poll_interval=cfg.poll_interval,
        ) as client:
            await client.system_stats()
            models = await check_models(client, workflow, strict=True)
            uploaded_reference: str | None = None
            if reference is not None:
                uploaded_reference = await client.upload_image(
                    reference.data,
                    reference.filename,
                    reference.mime_type,
                )
            edited, applied = apply_generation(
                workflow,
                spec,
                prompt=prompt_text,
                width=final_width,
                height=final_height,
                seed=actual_seed,
                style_prefix=style_prefix,
                negative_prompt=negative_prompt,
                steps=actual_steps,
                filename_prefix=filename_prefix,
                mode=resolved_mode,
                strength=actual_strength,
                init_image=uploaded_reference,
            )
            queued_at = _utc_now()
            prompt_id = await client.submit(edited)
            deadline = time.monotonic() + cfg.timeout_seconds
            image, wait_info = await _wait_for_result(
                client, prompt_id, spec, deadline, cfg.timeout_seconds
            )
            payload = await client.fetch_image(image)
            completed_at = _utc_now()
            if not payload.startswith(PNG_SIGNATURE):
                raise ComfyServerError(
                    "ComfyUI /view did not return a PNG image.",
                    details={"bytes": len(payload), "image": image},
                )

            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            elapsed = time.monotonic() - started
            _remember_image(target, payload, {"mode": resolved_mode, "prompt": prompt_text})

            sidecar_path = target.with_suffix(".json")
            sidecar = {
                "generator": SERVER_NAME,
                "generator_version": __version__,
                "created_at": completed_at,
                "mode": resolved_mode,
                "prompt": prompt_text,
                "style_prefix": style_prefix,
                "negative_prompt": negative_prompt,
                "aspect_ratio": ratio_label,
                "width": final_width,
                "height": final_height,
                "size_source": size_source,
                "seed": actual_seed,
                "steps": actual_steps,
                "strength": actual_strength,
                "init_image": reference.summary() if reference is not None else None,
                "uploaded_reference": uploaded_reference,
                "saved_to": relative,
                "workflow_path": str(workflow_path),
                "workflow_name": workflow_path.name,
                "workflow_nodes": len(workflow),
                "applied": applied,
                "comfy_url": cfg.comfy_url,
                "comfy_image": image,
                "prompt_id": prompt_id,
                "models": required_models(workflow),
                "models_check": models,
                "timing": {
                    "started_at": started_wall,
                    "queued_at": queued_at,
                    "completed_at": completed_at,
                    "elapsed_seconds": round(elapsed, 3),
                    "poll_count": wait_info.get("poll_count", 0),
                },
            }
            sidecar_path.write_text(
                json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    return {
        "status": "ok",
        "mode": resolved_mode,
        "saved_to": relative,
        "absolute_path": str(target),
        "sidecar": sidecar_path.name,
        "aspect_ratio": ratio_label,
        "width": final_width,
        "height": final_height,
        "size_source": size_source,
        "noise_seed": actual_seed,
        "steps": actual_steps,
        "strength": actual_strength,
        "init_image": reference.summary() if reference is not None else None,
        "prompt_id": prompt_id,
        "workflow": workflow_path.name,
        "elapsed": round(elapsed, 3),
    }


def _extract_comfy_version(stats: dict[str, Any]) -> str | None:
    if not isinstance(stats, dict):
        return None
    system = stats.get("system")
    containers = [system if isinstance(system, dict) else {}, stats]
    for container in containers:
        for key in ("comfyui_version", "comfy_version", "version"):
            value = container.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def _probe_asset_root(asset_root: Path) -> tuple[bool, str]:
    try:
        asset_root.mkdir(parents=True, exist_ok=True)
        probe = asset_root / ".comfy_mcp_write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True, f"asset root is writable: {asset_root}"
    except OSError as exc:
        return False, f"asset root is not writable ({asset_root}): {exc}"


def _mode_workflow_paths(cfg: Config) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for mode in MODES:
        try:
            paths[mode] = cfg.workflow_for(mode)
        except ComfyMCPError:
            paths[mode] = cfg.workflow_path
    return paths


async def health(config: Config | None = None) -> dict[str, Any]:
    """Best-effort health report: config, both workflows, ComfyUI, queue and models."""
    cfg = config or load_config()
    started = time.monotonic()
    checks: list[dict[str, Any]] = []
    hints: list[str] = []

    def add(name: str, ok: bool, message: str, **extra: Any) -> None:
        entry: dict[str, Any] = {"name": name, "ok": bool(ok), "message": message}
        entry.update(extra)
        checks.append(entry)

    asset_ok, asset_message = _probe_asset_root(cfg.asset_root)
    add("config", asset_ok, asset_message, **cfg.to_public_dict())
    if not asset_ok:
        hints.append("Set ASSET_ROOT to a writable directory.")

    mode_reports: dict[str, dict[str, Any]] = {}
    mode_requirements: dict[str, list[dict[str, Any]]] = {}
    default_workflow: dict[str, Any] | None = None
    default_spec: WorkflowSpec | None = None

    for mode, path in _mode_workflow_paths(cfg).items():
        report: dict[str, Any] = {
            "path": str(path),
            "exists": path.is_file(),
            "valid": False,
        }
        try:
            workflow = load_workflow(path)
            spec = detect_nodes(workflow)
            validate_spec(spec, mode)
            report.update(
                {
                    "valid": True,
                    "nodes": len(workflow),
                    "parameters": spec.summary(),
                }
            )
            mode_requirements[mode] = required_models(workflow)
            if mode == "txt2img":
                default_workflow, default_spec = workflow, spec
            add(
                "workflow" if mode == "txt2img" else f"workflow:{mode}",
                True,
                f"{mode} workflow loaded: {path.name}",
                mode=mode,
                path=str(path),
                nodes=len(workflow),
                parameters=spec.summary(),
            )
        except ComfyMCPError as exc:
            report["error"] = exc.to_dict()["error"]
            mode_requirements[mode] = []
            add(
                "workflow" if mode == "txt2img" else f"workflow:{mode}",
                False,
                f"{mode}: {exc.message}",
                mode=mode,
                error_type=exc.kind,
                path=str(path),
            )
            hints.append(f"[{mode}] {exc.hint}")
        mode_reports[mode] = report

    union_requirements: list[dict[str, Any]] = []
    seen_files: set[tuple[str, str, str]] = set()
    for requirements in mode_requirements.values():
        for requirement in requirements:
            key = (requirement["class_type"], requirement["input"], requirement["file"])
            if key in seen_files:
                continue
            seen_files.add(key)
            union_requirements.append(requirement)

    outputs: dict[str, Any] = {}
    async with ComfyClient(
        cfg.comfy_url,
        timeout_seconds=cfg.timeout_seconds,
        poll_interval=cfg.poll_interval,
    ) as client:
        try:
            stats = await client.system_stats()
            version = _extract_comfy_version(stats)
            devices = stats.get("devices") if isinstance(stats.get("devices"), list) else []
            outputs["comfyui_version"] = version
            outputs["devices"] = devices
            add(
                "comfyui",
                True,
                f"ComfyUI is reachable at {cfg.comfy_url}"
                + (f" (version {version})" if version else ""),
                version=version,
                url=cfg.comfy_url,
            )
        except ComfyMCPError as exc:
            add("comfyui", False, exc.message, error_type=exc.kind, url=cfg.comfy_url)
            hints.append(exc.hint)

        try:
            queue = await client.queue_state()
            outputs["queue"] = queue
            add(
                "queue",
                True,
                f"queue running={queue['running']} pending={queue['pending']}",
                **queue,
            )
        except ComfyMCPError as exc:
            add("queue", False, exc.message, error_type=exc.kind)

        if union_requirements:
            model_report = await check_model_requirements(
                client, union_requirements, strict=False
            )
            outputs["models"] = model_report
            missing = model_report.get("missing") or []
            missing_files = sorted({item["file"] for item in missing})
            ok = model_report.get("status") in ("ok", "skipped")
            message = {
                "ok": f"{model_report.get('checked', 0)} model reference(s) verified",
                "skipped": "workflow declares no model loaders to verify",
                "partial": "some model references could not be verified",
                "missing": "missing model file(s): " + ", ".join(missing_files),
                "unknown": model_report.get("reason") or "/object_info unavailable",
            }.get(str(model_report.get("status")), str(model_report.get("status")))
            add(
                "models",
                ok,
                message,
                **{k: model_report.get(k) for k in ("checked", "missing", "unverified")},
            )
            if missing:
                hints.append(
                    "Install the missing model files or edit the workflow: "
                    + ", ".join(missing_files)
                )
            for mode, requirements in mode_requirements.items():
                used = {requirement["file"] for requirement in requirements}
                mode_reports[mode]["missing_models"] = [
                    item for item in missing_files if item in used
                ]

    critical_ok = all(check["ok"] for check in checks if check["name"] in CRITICAL_CHECKS)
    all_ok = all(check["ok"] for check in checks)
    status = "ok" if all_ok else ("degraded" if critical_ok else "error")
    elapsed = time.monotonic() - started
    return {
        "status": status,
        "ok": status == "ok",
        "server": SERVER_NAME,
        "version": __version__,
        "comfy_url": cfg.comfy_url,
        "comfyui_version": outputs.get("comfyui_version"),
        "queue": outputs.get("queue"),
        "workflow": {
            "path": str(cfg.workflow_path),
            "exists": cfg.workflow_path.is_file(),
            "valid": default_workflow is not None,
            "nodes": len(default_workflow) if default_workflow else 0,
            "parameters": default_spec.summary() if default_spec else None,
        },
        "modes": mode_reports,
        "models": outputs.get("models"),
        "checks": checks,
        "hints": hints,
        "config": cfg.to_public_dict(),
        "elapsed": round(elapsed, 3),
    }


def list_workflows(config: Config | None = None) -> dict[str, Any]:
    """List workflow JSON files in the workflows directory with detected parameters."""
    cfg = config or load_config()
    directory = Path(cfg.workflow_dir)
    active = Path(cfg.workflow_path).resolve()
    mode_paths = {mode: path.resolve() for mode, path in _mode_workflow_paths(cfg).items()}
    workflows: list[dict[str, Any]] = []
    if directory.is_dir():
        for path in sorted(directory.glob("*.json")):
            entry: dict[str, Any] = {
                "name": path.name,
                "path": str(path),
                "mode": next(
                    (mode for mode, mode_path in mode_paths.items() if mode_path == path.resolve()),
                    None,
                ),
                "active": path.resolve() == active,
            }
            try:
                workflow = load_workflow(path)
                spec = detect_nodes(workflow)
                entry.update(
                    {
                        "valid": True,
                        "nodes": len(workflow),
                        "parameters": spec.summary(),
                        "models": required_models(workflow),
                        "supports": {
                            "txt2img": spec.supports_txt2img,
                            "img2img": spec.supports_img2img,
                        },
                    }
                )
            except ComfyMCPError as exc:
                entry.update({"valid": False, "error": exc.to_dict()["error"]})
            workflows.append(entry)
    else:
        return {
            "status": "ok",
            "workflow_dir": str(directory),
            "workflow_dir_exists": False,
            "active_workflow": str(cfg.workflow_path),
            "modes": {mode: str(path) for mode, path in mode_paths.items()},
            "count": 0,
            "workflows": [],
            "hint": "Set WORKFLOW_DIR (or workflow_dir in COMFY_CONFIG) to the folder holding workflow JSON files.",
        }
    return {
        "status": "ok",
        "workflow_dir": str(directory),
        "workflow_dir_exists": True,
        "active_workflow": str(cfg.workflow_path),
        "modes": {mode: str(path) for mode, path in mode_paths.items()},
        "count": len(workflows),
        "workflows": workflows,
    }


def list_modes(config: Config | None = None) -> dict[str, Any]:
    """Describe the supported generation modes, their workflows and input formats."""
    cfg = config or load_config()
    defaults = {"txt2img": ASPECT_RATIOS, "img2img": {"default": "reference image size"}}
    modes: list[dict[str, Any]] = []
    for mode in MODES:
        try:
            path = cfg.workflow_for(mode)
        except ComfyMCPError:
            path = cfg.workflow_path
        entry: dict[str, Any] = {
            "mode": mode,
            "workflow_path": str(path),
            "workflow_exists": path.is_file(),
            "requires_init_image": mode == "img2img",
            "default_options": defaults[mode],
        }
        try:
            spec = detect_nodes(load_workflow(path))
            entry["workflow_parameters"] = spec.summary()
        except ComfyMCPError as exc:
            entry["workflow_error"] = exc.to_dict()["error"]
        modes.append(entry)
    return {
        "status": "ok",
        "server": SERVER_NAME,
        "version": __version__,
        "modes": modes,
        "mode_param": "auto selects img2img when init_image is provided, otherwise txt2img",
        "strength": {
            "applies_to": "img2img",
            "default": DEFAULT_STRENGTH,
            "range": [MIN_STRENGTH, MAX_STRENGTH],
            "meaning": "1.0 ignores the reference image; 0.05 barely changes it",
        },
        "init_image": {
            "forms": [
                "data:image/png;base64,...",
                "http(s)://host/image.png",
                "C:\\absolute\\path\\image.png",
                "path relative to ASSET_ROOT",
            ],
            "max_bytes": 20 * 1024 * 1024,
            "mime_types": ["image/png", "image/jpeg", "image/webp", "image/gif", "image/bmp"],
        },
        "aspect_ratios": ASPECT_RATIOS,
    }
