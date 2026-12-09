"""FastMCP stdio server exposing the shared ComfyUI Krea image-generation backend.

Compatible with both the MCP Python SDK 1.x (FastMCP) and 2.x (MCPServer, which
renamed FastMCP). Every tool returns a JSON string; failures are serialised via
:class:`comfy_mcp.errors.ComfyMCPError` instead of propagating a traceback.

Generation modes
----------------
* `txt2img` - prompt only (bundled `krea2_turbo.json`).
* `img2img` - prompt + reference image (bundled `krea2_turbo_img2img.json`).
* `auto` - img2img when `init_image` is supplied, txt2img otherwise.

Both modes run on the locally deployed Krea 2 Turbo model; the workflow behind
each mode is configurable through WORKFLOW_TXT2IMG / WORKFLOW_IMG2IMG.
"""

from __future__ import annotations

import base64
import inspect
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal

from . import __version__
from .config import load_config
from .core import generate_game_art as _generate_game_art
from .core import health as _health
from .core import last_image as _last_image
from .core import list_modes as _list_modes
from .core import list_workflows as _list_workflows
from .errors import ComfyMCPError

SERVER_NAME = "comfyui-krea-mcp"

INSTRUCTIONS = (
    "Shared image-generation backend for game art built on a local ComfyUI instance "
    "running the Krea 2 Turbo model. Two modes are supported and switch automatically: "
    "txt2img (prompt only) and img2img (prompt + reference image via init_image, with a "
    "strength knob). Use generate_game_art / generate_image to render into ASSET_ROOT, "
    "list_modes to inspect the configured workflows, and comfy_health to diagnose the "
    "ComfyUI connection, workflow files and model inventory. All tools return JSON "
    "strings; errors carry a stable type field (ComfyUnreachable / WorkflowInvalid / "
    "MissingModels / InvalidImage / QueueTimeout / ...)."
)

MODE_LITERAL = Literal["auto", "txt2img", "img2img"]


def _build_mcp_server() -> Any:
    """Build the FastMCP/MCPServer instance across MCP SDK 1.x and 2.x."""
    try:
        from mcp.server.fastmcp import FastMCP  # type: ignore

        return FastMCP(SERVER_NAME, instructions=INSTRUCTIONS)
    except Exception:  # pragma: no cover - depends on installed SDK generation
        from mcp.server.mcpserver import MCPServer  # type: ignore

        return MCPServer(SERVER_NAME, instructions=INSTRUCTIONS)


mcp = _build_mcp_server()


def _register_resources(server: Any) -> None:
    """Expose read-only MCP resources across SDK generations (best effort)."""
    try:
        @server.resource(
            "comfyui://config",
            name="comfyui-config",
            description="Resolved COMFY_* configuration and per-mode workflow paths.",
            mime_type="application/json",
        )
        def comfyui_config() -> str:
            return json.dumps(load_config().to_public_dict(), ensure_ascii=False, indent=2)

        @server.resource(
            "comfyui://workflows",
            name="comfyui-workflows",
            description="Workflow JSON files with their detected editable nodes and mode binding.",
            mime_type="application/json",
        )
        def comfyui_workflows() -> str:
            return json.dumps(_list_workflows(), ensure_ascii=False, indent=2)

        @server.resource(
            "comfyui://modes",
            name="comfyui-modes",
            description="Supported generation modes, defaults and init_image input forms.",
            mime_type="application/json",
        )
        def comfyui_modes() -> str:
            return json.dumps(_list_modes(), ensure_ascii=False, indent=2)

        @server.resource(
            "comfyui://last-image",
            name="comfyui-last-image",
            description="PNG bytes of the most recent successful render.",
            mime_type="image/png",
        )
        def comfyui_last_image() -> bytes:
            info = _last_image()
            path = info.get("path")
            if not path or not Path(path).is_file():
                raise ValueError("No image has been rendered yet in this session.")
            return Path(path).read_bytes()
    except Exception:  # pragma: no cover - resource API differs between SDKs
        traceback.print_exc(file=sys.stderr)


_register_resources(mcp)


async def _safe_json(
    operation: Callable[[Any], Any],
) -> str:
    """Run an operation with a resolved Config and serialise the outcome to JSON."""
    try:
        config = load_config()
    except ComfyMCPError as exc:
        return json.dumps(exc.to_dict(), ensure_ascii=False)
    try:
        payload = operation(config)
        if inspect.isawaitable(payload):
            payload = await payload
    except ComfyMCPError as exc:
        return json.dumps(exc.to_dict(), ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001 - last-resort readable error
        traceback.print_exc(file=sys.stderr)
        return json.dumps(
            {
                "status": "error",
                "error": {
                    "type": "InternalError",
                    "message": f"Unexpected server error: {type(exc).__name__}: {exc}",
                    "hint": "Check the MCP server stderr log for the traceback.",
                },
            },
            ensure_ascii=False,
        )
    return json.dumps(payload, ensure_ascii=False)


async def _run_generation(
    include_image: bool,
    **kwargs: Any,
) -> str:
    async def operation(config: Any) -> dict[str, Any]:
        result = await _generate_game_art(config, **kwargs)
        if include_image:
            payload = Path(result["absolute_path"]).read_bytes()
            result["image_data_uri"] = (
                "data:image/png;base64," + base64.b64encode(payload).decode("ascii")
            )
            result["image_base64_bytes"] = len(payload)
        return result

    return await _safe_json(operation)


@mcp.tool()
async def generate_game_art(
    prompt: str,
    save_path: str,
    mode: MODE_LITERAL = "auto",
    init_image: str | None = None,
    strength: float | None = None,
    aspect_ratio: str | None = None,
    width: int | None = None,
    height: int | None = None,
    style_prefix: str | None = None,
    negative_prompt: str | None = None,
    seed: int | None = None,
    steps: int | None = None,
    include_image: bool = False,
) -> str:
    """调用本地 ComfyUI（Krea 2 Turbo）生成游戏美术资源，支持文生图 / 图生图按需切换。

    - prompt: 画面主体提示词（会拼接工作流里的固定画风前缀 string_a）
    - save_path: 相对 ASSET_ROOT 的保存路径，例如 'icons/map_container.png'
    - mode: 'auto' 自动选择（传了 init_image 就是图生图）/ 'txt2img' 文生图 / 'img2img' 图生图
    - init_image: 图生图的参考图，支持绝对路径、ASSET_ROOT 相对路径、http(s) 链接或 data:image/...;base64
    - strength: 图生图重绘强度 0.05-1.0（默认 0.55；越大越偏离参考图），文生图不可用
    - aspect_ratio: 画幅比例，支持 1:1, 16:9, 9:16, 4:3, 3:4, 3:2, 2:3, 21:9；图生图不传则沿用参考图尺寸
    - width/height: 同时传入时覆盖 aspect_ratio（必须是 8 的倍数）
    - style_prefix: 临时覆盖工作流固定画风前缀（string_a）
    - negative_prompt: 负面提示词（写入工作流 negative CLIPTextEncode）
    - seed: 噪声种子，不传则随机
    - steps: 采样步数，不传则沿用工作流
    - include_image: 为 true 时在返回 JSON 里附带 'image_data_uri'（内联 PNG，方便无法读文件的客户端）
    返回 JSON 字符串: status/mode/saved_to/width/height/noise_seed/strength/init_image/elapsed 等。
    """
    return await _run_generation(
        include_image,
        prompt=prompt,
        save_path=save_path,
        mode=mode,
        init_image=init_image,
        strength=strength,
        aspect_ratio=aspect_ratio,
        width=width,
        height=height,
        style_prefix=style_prefix,
        negative_prompt=negative_prompt,
        seed=seed,
        steps=steps,
    )


@mcp.tool()
async def generate_image(
    prompt: str,
    save_path: str,
    mode: MODE_LITERAL = "auto",
    init_image: str | None = None,
    strength: float | None = None,
    aspect_ratio: str | None = None,
    width: int | None = None,
    height: int | None = None,
    style_prefix: str | None = None,
    negative_prompt: str | None = None,
    seed: int | None = None,
    steps: int | None = None,
    include_image: bool = False,
) -> str:
    """generate_game_art 的别名，方便通用图像客户端直接调用（参数与返回完全一致）。"""
    return await _run_generation(
        include_image,
        prompt=prompt,
        save_path=save_path,
        mode=mode,
        init_image=init_image,
        strength=strength,
        aspect_ratio=aspect_ratio,
        width=width,
        height=height,
        style_prefix=style_prefix,
        negative_prompt=negative_prompt,
        seed=seed,
        steps=steps,
    )


@mcp.tool()
async def comfy_health() -> str:
    """体检：ComfyUI 连通性/版本、队列深度、文生图与图生图工作流有效性、模型文件是否齐备。

    返回 JSON 字符串，包含 status(ok/degraded/error)、checks[]、hints[]、
    comfyui_version、queue、modes{}（每个模式的 workflow/parameters）、workflow.parameters 等。
    """
    return await _safe_json(lambda cfg: _health(cfg))


@mcp.tool()
async def list_workflows() -> str:
    """列出 WORKFLOW_DIR 下的工作流 JSON，标注所属模式（txt2img/img2img）与可编辑节点。"""
    return await _safe_json(lambda cfg: _list_workflows(cfg))


@mcp.tool()
async def list_modes() -> str:
    """列出支持的生成模式（txt2img / img2img）、各自绑定的工作流、strength 范围与 init_image 输入格式。"""
    return await _safe_json(lambda cfg: _list_modes(cfg))


def main() -> None:
    """Console-script entry point: serve MCP over stdio."""
    mcp.run(transport="stdio")


if __name__ == "__main__":  # pragma: no cover
    main()
