"""Test-suite for comfyui-krea-mcp.

Every test is a plain `test_*` function so it runs both through
`python tests/run_tests.py` (stdlib runner, no pytest needed) and pytest.
A stdlib mock ComfyUI server is used throughout; no GPU or network is required.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import importlib
import json
import os
import socket
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = Path(__file__).resolve().parent
for candidate in (str(REPO_ROOT), str(TESTS_DIR)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from mock_comfy import MockComfy, tiny_png  # noqa: E402

from comfy_mcp.config import load_config  # noqa: E402
from comfy_mcp.core import generate_game_art, health, list_modes, list_workflows  # noqa: E402
from comfy_mcp.errors import (  # noqa: E402
    ComfyMCPError,
    ComfyServerError,
    ComfyUnreachable,
    InvalidArgument,
    InvalidImage,
    InvalidSavePath,
    MissingModels,
    QueueTimeout,
    WorkflowInvalid,
)

WORKFLOW_PATH = (REPO_ROOT / "workflows" / "krea2_turbo.json").resolve()
IMG2IMG_WORKFLOW_PATH = (REPO_ROOT / "workflows" / "krea2_turbo_img2img.json").resolve()


@contextlib.contextmanager
def temporary_env(**values: Any) -> Any:
    saved: dict[str, str | None] = {}
    for key, value in values.items():
        saved[key] = os.environ.get(key)
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = str(value)
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextlib.contextmanager
def assert_raises(expected: type[BaseException]) -> Any:
    box: dict[str, Any] = {"error": None}
    try:
        yield box
    except expected as exc:
        box["error"] = exc
        return
    except BaseException as exc:  # noqa: BLE001
        raise AssertionError(
            f"expected {expected.__name__}, got {type(exc).__name__}: {exc}"
        ) from exc
    raise AssertionError(f"expected {expected.__name__}, but nothing was raised")


@contextlib.contextmanager
def backend_env(mock: MockComfy, asset_root: Path) -> Any:
    with temporary_env(
        COMFY_URL=mock.url,
        WORKFLOW_PATH=str(WORKFLOW_PATH),
        WORKFLOW_DIR=str(WORKFLOW_PATH.parent),
        ASSET_ROOT=str(asset_root),
        COMFY_TIMEOUT_SECONDS="15",
        COMFY_POLL_INTERVAL="0.02",
        COMFY_OUTPUT_PREFIX="tests",
        COMFY_CONFIG="",
    ):
        yield


def _closed_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


# -- generation -------------------------------------------------------------


def test_generate_success_writes_png_and_sidecar() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with MockComfy(WORKFLOW_PATH) as mock:
            with backend_env(mock, root):
                config = load_config()
                result = asyncio.run(
                    generate_game_art(
                        config,
                        prompt="a red cube icon",
                        save_path="icons/cube.png",
                        aspect_ratio="16:9",
                        seed=42,
                        steps=8,
                    )
                )
            assert mock.submitted, "the workflow should have been submitted"
            assert len(mock.submitted) == 1

        assert result["status"] == "ok", result
        assert result["width"] == 1920 and result["height"] == 1080, result
        assert result["noise_seed"] == 42
        assert result["steps"] == 8
        assert result["elapsed"] >= 0
        assert result["saved_to"].replace(chr(92), "/") == "icons/cube.png"

        target = root / "icons" / "cube.png"
        assert target.is_file(), target
        data = target.read_bytes()
        assert data[:8] == bytes([137, 80, 78, 71, 13, 10, 26, 10]), data[:8]

        sidecar_path = target.with_suffix(".json")
        assert sidecar_path.is_file(), sidecar_path
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        assert sidecar["prompt"] == "a red cube icon"
        assert sidecar["seed"] == 42 and sidecar["width"] == 1920 and sidecar["height"] == 1080
        assert sidecar["workflow_name"] == "krea2_turbo.json"
        assert sidecar["comfy_url"] == mock.url
        assert sidecar["timing"]["elapsed_seconds"] >= 0
        assert sidecar["timing"]["poll_count"] >= 1
        assert sidecar["models_check"]["status"] == "ok"

        posted = mock.submitted[0]["prompt"]
        assert posted["300"]["inputs"]["string_b"] == "a red cube icon"
        assert posted["8"]["inputs"]["width"] == 1920
        assert posted["8"]["inputs"]["height"] == 1080
        assert posted["7"]["inputs"]["noise_seed"] == 42
        assert posted["7"]["inputs"]["steps"] == 8
        assert posted["71"]["inputs"]["filename_prefix"] == "tests/cube"


def test_generate_falls_back_to_any_image_output_node() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with MockComfy(WORKFLOW_PATH, output_node="999") as mock:
            with backend_env(mock, root):
                config = load_config()
                result = asyncio.run(
                    generate_game_art(config, prompt="fallback", save_path="fallback.png", width=512, height=512)
                )
        assert result["status"] == "ok", result
        assert (root / "fallback.png").is_file()
        assert (root / "fallback.json").is_file()


# -- path traversal ---------------------------------------------------------


def test_save_path_traversal_rejected() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        bad_paths = [
            "../escape.png",
            "nested/../../escape.png",
            "C:/Windows/escape.png",
            "/tmp/escape.png",
            "notes.txt",
            "",
        ]
        with MockComfy(WORKFLOW_PATH) as mock:
            with backend_env(mock, root):
                config = load_config()
                for bad_path in bad_paths:
                    with assert_raises(InvalidSavePath) as box:
                        asyncio.run(generate_game_art(config, prompt="traversal", save_path=bad_path))
                    assert box["error"].kind == "InvalidSavePath", (bad_path, box["error"])
            assert mock.submitted == [], "nothing should reach ComfyUI for a rejected path"
        assert not (root.parent / "escape.png").exists()


def test_asset_root_escape_is_not_written() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "assets"
        root.mkdir()
        with MockComfy(WORKFLOW_PATH) as mock:
            with backend_env(mock, root):
                config = load_config()
                with assert_raises(InvalidSavePath):
                    asyncio.run(generate_game_art(config, prompt="x", save_path="../../outside.png"))
        assert not (root.parent.parent / "outside.png").exists()


# -- failure modes ----------------------------------------------------------


def test_queue_timeout() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with MockComfy(WORKFLOW_PATH, never_ready=True) as mock:
            with backend_env(mock, root):
                os.environ["COMFY_TIMEOUT_SECONDS"] = "0.6"
                os.environ["COMFY_POLL_INTERVAL"] = "0.05"
                config = load_config()
                started = time.monotonic()
                with assert_raises(QueueTimeout) as box:
                    asyncio.run(generate_game_art(config, prompt="slow", save_path="slow.png"))
                elapsed = time.monotonic() - started
                assert mock.submitted, "the prompt is submitted before the wall-clock deadline"
            assert elapsed < 6.0, f"queue timeout took too long: {elapsed:.2f}s"
            assert box["error"].details.get("prompt_id"), box["error"].details
            assert not (root / "slow.png").exists()


def test_comfy_unreachable() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        port = _closed_port()
        with temporary_env(
            COMFY_URL=f"http://127.0.0.1:{port}",
            WORKFLOW_PATH=str(WORKFLOW_PATH),
            ASSET_ROOT=tmp,
            COMFY_TIMEOUT_SECONDS="3",
            COMFY_POLL_INTERVAL="0.05",
            COMFY_OUTPUT_PREFIX="tests",
            COMFY_CONFIG="",
        ):
            config = load_config()
            with assert_raises(ComfyUnreachable) as box:
                asyncio.run(generate_game_art(config, prompt="offline", save_path="offline.png"))
        assert "Cannot reach ComfyUI" in box["error"].message
        assert box["error"].kind == "ComfyUnreachable"


def test_missing_models_detected() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with MockComfy(WORKFLOW_PATH, hide_models=True) as mock:
            with backend_env(mock, root):
                config = load_config()
                with assert_raises(MissingModels) as box:
                    asyncio.run(generate_game_art(config, prompt="missing", save_path="missing.png"))
            assert mock.submitted == [], "a workflow with missing models must not be submitted"
        missing_files = {item["file"] for item in box["error"].details["missing"]}
        assert "krea2_turbo_nvfp4.safetensors" in missing_files, missing_files
        assert "qwen_image_vae.safetensors" in missing_files, missing_files
        assert not (root / "missing.png").exists()


# -- health / listing / config ---------------------------------------------


def test_health_reports_healthy_backend() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        with MockComfy(WORKFLOW_PATH, queue_pending=2) as mock:
            with backend_env(mock, Path(tmp)):
                report = asyncio.run(health(load_config()))
    assert report["status"] == "ok", json.dumps(report, indent=2)
    assert report["ok"] is True
    assert report["comfyui_version"] == "0.3.40-mock"
    assert report["queue"] == {"running": 0, "pending": 2}
    names = {check["name"] for check in report["checks"]}
    assert {"config", "workflow", "comfyui", "queue", "models"} <= names, names
    assert report["models"]["status"] == "ok"
    assert report["workflow"]["valid"] is True

    parameters = report["workflow"]["parameters"]
    assert parameters["prompt_node"] == "300"
    assert parameters["prompt_mode"] == "concat"
    assert parameters["size_node"] == "8"
    assert parameters["seed_node"] == "7"
    assert parameters["seed_key"] == "noise_seed"
    assert parameters["save_node"] == "71"


def test_health_reports_unreachable_backend() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        port = _closed_port()
        with temporary_env(
            COMFY_URL=f"http://127.0.0.1:{port}",
            WORKFLOW_PATH=str(WORKFLOW_PATH),
            ASSET_ROOT=tmp,
            COMFY_TIMEOUT_SECONDS="2",
            COMFY_POLL_INTERVAL="0.05",
            COMFY_CONFIG="",
        ):
            report = asyncio.run(health(load_config()))
    assert report["ok"] is False
    assert report["status"] == "error"
    assert report["hints"], "unreachable backend should produce actionable hints"
    checks = {check["name"]: check for check in report["checks"]}
    assert checks["comfyui"]["ok"] is False


def test_health_reports_missing_models() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        with MockComfy(WORKFLOW_PATH, hide_models=True) as mock:
            with backend_env(mock, Path(tmp)):
                report = asyncio.run(health(load_config()))
    checks = {check["name"]: check for check in report["checks"]}
    assert checks["models"]["ok"] is False, checks["models"]
    assert report["ok"] is False
    assert report["status"] == "degraded"
    assert report["models"]["missing"]


def test_list_workflows_reports_editable_parameters() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        with MockComfy(WORKFLOW_PATH) as mock:
            with backend_env(mock, Path(tmp)):
                result = list_workflows(load_config())
    assert result["status"] == "ok", result
    assert result["count"] >= 1
    entry = next(item for item in result["workflows"] if item["name"] == "krea2_turbo.json")
    assert entry["valid"] is True, entry
    parameters = entry["parameters"]
    assert parameters["prompt_node"] == "300"
    assert parameters["seed_node"] == "7" and parameters["seed_key"] == "noise_seed"
    assert parameters["size_node"] == "8"
    assert parameters["save_node"] == "71"
    assert entry["active"] is True


def test_config_file_supplies_defaults_and_env_overrides() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        config_path = root / "comfy.json"
        config_path.write_text(
            json.dumps(
                {
                    "comfy_url": "http://127.0.0.1:1",
                    "workflow_path": str(WORKFLOW_PATH),
                    "asset_root": "assets",
                    "timeout_seconds": 5,
                    "poll_interval": 0.1,
                    "output_prefix": "from-file",
                }
            ),
            encoding="utf-8",
        )
        with temporary_env(
            COMFY_CONFIG=str(config_path),
            COMFY_URL="",
            ASSET_ROOT="",
            COMFY_OUTPUT_PREFIX="from-env",
            WORKFLOW_PATH=None,
            COMFY_TIMEOUT_SECONDS=None,
            COMFY_POLL_INTERVAL=None,
        ):
            config = load_config()
    assert config.comfy_url == "http://127.0.0.1:1"
    assert config.workflow_path == WORKFLOW_PATH
    assert config.asset_root == (root / "assets").resolve()
    assert config.output_prefix == "from-env", "env vars must override the config file"
    assert config.timeout_seconds == 5.0
    assert config.poll_interval == 0.1
    assert config.config_file == config_path.resolve()


# -- tool layer -------------------------------------------------------------


def test_tool_layer_returns_json_not_tracebacks() -> None:
    server = importlib.import_module("comfy_mcp.server")
    tool = getattr(server, "generate_game_art")
    assert asyncio.iscoroutinefunction(tool), "generate_game_art must stay async"

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with MockComfy(WORKFLOW_PATH) as mock:
            with backend_env(mock, root):
                ok_payload = json.loads(asyncio.run(tool(prompt="tool layer", save_path="tool/art.png", seed=7)))
                error_payload = json.loads(asyncio.run(tool(prompt="tool layer", save_path="../nope.png")))
            health_payload = json.loads(asyncio.run(server.comfy_health()))
            workflows_payload = json.loads(asyncio.run(server.list_workflows()))

        assert ok_payload["status"] == "ok", ok_payload
        assert (root / "tool" / "art.png").is_file()
        assert error_payload["status"] == "error"
        assert error_payload["error"]["type"] == "InvalidSavePath"
        assert "hint" in error_payload["error"]
        assert "traceback" not in json.dumps(error_payload).lower()
        assert health_payload["status"] == "ok"
        assert workflows_payload["status"] == "ok"


def test_generate_image_alias_matches_generate_game_art() -> None:
    server = importlib.import_module("comfy_mcp.server")
    alias = getattr(server, "generate_image")
    assert asyncio.iscoroutinefunction(alias), "generate_image must stay async"

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with MockComfy(WORKFLOW_PATH) as mock:
            with backend_env(mock, root):
                payload = json.loads(
                    asyncio.run(alias(prompt="alias tool", save_path="alias/art.png", seed=3))
                )

        assert payload["status"] == "ok", payload
        assert payload["noise_seed"] == 3, payload
        assert (root / "alias" / "art.png").is_file()
        assert (root / "alias" / "art.json").is_file()


def test_comfy_workflow_env_alias_resolves_workflow() -> None:
    with temporary_env(
        WORKFLOW_PATH=None,
        COMFY_WORKFLOW=str(WORKFLOW_PATH),
        WORKFLOW_DIR=None,
        ASSET_ROOT=None,
        COMFY_CONFIG="",
    ):
        config = load_config()
    assert config.workflow_path == WORKFLOW_PATH


def test_bundled_workflow_wins_over_cwd_shadow() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        shadow = Path(tmp) / "workflow.json"
        shadow.write_text("{}", encoding="utf-8")
        with temporary_env(
            WORKFLOW_PATH=None,
            COMFY_WORKFLOW=None,
            WORKFLOW_DIR=None,
            ASSET_ROOT=None,
            COMFY_CONFIG="",
        ):
            config = load_config(cwd=Path(tmp))
    assert config.workflow_path == WORKFLOW_PATH, "packaged workflow must beat a cwd shadow"

def test_txt2img_defaults_to_square_canvas() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with MockComfy(WORKFLOW_PATH) as mock:
            with backend_env(mock, root):
                result = asyncio.run(
                    generate_game_art(load_config(), prompt="default canvas", save_path="default.png")
                )
        assert result["mode"] == "txt2img"
        assert (result["width"], result["height"]) == (1280, 1280), result
        assert result["size_source"] == "default", result["size_source"]
        posted = mock.submitted[0]["prompt"]
        assert posted["8"]["inputs"]["width"] == 1280 and posted["8"]["inputs"]["height"] == 1280

# -- generation modes (txt2img / img2img) -----------------------------------


def _write_init_image(root: Path, relative: str = "refs/base.png", size: int = 64) -> Path:
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(tiny_png(size, size))
    return target


def _load_image_nodes(workflow: dict[str, Any]) -> list[dict[str, Any]]:
    return [node for node in workflow.values() if node.get("class_type") == "LoadImage"]


def test_img2img_auto_mode_uploads_reference_and_switches_workflow() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_init_image(root, size=64)
        with MockComfy(WORKFLOW_PATH) as mock:
            with backend_env(mock, root):
                result = asyncio.run(
                    generate_game_art(
                        load_config(),
                        prompt="refine the lantern",
                        save_path="img2img/refined.png",
                        init_image="refs/base.png",
                        seed=11,
                        steps=10,
                    )
                )
        assert result["mode"] == "img2img", result
        assert result["workflow"] == "krea2_turbo_img2img.json", result
        assert result["width"] == 64 and result["height"] == 64, result
        assert result["size_source"] == "init_image"
        assert abs(result["strength"] - 0.55) < 1e-6, result["strength"]
        assert result["init_image"]["filename"] == "base.png", result["init_image"]
        assert mock.uploads, "the reference image must be uploaded to ComfyUI"
        assert mock.uploads[0]["filename"] == "base.png", mock.uploads

        posted = mock.submitted[0]["prompt"]
        loads = _load_image_nodes(posted)
        assert loads and loads[0]["inputs"]["image"] == "base.png", loads
        assert posted["7"]["inputs"]["latent_image"] == ["10", 0], posted["7"]["inputs"]
        assert posted["7"]["inputs"]["start_at_step"] == round(10 * (1 - 0.55))
        assert posted["9"]["inputs"]["width"] == 64 and posted["9"]["inputs"]["height"] == 64
        assert (root / "img2img" / "refined.png").is_file()
        sidecar = json.loads((root / "img2img" / "refined.json").read_text(encoding="utf-8"))
        assert sidecar["mode"] == "img2img"
        assert sidecar["strength"] == result["strength"]
        assert sidecar["uploaded_reference"] == "base.png"


def test_img2img_accepts_data_url_and_custom_strength() -> None:
    data_url = "data:image/png;base64," + base64.b64encode(tiny_png(96, 96)).decode("ascii")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with MockComfy(WORKFLOW_PATH) as mock:
            with backend_env(mock, root):
                result = asyncio.run(
                    generate_game_art(
                        load_config(),
                        prompt="data url reference",
                        save_path="img2img/data-url.png",
                        mode="img2img",
                        init_image=data_url,
                        strength=0.8,
                        steps=5,
                    )
                )
        assert result["mode"] == "img2img", result
        assert result["width"] == 96 and result["height"] == 96, result
        assert abs(result["strength"] - 0.8) < 1e-6
        posted = mock.submitted[0]["prompt"]
        assert posted["7"]["inputs"]["start_at_step"] == round(5 * (1 - 0.8))
        assert mock.uploads and mock.uploads[0]["filename"].startswith("data-url")


def test_img2img_requires_init_image() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        with MockComfy(WORKFLOW_PATH) as mock:
            with backend_env(mock, Path(tmp)):
                with assert_raises(InvalidArgument) as box:
                    asyncio.run(
                        generate_game_art(
                            load_config(),
                            prompt="no reference",
                            save_path="x.png",
                            mode="img2img",
                        )
                    )
            assert mock.submitted == [], "no workflow should be submitted"
        assert "init_image" in box["error"].message


def test_txt2img_rejects_init_image() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_init_image(root)
        with MockComfy(WORKFLOW_PATH) as mock:
            with backend_env(mock, root):
                with assert_raises(InvalidArgument):
                    asyncio.run(
                        generate_game_art(
                            load_config(),
                            prompt="contradiction",
                            save_path="x.png",
                            mode="txt2img",
                            init_image="refs/base.png",
                        )
                    )
            assert mock.submitted == []


def test_strength_validation() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_init_image(root)
        with MockComfy(WORKFLOW_PATH) as mock:
            with backend_env(mock, root):
                for bad in (1.5, 0.0, -0.2, "abc"):
                    with assert_raises(InvalidArgument):
                        asyncio.run(
                            generate_game_art(
                                load_config(),
                                prompt="strength",
                                save_path="x.png",
                                mode="img2img",
                                init_image="refs/base.png",
                                strength=bad,
                            )
                        )
                with assert_raises(InvalidArgument):
                    asyncio.run(
                        generate_game_art(
                            load_config(),
                            prompt="strength on txt2img",
                            save_path="x.png",
                            strength=0.5,
                        )
                    )
            assert mock.submitted == []


def test_invalid_init_image_inputs() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with MockComfy(WORKFLOW_PATH) as mock:
            with backend_env(mock, root):
                for bad in ("data:text/plain;base64,aGVsbG8=", "refs/missing.png", "data:image/png;base64,!!!notb64"):
                    with assert_raises(InvalidImage):
                        asyncio.run(
                            generate_game_art(
                                load_config(),
                                prompt="bad reference",
                                save_path="x.png",
                                mode="img2img",
                                init_image=bad,
                            )
                        )
            assert mock.submitted == []


def test_img2img_missing_workflow_reports_configured_path() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_init_image(root)
        missing = root / "nope" / "img2img.json"
        with MockComfy(WORKFLOW_PATH) as mock:
            with backend_env(mock, root):
                with temporary_env(WORKFLOW_IMG2IMG=str(missing)):
                    with assert_raises(WorkflowInvalid) as box:
                        asyncio.run(
                            generate_game_art(
                                load_config(),
                                prompt="missing workflow",
                                save_path="x.png",
                                mode="img2img",
                                init_image="refs/base.png",
                            )
                        )
            assert mock.submitted == []
        assert box["error"].details["path"] == str(missing)
        assert "WORKFLOW_IMG2IMG" in box["error"].hint


def test_upload_failure_is_reported_as_server_error() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_init_image(root)
        with MockComfy(WORKFLOW_PATH) as mock:
            mock.upload_status = 500
            with backend_env(mock, root):
                with assert_raises(ComfyServerError) as box:
                    asyncio.run(
                        generate_game_art(
                            load_config(),
                            prompt="upload fails",
                            save_path="x.png",
                            mode="img2img",
                            init_image="refs/base.png",
                        )
                    )
        assert "upload/image" in box["error"].message
        assert mock.submitted == []


def test_health_reports_both_modes() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        with MockComfy(WORKFLOW_PATH) as mock:
            with backend_env(mock, Path(tmp)):
                report = asyncio.run(health(load_config()))
    assert report["status"] == "ok", json.dumps(report, indent=2)[:2000]
    modes = report["modes"]
    assert set(modes) == {"txt2img", "img2img"}, modes
    assert modes["txt2img"]["valid"] is True
    assert modes["img2img"]["valid"] is True
    assert modes["img2img"]["parameters"]["init_image_node"] == "8"
    assert modes["img2img"]["parameters"]["strength_mode"] == "start_at_step"
    names = {check["name"] for check in report["checks"]}
    assert "workflow:img2img" in names, names


def test_list_workflows_binds_workflows_to_modes() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        with temporary_env(
            COMFY_CONFIG="",
            ASSET_ROOT=tmp,
            WORKFLOW_PATH=str(WORKFLOW_PATH),
            WORKFLOW_DIR=str(WORKFLOW_PATH.parent),
            WORKFLOW_IMG2IMG=str(IMG2IMG_WORKFLOW_PATH),
        ):
            result = list_workflows(load_config())
    by_name = {item["name"]: item for item in result["workflows"]}
    assert by_name["krea2_turbo.json"]["mode"] == "txt2img"
    assert by_name["krea2_turbo_img2img.json"]["mode"] == "img2img"
    assert by_name["krea2_turbo.json"]["supports"]["img2img"] is False
    assert by_name["krea2_turbo_img2img.json"]["supports"]["img2img"] is True
    assert by_name["krea2_turbo_img2img.json"]["supports"]["txt2img"] is False
    assert result["modes"]["img2img"] == str(IMG2IMG_WORKFLOW_PATH)


def test_list_modes_reports_capabilities() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        with temporary_env(
            COMFY_CONFIG="",
            ASSET_ROOT=tmp,
            WORKFLOW_PATH=str(WORKFLOW_PATH),
            WORKFLOW_IMG2IMG=str(IMG2IMG_WORKFLOW_PATH),
        ):
            result = list_modes(load_config())
    assert result["status"] == "ok", result
    modes = {item["mode"]: item for item in result["modes"]}
    assert set(modes) == {"txt2img", "img2img"}
    assert modes["img2img"]["requires_init_image"] is True
    assert result["strength"]["default"] == 0.55
    assert result["init_image"]["max_bytes"] == 20 * 1024 * 1024
    assert len(result["init_image"]["forms"]) >= 3


def test_tool_layer_supports_mode_and_inline_image() -> None:
    server = importlib.import_module("comfy_mcp.server")
    tool = getattr(server, "generate_game_art")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_init_image(root, size=64)
        with MockComfy(WORKFLOW_PATH) as mock:
            with backend_env(mock, root):
                payload = json.loads(
                    asyncio.run(
                        tool(
                            prompt="tool img2img",
                            save_path="tool/refined.png",
                            init_image="refs/base.png",
                            include_image=True,
                            seed=5,
                        )
                    )
                )
        assert payload["status"] == "ok", payload
        assert payload["mode"] == "img2img"
        assert payload["image_data_uri"].startswith("data:image/png;base64,")
        assert payload["image_base64_bytes"] > 0
        assert (root / "tool" / "refined.png").is_file()
        listed = json.loads(asyncio.run(server.list_modes()))
        assert listed["status"] == "ok" and len(listed["modes"]) == 2