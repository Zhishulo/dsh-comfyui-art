"""CLI entry point for `python -m comfy_mcp`.

Usage:
    python -m comfy_mcp                 # serve MCP over stdio
    python -m comfy_mcp --self-check    # print health JSON and exit (no serving)
    python -m comfy_mcp --print-config  # print resolved configuration JSON and exit
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Sequence

from . import __version__
from .config import load_config
from .core import health
from .errors import ComfyMCPError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="comfy_mcp",
        description="ComfyUI Krea MCP server (stdio) - generate game art through a local ComfyUI workflow.",
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Print a health JSON report (ComfyUI, workflow, models) and exit without serving.",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Print the resolved configuration JSON and exit without serving.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"comfyui-krea-mcp {__version__}",
    )
    return parser


async def _self_check() -> int:
    try:
        config = load_config()
    except ComfyMCPError as exc:
        print(json.dumps(exc.to_dict(), ensure_ascii=False, indent=2))
        return 2
    report = await health(config)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report.get("ok") else 1


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.print_config:
        try:
            config = load_config()
        except ComfyMCPError as exc:
            print(json.dumps(exc.to_dict(), ensure_ascii=False, indent=2))
            return 2
        print(json.dumps(config.to_public_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.self_check:
        return asyncio.run(_self_check())

    from .server import mcp

    mcp.run(transport="stdio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
