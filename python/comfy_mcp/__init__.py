"""Reusable FastMCP stdio server that turns a local ComfyUI workflow into a game-art tool."""

__version__ = "0.2.0"
__server_name__ = "comfyui-krea-mcp"

from .config import Config, load_config
from .core import generate_game_art, health, list_modes, list_workflows
from .errors import (
    ComfyMCPError,
    ComfyServerError,
    ComfyUnreachable,
    ConfigError,
    InvalidArgument,
    InvalidImage,
    InvalidSavePath,
    MissingModels,
    QueueTimeout,
    WorkflowInvalid,
)

__all__ = [
    "__version__",
    "__server_name__",
    "Config",
    "load_config",
    "generate_game_art",
    "health",
    "list_modes",
    "list_workflows",
    "ComfyMCPError",
    "ComfyServerError",
    "ComfyUnreachable",
    "ConfigError",
    "InvalidArgument",
    "InvalidImage",
    "InvalidSavePath",
    "MissingModels",
    "QueueTimeout",
    "WorkflowInvalid",
]
