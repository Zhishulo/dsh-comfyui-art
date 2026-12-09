"""Initial-image loading and inspection for image-to-image generation.

Four input forms are supported, all normalised to raw bytes + a filename before
they are uploaded to ComfyUI's /upload/image endpoint:

1. a data URL ('data:image/png;base64,...') - handy for remote MCP clients,
2. an absolute local path ('C:\\art\\base.png' or '/mnt/art/base.png'),
3. a path relative to ASSET_ROOT ('refs/base.png'),
4. an http(s) URL (downloaded with a hard size cap).

Only real raster images are accepted: the magic bytes are sniffed and the pixel
size is decoded from the header so the caller can default the canvas to the
reference image's size.
"""

from __future__ import annotations

import base64
import binascii
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from .errors import InvalidImage

MAX_INIT_IMAGE_BYTES = 20 * 1024 * 1024
FETCH_TIMEOUT_SECONDS = 20.0

_DATA_URL_RE = re.compile(
    r"^data:(?P<mime>[\w.+-]+/[\w.+-]+)?(?P<params>(?:;[^,]*)?),(?P<payload>.*)$",
    re.S,
)

_MIME_BY_EXT = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
}

_EXT_BY_MIME = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/bmp": ".bmp",
}


@dataclass(frozen=True)
class InitImage:
    """A validated reference image ready to upload to ComfyUI."""

    data: bytes
    mime_type: str
    filename: str
    source: str
    width: int | None = None
    height: int | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "filename": self.filename,
            "mime_type": self.mime_type,
            "bytes": len(self.data),
            "width": self.width,
            "height": self.height,
        }


def sniff_image_mime(data: bytes) -> str | None:
    """Return the image MIME type from magic bytes, or None when unrecognised."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[:2] == b"BM":
        return "image/bmp"
    return None


def image_dimensions(data: bytes) -> tuple[int, int] | None:
    """Best-effort pixel size from the container header (None if unparseable)."""
    mime = sniff_image_mime(data)
    try:
        if mime == "image/png":
            if len(data) >= 24 and data[12:16] == b"IHDR":
                return (
                    int.from_bytes(data[16:20], "big"),
                    int.from_bytes(data[20:24], "big"),
                )
            return None
        if mime == "image/gif":
            if len(data) >= 10:
                return (
                    int.from_bytes(data[6:8], "little"),
                    int.from_bytes(data[8:10], "little"),
                )
            return None
        if mime == "image/jpeg":
            return _jpeg_dimensions(data)
        if mime == "image/webp":
            return _webp_dimensions(data)
    except (IndexError, ValueError):
        return None
    return None


def _jpeg_dimensions(data: bytes) -> tuple[int, int] | None:
    index = 2
    length = len(data)
    while index + 9 < length:
        if data[index] != 0xFF:
            index += 1
            continue
        marker = data[index + 1]
        index += 2
        if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            continue
        if index + 2 > length:
            return None
        segment_length = int.from_bytes(data[index : index + 2], "big")
        if segment_length < 2:
            return None
        # SOF0..SOF3, SOF5..SOF7, SOF9..SOF11, SOF13..SOF15 carry the frame size
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            if index + 7 > length:
                return None
            height = int.from_bytes(data[index + 3 : index + 5], "big")
            width = int.from_bytes(data[index + 5 : index + 7], "big")
            return (width, height)
        index += segment_length
    return None


def _webp_dimensions(data: bytes) -> tuple[int, int] | None:
    if len(data) < 30:
        return None
    chunk = data[12:16]
    if chunk == b"VP8X":
        width = int.from_bytes(data[24:27], "little") + 1
        height = int.from_bytes(data[27:30], "little") + 1
        return (width, height)
    if chunk == b"VP8L" and data[20] == 0x2F:
        bits = int.from_bytes(data[21:25], "little")
        width = (bits & 0x3FFF) + 1
        height = ((bits >> 14) & 0x3FFF) + 1
        return (width, height)
    if chunk == b"VP8 " and data[23:26] == b"\x9d\x01\x2a":
        width = int.from_bytes(data[26:28], "little") & 0x3FFF
        height = int.from_bytes(data[28:30], "little") & 0x3FFF
        return (width, height)
    return None


def _safe_filename(raw: str, mime_type: str, fallback: str) -> str:
    stem = Path(str(raw)).name if raw else ""
    stem = "".join(ch if (ch.isalnum() or ch in "-_.") else "-" for ch in stem)
    stem = stem.strip(".-")
    if not stem:
        stem = fallback
    if not Path(stem).suffix:
        stem += _EXT_BY_MIME.get(mime_type, ".png")
    return stem[-120:]


def _decode_data_url(source: str) -> tuple[bytes, str | None]:
    match = _DATA_URL_RE.match(source)
    if match is None:
        raise InvalidImage(
            "init_image looks like a data URL but could not be parsed.",
            hint="Use the form data:image/png;base64,<payload>.",
        )
    mime = (match.group("mime") or "").strip().lower() or None
    params = (match.group("params") or "").lower()
    payload = match.group("payload") or ""
    try:
        if "base64" in params:
            data = base64.b64decode(payload, validate=True)
        else:
            from urllib.parse import unquote_to_bytes

            data = unquote_to_bytes(payload)
    except (binascii.Error, ValueError) as exc:
        raise InvalidImage(
            f"init_image data URL payload is not valid base64/percent-encoding: {exc}",
            hint="Re-encode the image and pass the full data:...;base64,... string.",
        ) from exc
    return data, mime


def _guess_path(source: str, asset_root: Path) -> Path:
    candidate = Path(source).expanduser()
    if candidate.is_absolute() or candidate.drive:
        return candidate
    return Path(asset_root).expanduser() / candidate


def _finalise(
    data: bytes,
    *,
    mime_hint: str | None,
    filename_hint: str,
    source: str,
) -> InitImage:
    if not data:
        raise InvalidImage("init_image is empty.", details={"source": source[:120]})
    if len(data) > MAX_INIT_IMAGE_BYTES:
        raise InvalidImage(
            f"init_image is {len(data)} bytes, above the {MAX_INIT_IMAGE_BYTES} byte limit.",
            hint="Downscale the reference image before passing it in.",
        )
    mime = sniff_image_mime(data)
    if mime is None:
        raise InvalidImage(
            "init_image is not a supported raster image (PNG/JPEG/WEBP/GIF/BMP).",
            hint="Pass a PNG or JPEG file, or a data URL of one.",
            details={"source": source[:120], "declared_mime": mime_hint},
        )
    width, height = image_dimensions(data)
    filename = _safe_filename(filename_hint, mime, "reference")
    return InitImage(
        data=data,
        mime_type=mime,
        filename=filename,
        source=source[:200],
        width=width,
        height=height,
    )


async def load_init_image(source: str, asset_root: Path) -> InitImage:
    """Resolve, validate and (for URLs) download one reference image."""
    raw = str(source or "").strip()
    if not raw:
        raise InvalidImage("init_image must not be empty when mode='img2img'.")

    if raw[:5].lower() == "data:":
        data, mime = _decode_data_url(raw)
        return _finalise(data, mime_hint=mime, filename_hint="data-url", source="<data-url>")

    if raw[:7].lower() in ("http://", "https://"):
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(FETCH_TIMEOUT_SECONDS, connect=10.0),
                follow_redirects=True,
                trust_env=False,
            ) as client:
                response = await client.get(raw)
        except httpx.HTTPError as exc:
            raise InvalidImage(
                f"Could not download init_image ({type(exc).__name__}: {exc}).",
                hint="Check the URL is reachable from this machine, or pass a local path instead.",
                details={"source": raw[:200]},
            ) from exc
        if response.status_code >= 400:
            raise InvalidImage(
                f"Downloading init_image failed with HTTP {response.status_code}.",
                hint="Check the URL is reachable from this machine, or pass a local path instead.",
                details={"source": raw[:200], "status_code": response.status_code},
            )
        if len(response.content) > MAX_INIT_IMAGE_BYTES:
            raise InvalidImage(
                f"Downloaded init_image is {len(response.content)} bytes, "
                f"above the {MAX_INIT_IMAGE_BYTES} byte limit.",
                details={"source": raw[:200]},
            )
        filename_hint = Path(httpx.URL(raw).path).name or "download"
        return _finalise(
            response.content,
            mime_hint=response.headers.get("content-type"),
            filename_hint=filename_hint,
            source=raw,
        )

    path = _guess_path(raw, asset_root)
    if not path.is_file():
        raise InvalidImage(
            f"init_image file not found: {path}",
            hint="Pass an absolute path, a path relative to ASSET_ROOT, an http(s) URL or a data URL.",
            details={"source": raw[:200], "resolved": str(path)},
        )
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise InvalidImage(
            f"init_image file is not readable: {path} ({exc})",
            details={"source": raw[:200], "resolved": str(path)},
        ) from exc
    return _finalise(
        data,
        mime_hint=_MIME_BY_EXT.get(path.suffix.lower()),
        filename_hint=path.name,
        source=str(path),
    )
