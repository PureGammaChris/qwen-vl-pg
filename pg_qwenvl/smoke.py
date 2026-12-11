"""Small, deterministic images for visual service acceptance checks."""

from __future__ import annotations

import re
import struct
import tempfile
import zlib
from pathlib import Path

from .client import Client, ClientError, Media


def _png(rgb: tuple[int, int, int]) -> bytes:
    # Distinct solid colors avoid external datasets or font/codec dependencies.
    def chunk(name: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + name + payload + struct.pack(
            ">I", zlib.crc32(name + payload) & 0xFFFFFFFF
        )

    side = 128
    row = b"\x00" + bytes(rgb) * side
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(row * side))
        + chunk(b"IEND", b"")
    )


def _normalized(value: str) -> str:
    return " ".join(re.findall(r"[\w]+", value.casefold()))


def run(
    client: Client,
    *,
    video: Path | None = None,
    video_prompt: str | None = None,
    video_expected: str | None = None,
) -> dict:
    if any(x is not None for x in (video, video_prompt, video_expected)) and not (
        video is not None and video_prompt and video_expected and _normalized(video_expected)
    ):
        raise ValueError("video smoke requires --video, --video-prompt and --video-expected")
    if client.model not in client.list_models():
        raise ClientError("requested model is absent from the server model list")
    checks: list[dict] = []

    def case(name: str, prompt: str, expected: str, media: tuple[Media, ...] = ()) -> None:
        out = client.complete(prompt=prompt, media=media, max_tokens=32)
        checks.append({
            "name": name,
            "ok": _normalized(out["text"]) == _normalized(expected),
            "expected": expected,
            **out,
        })

    case("text", "Reply with the single English word READY and no other text.", "ready")
    with tempfile.TemporaryDirectory(prefix="pg-qwenvl-smoke-") as tmp:
        red = Media("image", Path(tmp) / "a.png")
        blue = Media("image", Path(tmp) / "b.png")
        red.path.write_bytes(_png((255, 0, 0)))
        blue.path.write_bytes(_png((0, 0, 255)))
        color = "What solid color is this image? Answer in one English word."
        case("image-red", color, "red", (red,))
        case("image-blue", color, "blue", (blue,))
        order = "List the solid colors of the two images in the given order. Reply with two English color words."
        case("multi-image", order, "blue red", (blue, red))
    if video is not None:
        case("video", str(video_prompt), str(video_expected), (Media("video", video),))
    return {"model": client.model, "checks": checks, "ok": all(check["ok"] for check in checks)}
