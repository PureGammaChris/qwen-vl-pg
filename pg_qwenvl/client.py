"""Local-media OpenAI-compatible client with bounded I/O."""

from __future__ import annotations

import base64
import json
import math
import os
import stat
import time
from collections import Counter
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from typing import Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from . import DEFAULT_BASE_URL, DEFAULT_MODEL

MIB = 1 << 20
MAX_IMAGES = 4
MAX_VIDEOS = 1
MAX_IMAGE_BYTES = 8 * MIB
MAX_VIDEO_BYTES = 20 * MIB
MAX_MEDIA_BYTES = 24 * MIB
MAX_RESPONSE_BYTES = 2 * MIB
MAX_PROMPT_CHARS = 32_768


class ClientError(RuntimeError):
    """The request failed to reach a usable model response."""


class HttpStatusError(ClientError):
    def __init__(self, status_code: int, route: str):
        self.status_code = status_code
        super().__init__(f"model API returned HTTP {status_code} at {route}")


class _NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class Media:
    kind: str
    path: Path


def _mime(kind: str, data: bytes) -> str:
    if kind == "image":
        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            return "image/png"
        if data.startswith(b"\xff\xd8\xff"):
            return "image/jpeg"
        if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            return "image/webp"
        raise ValueError("image must be PNG, JPEG or WebP")
    if kind == "video" and data[4:8] == b"ftyp":
        return "video/mp4"
    raise ValueError("video must be an MP4 file")


def _read_media(item: Media, budget: int) -> tuple[str, int]:
    path = Path(item.path)
    limit = min(budget, MAX_IMAGE_BYTES if item.kind == "image" else MAX_VIDEO_BYTES)
    if limit <= 0:
        raise ValueError("request media exceeds the total byte limit")
    if not path.is_file():
        raise ValueError(f"media must be a local, regular file: {path}")
    # Recheck the descriptor after opening and avoid blocking on a substituted FIFO.
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
            raise ValueError(f"media file is empty or exceeds the byte limit: {path}")
        data = stream.read(limit + 1)
    if not 0 < len(data) <= limit:
        raise ValueError(f"media file is empty or exceeds the byte limit: {path}")
    mime = _mime(item.kind, data)
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii"), len(data)


def _validated_url(base_url: str) -> str:
    parsed = urlsplit(base_url)
    try:
        port = parsed.port
    except ValueError as error:
        raise ValueError("invalid endpoint port") from error
    if (
        parsed.scheme not in {"http", "https"} or not parsed.hostname
        or parsed.username is not None or parsed.password is not None
        or parsed.query or parsed.fragment or port == 0
        or not parsed.path.rstrip("/").endswith("/v1")
    ):
        raise ValueError("base URL must be HTTP(S) and end in /v1")
    if parsed.scheme == "http" and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("remote endpoints require HTTPS")
    return base_url.rstrip("/")


class Client:
    def __init__(
        self,
        *,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        timeout: float = 90.0,
        api_key: str | None = None,
        require_reported_model: bool = False,
    ):
        self.base_url = _validated_url(base_url)
        if not isinstance(model, str) or not model.strip() or len(model) > 256:
            raise ValueError("model must be a nonempty name of at most 256 characters")
        if not math.isfinite(timeout) or not 0 < timeout <= 900:
            raise ValueError("timeout must be between 0 and 900 seconds")
        self.model = model
        self.require_reported_model = require_reported_model
        self.timeout = timeout
        self.api_key = os.getenv("OPENAI_API_KEY") if api_key is None else api_key
        loopback = urlsplit(self.base_url).hostname in {"localhost", "127.0.0.1", "::1"}
        self.opener = build_opener(_NoRedirects(), *([ProxyHandler({})] if loopback else []))

    def list_models(self) -> list[str]:
        payload = self._request("/models")
        data = payload.get("data")
        if not isinstance(data, list) or any(
            not isinstance(entry, dict) or not isinstance(entry.get("id"), str)
            for entry in data
        ):
            raise ClientError("model list is missing valid model IDs")
        return [entry["id"] for entry in data]

    def complete(
        self,
        *,
        prompt: str,
        media: Sequence[Media] = (),
        max_tokens: int = 256,
    ) -> dict:
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT_CHARS:
            raise ValueError(f"prompt must contain 1 to {MAX_PROMPT_CHARS} characters")
        if type(max_tokens) is not int or not 1 <= max_tokens <= 4096:
            raise ValueError("max_tokens must be an integer from 1 to 4096")
        kinds = Counter(item.kind for item in media)
        if set(kinds) - {"image", "video"} or kinds["image"] > MAX_IMAGES or kinds["video"] > MAX_VIDEOS:
            raise ValueError(f"at most {MAX_IMAGES} images and {MAX_VIDEOS} video are allowed")
        content = [{"type": "text", "text": prompt}]
        remaining = MAX_MEDIA_BYTES
        for item in media:
            url, size = _read_media(item, remaining)
            remaining -= size
            key = f"{item.kind}_url"
            content.append({"type": key, key: {"url": url}})
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": False,
        }
        start = time.perf_counter()
        payload = self._request("/chat/completions", body)
        took = (time.perf_counter() - start) * 1000
        try:
            choice = payload["choices"][0]
            output = choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise ClientError("chat response is missing message content") from error
        if not isinstance(output, str) or not output.strip():
            raise ClientError("model returned no text")
        usage = payload.get("usage")
        response_model = payload.get("model")
        if self.require_reported_model and response_model != self.model:
            raise ClientError("chat response does not report the requested model ID")
        return {
            "text": output,
            "model": response_model if isinstance(response_model, str) else self.model,
            "latency_ms": round(took, 3),
            "usage": usage if isinstance(usage, dict) else {},
            "finish_reason": choice.get("finish_reason"),
        }

    def _request(self, route: str, body: dict | None = None) -> dict:
        headers = {"Accept": "application/json"}
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(self.base_url + route, data=data, headers=headers)
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                expected = response.length
                if expected is not None and expected > MAX_RESPONSE_BYTES:
                    raise ClientError("model API response exceeds the byte limit")
                raw = response.read(MAX_RESPONSE_BYTES + 1)
                # A bounded HTTPResponse.read can return a short body without raising IncompleteRead.
                if expected is not None and len(raw) < expected:
                    raise HTTPException("incomplete model API response")
        except HTTPError as error:
            error.close()
            raise HttpStatusError(error.code, route) from error
        except (URLError, OSError, HTTPException) as error:
            raise ClientError(f"could not complete model API request at {route}") from error
        if len(raw) > MAX_RESPONSE_BYTES:
            raise ClientError("model API response exceeds the byte limit")
        try:
            obj = json.loads(raw)
        except (ValueError, UnicodeError) as error:
            raise ClientError("model API returned invalid JSON") from error
        if not isinstance(obj, dict):
            raise ClientError("model API returned an unexpected JSON value")
        return obj
