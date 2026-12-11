"""Strict batch manifest parsing and verified snapshots of local media."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from pg_qwenvl.client import (
    MAX_IMAGE_BYTES, MAX_IMAGES, MAX_MEDIA_BYTES, MAX_PROMPT_CHARS,
    MAX_VIDEO_BYTES, MAX_VIDEOS, Media,
)

from . import SCHEMA

MAX_ROWS = 10_000
MAX_MANIFEST_BYTES = 32 * 1024 * 1024
MAX_LINE_BYTES = 192 * 1024
HASH = re.compile(r"[a-f0-9]{64}")
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


class MediaError(RuntimeError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def stable(value) -> bytes:
    return json.dumps(value, separators=(",", ":"), sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


def digest(value) -> str:
    return hashlib.sha256(stable(value)).hexdigest()


def _distinct_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _nonfinite(_constant):
    raise ValueError("non-finite JSON constant")


@dataclass(frozen=True)
class Asset:
    kind: str
    path: str
    sha256: str


@dataclass(frozen=True)
class Request:
    id: str
    prompt: str
    max_tokens: int
    media: tuple[Asset, ...]
    sha256: str

    @property
    def modalities(self) -> list[str]:
        return sorted({asset.kind for asset in self.media}) or ["text"]


def _posix_name(name):
    if not isinstance(name, str) or not name or len(name) > 1024:
        return False
    path = PurePosixPath(name)
    return (
        not path.is_absolute() and bool(path.parts) and ".." not in path.parts and path.as_posix() == name
        and "\\" not in name and ":" not in name and all(ord(char) >= 32 and ord(char) != 127 for char in name)
    )


def _parse(row) -> Request:
    if not isinstance(row, dict) or set(row) != {"version", "id", "prompt", "max_tokens", "media"}:
        raise ValueError("expected version, id, prompt, max_tokens and media")
    if type(row["version"]) is not int or row["version"] != SCHEMA:
        raise ValueError("version must equal 1")
    ident = row["id"]
    if not isinstance(ident, str) or not ID.fullmatch(ident):
        raise ValueError("id must be a 1–128 character portable identifier")
    prompt = row["prompt"]
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT_CHARS:
        raise ValueError("prompt must be nonempty and within the character limit")
    tokens = row["max_tokens"]
    if type(tokens) is not int or not 1 <= tokens <= 4096:
        raise ValueError("max_tokens must be an integer from 1 to 4096")
    aliases = row["media"]
    if not isinstance(aliases, list) or len(aliases) > MAX_IMAGES + MAX_VIDEOS:
        raise ValueError("media must be a bounded array")
    media = []
    for alias in aliases:
        if not isinstance(alias, dict) or set(alias) != {"kind", "path", "sha256"}:
            raise ValueError("media needs kind, path and sha256")
        kind, name, checksum = alias["kind"], alias["path"], alias["sha256"]
        if kind not in ("image", "video") or not _posix_name(name):
            raise ValueError("media needs image/video and a canonical relative POSIX path")
        if not isinstance(checksum, str) or not HASH.fullmatch(checksum):
            raise ValueError("media SHA-256 must be 64 lowercase hex characters")
        media.append(Asset(kind, name, checksum))
    if (sum(item.kind == "image" for item in media) > MAX_IMAGES
            or sum(item.kind == "video" for item in media) > MAX_VIDEOS):
        raise ValueError("maximum media count exceeded")
    return Request(ident, prompt, tokens, tuple(media), digest(row))


def load(path: Path) -> tuple[list[Request], str]:
    rows = []
    identities = set()
    used = 0
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("manifest must be a regular local file")
        if info.st_size > MAX_MANIFEST_BYTES:
            raise ValueError("manifest exceeds the byte limit")
        for number in range(1, MAX_ROWS + 2):
            raw = stream.readline(MAX_LINE_BYTES + 1)
            if not raw:
                break
            used += len(raw)
            if len(raw) > MAX_LINE_BYTES or used > MAX_MANIFEST_BYTES or number > MAX_ROWS:
                raise ValueError("manifest exceeds the line, byte or request count limit")
            try:
                data = json.loads(raw.decode("utf-8"), object_pairs_hook=_distinct_pairs, parse_constant=_nonfinite)
                item = _parse(data)
                if item.id in identities:
                    raise ValueError("duplicate request ID")
            except (ValueError, RecursionError) as error:
                raise ValueError(f"manifest row {number}: {error}") from error
            rows.append(item)
            identities.add(item.id)
    if not rows:
        raise ValueError("manifest is empty")
    return rows, digest({"version": SCHEMA, "ordered_request_sha256": [row.sha256 for row in rows]})


def media_root(path: Path) -> Path:
    root = path.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("media root must be a local directory")
    return root


def _media_fd(root_fd: int, relative: str) -> int:
    parts = PurePosixPath(relative).parts
    current = os.dup(root_fd)
    try:
        for part in parts[:-1]:
            next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=current)
            os.close(current)
            current = next_fd
        return os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=current)
    finally:
        os.close(current)


def _copy(asset: Asset, root_fd: int, destination: Path, limit: int) -> int:
    if limit <= 0:
        raise MediaError("media_too_large")
    try:
        fd = _media_fd(root_fd, asset.path)
        with os.fdopen(fd, "rb") as src, destination.open("xb") as out:
            info = os.fstat(src.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise MediaError("media_unavailable")
            if not 0 < info.st_size <= limit:
                raise MediaError("media_too_large" if info.st_size else "media_invalid")
            sha = hashlib.sha256()
            total = 0
            while block := src.read(min(limit - total + 1, 1024 * 1024)):
                total += len(block)
                if total > limit:
                    raise MediaError("media_too_large")
                out.write(block)
                sha.update(block)
            if not total:
                raise MediaError("media_invalid")
            if sha.hexdigest() != asset.sha256:
                raise MediaError("media_digest_mismatch")
            return total
    except OSError as error:
        raise MediaError("media_unavailable") from error


def snapshot(root_fd: int, request: Request, folder: Path) -> tuple[Media, ...]:
    outputs = []
    total = 0
    for index, asset in enumerate(request.media):
        path = folder / f"media-{index}"
        maximum = MAX_IMAGE_BYTES if asset.kind == "image" else MAX_VIDEO_BYTES
        total += _copy(asset, root_fd, path, min(maximum, MAX_MEDIA_BYTES - total))
        outputs.append(Media(asset.kind, path))
    return tuple(outputs)
