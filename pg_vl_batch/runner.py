"""Bounded HTTP dispatch with durable attempt reservations and resume."""

from __future__ import annotations

import math
import os
import re
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from http.client import HTTPException
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit

from pg_qwenvl import DEFAULT_BASE_URL, DEFAULT_MODEL, deepseek
from pg_qwenvl.client import Client, ClientError, HttpStatusError

from . import SCHEMA, state
from .manifest import MediaError, Request, load, media_root, snapshot

MODELS = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,159}")
LOOPBACK = {"localhost", "127.0.0.1", "::1"}
TRANSIENT_HTTP = {408, 425, 429, 500, 502, 503, 504}
MAX_RESPONSE_CHARS = 64_000
FLASH_PROFILE = "deepseek-1214"
FLASH_ORIGIN = "http://127.0.0.1:8001/v1"


def _client(origin: str, model: str, timeout: float, profile: str) -> Client:
    # Never forward the default batch credential to the second local service.
    api_key = "" if profile == FLASH_PROFILE else os.environ.get("PG_VL_BATCH_API_KEY", "")
    if len(api_key) > 4096 or any(not 33 <= ord(char) <= 126 for char in api_key):
        raise ValueError("PG_VL_BATCH_API_KEY must contain only visible ASCII and no whitespace")
    return Client(
        base_url=origin, model=model, timeout=timeout, api_key=api_key, require_reported_model=True,
    )


def _error(code: str, http_status: int | None = None, retryable: bool = False) -> dict:
    return {"code": code, "http_status": http_status, "retryable": retryable}


def _result(response: dict) -> tuple[dict | None, dict | None]:
    reason = response["finish_reason"]
    if reason == "length":
        return None, _error("truncated_output")
    if reason != "stop":
        return None, _error("unexpected_finish_reason")
    text = response["text"]
    if len(text) > MAX_RESPONSE_CHARS:
        return None, _error("response_too_large")
    try:
        text.encode()
    except UnicodeError:
        return None, _error("response_protocol_error")
    usage = {
        key: count
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        if type(count := response["usage"].get(key)) is int and 0 <= count <= 2 ** 31 - 1
    }
    return {
        "text": text, "model": response["model"], "latency_ms": response["latency_ms"],
        "finish_reason": reason, "usage": usage,
    }, None


def _attempt(row: Request, root_fd: int, settings: dict):
    try:
        client = _client(settings["base_url"], settings["model"], settings["request_timeout"],
                         settings.get("profile", "default"))
        if row.media:
            with tempfile.TemporaryDirectory(prefix="pg-vl-batch-media-") as directory:
                media = snapshot(root_fd, row, Path(directory))
                response = client.complete(
                    prompt=row.prompt, media=media, max_tokens=row.max_tokens
                )
        else:
            response = client.complete(prompt=row.prompt, max_tokens=row.max_tokens)
    except MediaError as error:
        return None, _error(error.code)
    except HttpStatusError as error:
        return None, _error("http_error", error.status_code, error.status_code in TRANSIENT_HTTP)
    except ClientError as error:
        if isinstance(error.__cause__, (URLError, OSError)):
            return None, _error("transport_error", retryable=True)
        return None, _error("response_protocol_error")
    except HTTPException:
        return None, _error("transport_error", retryable=True)
    except RecursionError:
        return None, _error("response_protocol_error")
    except ValueError:
        return None, _error("media_invalid")
    except OSError:
        return None, _error("media_unavailable")
    return _result(response)


def _dispatch(db, rows: list[Request], root_fd: int, settings: dict, parallel: int) -> None:
    requests = {row.id: row for row in rows}
    maximum = settings["max_attempts"]
    pending = {}

    def record(future):
        ident, attempt = pending.pop(future)
        result, error = future.result()
        retry = bool(error and error["retryable"] and attempt < maximum)
        state.settle(db, ident, attempt, result=result, error=error, retry=retry)

    with ThreadPoolExecutor(max_workers=parallel, thread_name_prefix="qwenvl-batch") as pool:
        try:
            while pending or state.has_work(db):
                free = parallel - len(pending)
                for row in state.available(db, free):
                    ident, attempt = row["id"], row["attempts"] + 1
                    state.reserve(db, ident, attempt)
                    future = pool.submit(_attempt, requests[ident], root_fd, settings)
                    pending[future] = (ident, attempt)
                if pending:
                    completed, _ = wait(pending, timeout=0.20, return_when=FIRST_COMPLETED)
                    for future in completed:
                        record(future)
                elif state.has_work(db):
                    # Backoff deadlines are persisted, including across process restarts.
                    time.sleep(0.20)
        except KeyboardInterrupt:
            # First interrupt stops further dispatch and commits in-flight outcomes if reachable.
            # A process kill leaves only the unresolved reservations marked uncertain on resume.
            if pending:
                wait(pending)
                for future in list(pending):
                    record(future)
            raise


def run(
    *,
    manifest: Path,
    workdir: Path,
    root: Path | None,
    origin: str | None = None,
    model: str | None = None,
    profile: str = "default",
    record_timing: bool = False,
    request_timeout: float,
    parallel: int,
    max_attempts: int,
    retry_uncertain: bool,
    allow_remote: bool,
) -> dict:
    if profile == FLASH_PROFILE:
        origin = FLASH_ORIGIN if origin is None else origin
        if allow_remote or not re.fullmatch(r"http://127[.]0[.]0[.]1:[0-9]{1,5}/v1/?", origin):
            raise ValueError("deepseek-1214 requires http://127.0.0.1:PORT/v1 without --allow-remote")
        if model is not None and model != deepseek.WEIGHTS:
            raise ValueError(f"deepseek-1214 requires the exact served ID {deepseek.WEIGHTS}")
        model = deepseek.WEIGHTS
    elif profile == "default":
        origin = DEFAULT_BASE_URL if origin is None else origin
        model = DEFAULT_MODEL if model is None else model
    else:
        raise ValueError("unknown batch profile")
    if not isinstance(model, str) or not MODELS.fullmatch(model):
        raise ValueError("model must be an exact served ID of 1–160 portable characters")
    if (
        not math.isfinite(request_timeout) or not 1 <= request_timeout <= 600
        or type(parallel) is not int or not 1 <= parallel <= 8
        or type(max_attempts) is not int or not 1 <= max_attempts <= 5
    ):
        raise ValueError("timeout 1–600, parallel 1–8 and attempts 1–5 are supported")
    client = _client(origin, model, request_timeout, profile)
    endpoint = urlsplit(client.base_url)
    if endpoint.hostname not in LOOPBACK and not allow_remote:
        raise ValueError("non-loopback endpoints require explicit --allow-remote and HTTPS")
    rows, manifest_sha = load(manifest)
    rooted = media_root(root if root is not None else manifest.parent)
    settings = {
        "version": SCHEMA, "manifest_sha256": manifest_sha, "media_root": str(rooted), "model": model,
        "base_url": client.base_url, "request_timeout": request_timeout, "max_attempts": max_attempts,
    }
    if record_timing:
        settings["timed_parallel"] = parallel
    if profile == FLASH_PROFILE:
        for number, row in enumerate(rows, 1):
            if len(row.media) > 1 or any(asset.kind != "image" for asset in row.media):
                raise ValueError(f"manifest row {number}: deepseek-1214 accepts text or one still image")
        # Only new opt-in batches extend the identity. Older Qwen jobs still resume unchanged.
        settings.update(profile=profile, target_hf_revision=deepseek.REVISION)
    with state.layout(workdir, write=True) as db:
        state.init(db, settings, rows)
        state.recover(db, retry_uncertain=retry_uncertain, max_attempts=max_attempts)
        if not state.has_work(db):
            return state.summary(db)
        # Opening the pinned media directory once keeps all requests inside this directory tree.
        root_fd = os.open(rooted, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            if model not in client.list_models():
                raise ClientError("selected model is absent from the configured origin")
            _dispatch(db, rows, root_fd, settings, parallel)
        finally:
            os.close(root_fd)
        return state.summary(db)
