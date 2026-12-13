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

from pg_qwenvl.client import Client, ClientError, HttpStatusError

from . import SCHEMA, state
from .manifest import MediaError, Request, load, media_root, snapshot

MODELS = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,159}")
LOOPBACK = {"localhost", "127.0.0.1", "::1"}
TRANSIENT_HTTP = {408, 425, 429, 500, 502, 503, 504}
MAX_RESPONSE_CHARS = 64_000


def _client(origin: str, model: str, timeout: float) -> Client:
    api_key = os.environ.get("PG_VL_BATCH_API_KEY", "")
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


def _attempt(row: Request, root_fd: int, origin: str, model: str, timeout: float):
    try:
        if row.media:
            with tempfile.TemporaryDirectory(prefix="pg-vl-batch-media-") as directory:
                media = snapshot(root_fd, row, Path(directory))
                response = _client(origin, model, timeout).complete(
                    prompt=row.prompt, media=media, max_tokens=row.max_tokens
                )
        else:
            response = _client(origin, model, timeout).complete(prompt=row.prompt, max_tokens=row.max_tokens)
    except MediaError as error:
        return None, _error(error.code)
    except HttpStatusError as error:
        return None, _error("http_error", error.status_code, error.status_code in TRANSIENT_HTTP)
    except ClientError as error:
        if isinstance(error.__cause__, (URLError, OSError, HTTPException)):
            return None, _error("transport_error", retryable=True)
        return None, _error("response_protocol_error")
    except RecursionError:
        return None, _error("response_protocol_error")
    except ValueError:
        return None, _error("media_invalid")
    except OSError:
        return None, _error("media_unavailable")
    return _result(response)


def _dispatch(
    db, rows: list[Request], root_fd: int, settings: dict, parallel: int, *, uncertain_attempt_limit: int,
) -> None:
    requests = {row.id: row for row in rows}
    maximum = settings["max_attempts"]
    pending = {}

    def record(future):
        ident, attempt = pending[future]
        result, error = future.result()
        retry = bool(error and error["retryable"] and attempt < maximum)
        state.settle(db, ident, attempt, result=result, error=error, retry=retry)
        del pending[future]

    with ThreadPoolExecutor(max_workers=parallel, thread_name_prefix="qwenvl-batch") as pool:
        try:
            while pending or state.has_work(db, uncertain_attempt_limit=uncertain_attempt_limit):
                free = parallel - len(pending)
                for row in state.available(db, free, uncertain_attempt_limit=uncertain_attempt_limit):
                    ident, attempt = row["id"], row["attempts"] + 1
                    state.reserve(db, ident, attempt, uncertain_attempt_limit=uncertain_attempt_limit)
                    future = pool.submit(
                        _attempt, requests[ident], root_fd, settings["base_url"],
                        settings["model"], settings["request_timeout"],
                    )
                    pending[future] = (ident, attempt)
                if pending:
                    completed, _ = wait(pending, timeout=0.20, return_when=FIRST_COMPLETED)
                    for future in completed:
                        record(future)
                elif state.has_work(db, uncertain_attempt_limit=uncertain_attempt_limit):
                    # Backoff deadlines are persisted, including across process restarts.
                    time.sleep(0.20)
        except KeyboardInterrupt:
            # First interrupt stops further dispatch and commits in-flight outcomes if reachable.
            # A process kill leaves only the unresolved reservations marked uncertain on resume.
            db.rollback()
            if pending:
                wait(pending)
                for future, (ident, attempt) in list(pending.items()):
                    # A signal after commit can leave a settled future in pending.
                    if state.attempt_is_running(db, ident, attempt):
                        record(future)
            raise


def run(
    *,
    manifest: Path,
    workdir: Path,
    root: Path | None,
    origin: str,
    model: str,
    request_timeout: float,
    parallel: int,
    max_attempts: int,
    retry_uncertain: bool,
    allow_remote: bool,
) -> dict:
    if not isinstance(model, str) or not MODELS.fullmatch(model):
        raise ValueError("model must be an exact served ID of 1–160 portable characters")
    if (
        not math.isfinite(request_timeout) or not 1 <= request_timeout <= 600
        or type(parallel) is not int or not 1 <= parallel <= 8
        or type(max_attempts) is not int or not 1 <= max_attempts <= 5
    ):
        raise ValueError("timeout 1–600, parallel 1–8 and attempts 1–5 are supported")
    client = _client(origin, model, request_timeout)
    endpoint = urlsplit(client.base_url)
    if endpoint.hostname not in LOOPBACK and not allow_remote:
        raise ValueError("non-loopback endpoints require explicit --allow-remote and HTTPS")
    rows, manifest_sha = load(manifest)
    rooted = media_root(root if root is not None else manifest.parent)
    settings = {
        "version": SCHEMA, "manifest_sha256": manifest_sha, "media_root": str(rooted), "model": model,
        "base_url": client.base_url, "request_timeout": request_timeout, "max_attempts": max_attempts,
    }
    # The opt-in only applies to reservations made by this run.
    uncertain_attempt_limit = max_attempts if retry_uncertain else 0
    with state.layout(workdir, write=True) as db:
        state.init(db, settings, rows)
        state.recover(db)
        if not state.has_work(db, uncertain_attempt_limit=uncertain_attempt_limit):
            return state.summary(db)
        # Opening the pinned media directory once keeps all requests inside this directory tree.
        root_fd = os.open(rooted, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            if model not in client.list_models():
                raise ClientError("selected model is absent from the configured origin")
            _dispatch(db, rows, root_fd, settings, parallel, uncertain_attempt_limit=uncertain_attempt_limit)
        finally:
            os.close(root_fd)
        return state.summary(db)
