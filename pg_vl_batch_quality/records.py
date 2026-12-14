"""Read exact batch-export bytes and bind every observation to its request."""

import hashlib
import json
import os
import re
import stat
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path

from pg_vl_batch.runner import MAX_RESPONSE_CHARS

_SHA = re.compile(r"[a-f0-9]{64}")
_CODE = re.compile(r"[a-z][a-z0-9_]{0,63}")
_EXPORT_KEYS = {
    "version", "id", "ordinal", "modalities", "status", "attempts", "model",
    "request_sha256", "manifest_sha256", "completed_at", "result", "error",
}
_RESULT_KEYS = {"text", "model", "latency_ms", "finish_reason", "usage"}
_ERROR_KEYS = {"code", "http_status", "retryable"}
_STATES = {"pending", "running", "retry", "succeeded", "failed", "uncertain"}
_MAX_LINE = 1 << 20
_MAX_TOTAL = 128 << 20


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def _invalid_json_number(_):
    raise ValueError("nonfinite JSON number")


def _parse_float(value):
    number = float(value)
    if not isfinite(number):
        raise ValueError("nonfinite JSON number")
    return number


def digest_object(value):
    canonical = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _short_text(value, maximum):
    if not isinstance(value, str) or len(value) > maximum or not value.strip():
        return False
    try:
        value.encode("utf-8")
    except UnicodeError:
        return False
    return True


def _finite_ms(value):
    # Reject telemetry far beyond a request deadline.
    return type(value) in (int, float) and 0 <= value <= 1e12 and isfinite(value)


def _utc_time(value):
    if not isinstance(value, str) or len(value) > 64 or "T" not in value:
        return False
    try:
        result = datetime.fromisoformat(value)
    except ValueError:
        return False
    return result.tzinfo is not None and result.utcoffset() == timezone.utc.utcoffset(result)


def _validate_payload(row):
    status = row["status"]
    if not isinstance(status, str) or status not in _STATES:
        raise ValueError("invalid lifecycle status")
    attempts = row["attempts"]
    if type(attempts) is not int or not 0 <= attempts <= 1_000_000:
        raise ValueError("invalid attempt count")
    if status != "pending" and attempts == 0:
        raise ValueError("started requests must record at least one attempt")
    completed_at = row["completed_at"]
    if completed_at is not None and not _utc_time(completed_at):
        raise ValueError("completed_at must be an ISO 8601 UTC timestamp")
    if (completed_at is not None) != (status in ("succeeded", "failed", "uncertain")):
        raise ValueError("completion timestamp does not match the lifecycle status")
    result = row["result"]
    error = row["error"]
    if status == "succeeded":
        if not isinstance(result, dict) or set(result) != _RESULT_KEYS or error is not None:
            raise ValueError("successful records require only the expected result payload")
        if result["model"] != row["model"] or not _short_text(result["text"], MAX_RESPONSE_CHARS):
            raise ValueError("successful response has an invalid model ID or text")
        if not _finite_ms(result["latency_ms"]) or not isinstance(result["usage"], dict):
            raise ValueError("invalid response telemetry")
        if result["finish_reason"] is not None and not _short_text(result["finish_reason"], 64):
            raise ValueError("invalid finish reason")
    elif result is not None:
        raise ValueError("only successful records may contain a result")
    if error is not None:
        if status not in ("failed", "uncertain", "retry"):
            raise ValueError("only error outcomes may carry an error payload")
        if not isinstance(error, dict) or set(error) != _ERROR_KEYS:
            raise ValueError("invalid error payload")
        code = error["code"]
        if not isinstance(code, str) or not _CODE.fullmatch(code) or type(error["retryable"]) is not bool:
            raise ValueError("invalid redacted error code or retryability")
        http_status = error["http_status"]
        if http_status is not None and (type(http_status) is not int or not 100 <= http_status <= 599):
            raise ValueError("invalid HTTP status")
    elif status in ("failed", "uncertain", "retry"):
        raise ValueError("failed, uncertain, and retry records must include an error")


def _validated_timing(row):
    timing = row["timing"]
    if not isinstance(timing, dict) or set(timing) != {"started_at", "interrupted", "policy"}:
        raise ValueError("invalid timing fields")
    policy = timing["policy"]
    if (not isinstance(policy, dict) or set(policy) != {"parallel", "max_attempts", "request_timeout"}
            or type(policy["parallel"]) is not int or not 1 <= policy["parallel"] <= 8
            or type(policy["max_attempts"]) is not int or not 1 <= policy["max_attempts"] <= 5
            or row["attempts"] > policy["max_attempts"]
            or type(policy["request_timeout"]) not in (int, float)
            or not 1 <= policy["request_timeout"] <= 600):
        raise ValueError("invalid timing policy")
    start = timing["started_at"]
    interrupted = timing["interrupted"]
    if ((row["attempts"] == 0) != (start is None) or (start is not None and not _utc_time(start))
            or type(interrupted) is not bool or (row["status"] == "uncertain" and not interrupted)
            or (row["status"] in ("pending", "retry") and row["attempts"] >= policy["max_attempts"])
            or (row["status"] == "pending" and row["attempts"] > 0 and not interrupted)
            or (interrupted and row["attempts"] < (1 if row["status"] in ("uncertain", "pending") else 2))):
        raise ValueError("timing differs from request lifecycle")
    if row["status"] in ("succeeded", "failed"):
        elapsed = datetime.fromisoformat(row["completed_at"]) - datetime.fromisoformat(start)
        ms = elapsed.total_seconds() * 1000
        if not _finite_ms(ms) or (row["result"] and ms + 1 < row["result"]["latency_ms"]):
            raise ValueError("inconsistent request wall time")
        row["elapsed_ms"] = round(ms, 3)
    return policy


def load_export(path, plan):
    """Validate each result against a precomputed runner manifest identity."""
    rows = {}
    digest = hashlib.sha256()
    read_bytes = 0
    model = None
    version = policy = None
    descriptor = os.open(Path(path), os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(descriptor, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("batch export must be a regular file")
        while raw := stream.readline(_MAX_LINE + 1):
            line_number = len(rows) + 1
            read_bytes += len(raw)
            if len(raw) > _MAX_LINE or read_bytes > _MAX_TOTAL:
                raise ValueError(f"batch export exceeds its size limit at line {line_number}")
            digest.update(raw)
            try:
                row = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs,
                                 parse_float=_parse_float, parse_constant=_invalid_json_number)
                if (not isinstance(row, dict) or type(row.get("version")) is not int
                        or row["version"] not in (1, 2) or version not in (None, row["version"])):
                    raise ValueError("expected a single batch export version (1 or 2)")
                version = row["version"]
                keys = _EXPORT_KEYS if version == 1 else _EXPORT_KEYS | {"timing"}
                if set(row) != keys:
                    raise ValueError("invalid batch export fields")
                ident = row["id"]
                if not isinstance(ident, str) or ident not in plan["requests"] or ident in rows:
                    raise ValueError("unknown or duplicate task ID")
                expected = plan["requests"][ident]
                if type(row["ordinal"]) is not int or (
                        row["ordinal"], row["modalities"]) != (expected["ordinal"], expected["modalities"]):
                    raise ValueError("request ordinal or modality differs from the plan")
                for observed, expected_digest in (
                    (row["request_sha256"], expected["request_sha256"]),
                    (row["manifest_sha256"], plan["manifest_sha256"]),
                ):
                    if not isinstance(observed, str) or not _SHA.fullmatch(observed) or observed != expected_digest:
                        raise ValueError("request or manifest identity differs from the plan")
                if not _short_text(row["model"], 256) or (model is not None and row["model"] != model):
                    raise ValueError("one batch export must describe one declared model")
                _validate_payload(row)
                if version == 2:
                    current = _validated_timing(row)
                    if policy is not None and current != policy:
                        raise ValueError("timing policy differs within the export")
                    policy = current
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"invalid batch export at line {line_number}: {exc}") from exc
            rows[ident] = row
            model = row["model"]
    source = {"sha256": digest.hexdigest(), "records": len(rows), "model": model}
    if version == 2:
        source["timing_policy"] = policy
    return rows, source
