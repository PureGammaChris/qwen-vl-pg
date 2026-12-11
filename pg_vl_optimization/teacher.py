"""Collect a local teacher's image answers and curate complete training groups."""

import os
import re
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from pg_eval.verify import image_path
from pg_qwenvl.client import Client, ClientError, Media

from .data import (
    TeacherAcceptanceError,
    curate_teacher,
    file_sha,
    image_training_tasks,
    new_output_dir,
    require_fraction,
    require_revision,
    split_tasks,
    task_digest,
    write_json,
    write_jsonl,
)

_API_KEY_NAME = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]{0,127}")


def _validate_local_endpoint(base_url):
    parsed = urlsplit(base_url)
    if (parsed.hostname not in {"127.0.0.1", "::1"} or
            parsed.scheme not in {"http", "https"} or
            parsed.path.rstrip("/") != "/v1"):
        raise ValueError("Teacher endpoint must use a literal loopback address and the /v1 path")


def _predict(client, prompt, path, max_tokens):
    try:
        response = client.complete(prompt=prompt, media=(Media("image", path),), max_tokens=max_tokens)
    except ClientError:
        return {"error": "request_failed"}
    if response["model"] != client.model:
        return {"error": "model_id_mismatch"}
    if response["finish_reason"] != "stop":
        return {"error": "incomplete_response"}
    if len(response["text"]) > 16384:
        return {"error": "response_too_long"}
    return {"text": response["text"]}


def run_teacher(
    root,
    output,
    *,
    teacher_model,
    teacher_revision,
    base_url="http://127.0.0.1:8000/v1",
    api_key_env=None,
    timeout=120.0,
    max_tokens=64,
    max_requests=256,
    max_request_errors=0,
    minimum_iou=0.9,
    min_accept_rate=0.5,
    min_family_accept_rate=0.25,
    require_complete_groups=True,
):
    """Snapshot each approved training image, collect responses, then read train labels."""
    require_revision(teacher_revision)
    _validate_local_endpoint(base_url)
    for key, value in (("minimum_iou", minimum_iou), ("min_accept_rate", min_accept_rate),
                       ("min_family_accept_rate", min_family_accept_rate)):
        require_fraction(value, key)
    if minimum_iou < 0.5:
        raise ValueError("minimum_iou cannot be below the verifier's 0.5 floor")
    if type(max_requests) is not int or not 1 <= max_requests <= 4096:
        raise ValueError("max_requests must be an integer from 1 to 4096")
    if type(max_request_errors) is not int or not 0 <= max_request_errors <= max_requests:
        raise ValueError("max_request_errors must be between zero and the request limit")
    if type(max_tokens) is not int or not 1 <= max_tokens <= 4096:
        raise ValueError("max_tokens must be an integer from 1 to 4096")
    # The general client can consult OPENAI_API_KEY. An explicit blank value
    # prevents ambient credentials from being sent to the loopback service.
    token = ""
    if api_key_env is not None:
        if not _API_KEY_NAME.fullmatch(api_key_env) or not (token := os.environ.get(api_key_env)):
            raise ValueError("Teacher API key environment variable is missing or invalid")
    client = Client(base_url=base_url, model=teacher_model, timeout=timeout, api_key=token)
    tasks = image_training_tasks(split_tasks(root, "train"))
    if len(tasks) > max_requests:
        raise ValueError(f"{len(tasks)} training tasks exceed the {max_requests}-request limit")
    fingerprint = task_digest(tasks)
    rows = []
    errors = Counter()
    error_count = 0
    with new_output_dir(output) as destination:
        if teacher_model not in client.list_models():
            raise ValueError("Teacher service did not advertise the requested model ID")
        with TemporaryDirectory(prefix="pg-teacher-media-") as media:
            # A private local snapshot prevents changes to the original image
            # between the manifest check and encoding for the teacher request.
            snapshot = Path(media) / "item.png"
            for item_id, task in sorted(tasks.items()):
                shutil.copyfile(image_path(root, task), snapshot)
                if file_sha(snapshot) != task["sha256"]:
                    raise ValueError(f"{item_id}: training image changed after validation")
                row = _predict(client, task["prompt"], snapshot, max_tokens)
                if "error" in row:
                    errors[row["error"]] += 1
                    error_count += 1
                rows.append({"id": item_id, **row})
                if error_count > max_request_errors:
                    break
        predictions = destination / "predictions.jsonl"
        write_jsonl(predictions, rows)
        report = {
            "schema": 1,
            "scope": "single-image training split only",
            "teacher_model": teacher_model,
            "teacher_revision": teacher_revision,
            "revision_source": "Operator-declared checkpoint revision. The endpoint did not attest it.",
            "source_tasks_sha256": fingerprint,
            "predictions_sha256": file_sha(predictions),
            "requests": len(rows),
            "planned_requests": len(tasks),
            "request_errors": dict(errors),
            "max_request_errors": max_request_errors,
            "decode": {"max_tokens": max_tokens, "temperature": 0, "timeout_seconds": timeout},
        }
        if error_count > max_request_errors:
            report.update(passed=False, reasons=["teacher request errors exceed threshold"])
        else:
            try:
                curated = curate_teacher(
                    root, predictions, destination / "student-data",
                    teacher_model=teacher_model, teacher_revision=teacher_revision,
                    minimum_iou=minimum_iou, min_accept_rate=min_accept_rate,
                    min_family_accept_rate=min_family_accept_rate,
                    require_complete_groups=require_complete_groups, expected_tasks_sha256=fingerprint,
                )
                report.update(passed=True, reasons=[], curation=curated)
            except TeacherAcceptanceError as exc:
                report.update(passed=False, reasons=exc.reasons, curation=exc.report)
        write_json(destination / "run.json", report)
    return report
