"""Supervise and audit a Qwen deployment on an operator's accelerator host."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import stat
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .client import (
    Client, ClientError, HttpStatusError, MAX_IMAGE_BYTES, MAX_MEDIA_BYTES,
    MAX_PROMPT_CHARS, MAX_VIDEO_BYTES, Media,
)
from .deploy import ASCEND_VLLM, BASE_VLLM, Profile, verify_host
from .smoke import _normalized

CID = re.compile(r"[a-f0-9]{64}")
SHA256 = re.compile(r"sha256:[a-f0-9]{64}")
GIT_SHA = re.compile(r"[a-f0-9]{40}")
LABEL = "org.puregammachris.qwenvl.qualification"
MAX_CASES = 24
MAX_MANIFEST_BYTES = 256 * 1024
MAX_FIXTURES_BYTES = 192 * 1024 * 1024


@dataclass(frozen=True)
class Case:
    id: str
    prompt: str
    expected: str
    media: tuple[Media, ...]

    @property
    def modalities(self) -> list[str]:
        return sorted({medium.kind for medium in self.media}) or ["text"]


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _as_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def _digest(value) -> str:
    return hashlib.sha256(_as_bytes(value)).hexdigest()


def _read_asset(src: Path, dest: Path, maximum: int) -> tuple[int, str]:
    if maximum <= 0:
        raise ValueError("qualification fixture byte budget exhausted")
    fd = os.open(src, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(fd, "rb") as stream, dest.open("xb") as out:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= maximum:
            raise ValueError("qualification requires bounded and nonempty regular media files")
        digest = hashlib.sha256()
        total = 0
        while data := stream.read(min(maximum - total + 1, 1024 * 1024)):
            total += len(data)
            if total > maximum:
                raise ValueError("qualification fixture exceeds media byte budget")
            digest.update(data)
            out.write(data)
        if total == 0:
            raise ValueError("qualification fixture media became empty")
    return total, digest.hexdigest()


def load_cases(manifest: Path, snapshots: Path, *, max_images: int = 4, max_videos: int = 1):
    with manifest.open("rb") as stream:
        raw = stream.read(MAX_MANIFEST_BYTES + 1)
    if len(raw) > MAX_MANIFEST_BYTES:
        raise ValueError("qualification manifest is too large")
    manifest_data = json.loads(raw)
    if (
        not isinstance(manifest_data, dict) or set(manifest_data) != {"version", "cases"}
        or type(manifest_data["version"]) is not int or manifest_data["version"] != 1
    ):
        raise ValueError("qualification manifest requires version 1 and a cases list")
    entries = manifest_data["cases"]
    if not isinstance(entries, list) or not 3 <= len(entries) <= MAX_CASES:
        raise ValueError(f"qualification requires 3–{MAX_CASES} fixture cases")

    root = manifest.parent.resolve()
    remaining = MAX_FIXTURES_BYTES
    cases: list[Case] = []
    records: list[dict] = []
    ids: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"id", "prompt", "expected", "media"}:
            raise ValueError("each fixture case requires id, prompt, expected and media")
        ident, prompt, expected = (entry[key] for key in ("id", "prompt", "expected"))
        if not isinstance(ident, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", ident) or ident in ids:
            raise ValueError("each fixture ID must be unique and filename-safe")
        ids.add(ident)
        if (
            not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT_CHARS
            or not isinstance(expected, str) or not _normalized(expected) or len(expected) > 256
        ):
            raise ValueError(f"invalid prompt or exact expected answer for fixture {ident}")
        media_entries = entry["media"]
        if not isinstance(media_entries, list) or len(media_entries) > max_images + max_videos:
            raise ValueError(f"invalid media list for fixture {ident}")
        media: list[Media] = []
        media_records: list[dict] = []
        case_remaining = MAX_MEDIA_BYTES
        for index, payload in enumerate(media_entries):
            if not isinstance(payload, dict) or set(payload) != {"kind", "path"}:
                raise ValueError(f"invalid media entry for fixture {ident}")
            kind, name = payload["kind"], payload["path"]
            if kind not in ("image", "video") or not isinstance(name, str) or not name:
                raise ValueError(f"only named image or video files are allowed in fixture {ident}")
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"media paths must stay inside the manifest directory for fixture {ident}")
            try:
                path = (root / relative).resolve(strict=True)
            except (OSError, RuntimeError) as error:
                raise ValueError(f"fixture {ident} media could not be resolved") from error
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f"fixture {ident} media must be a regular file inside the manifest directory")
            dest = snapshots / f"fixture-{len(cases)}-{index}"
            per_file = MAX_IMAGE_BYTES if kind == "image" else MAX_VIDEO_BYTES
            size, digest = _read_asset(path, dest, min(remaining, case_remaining, per_file))
            remaining -= size
            case_remaining -= size
            media.append(Media(kind, dest))
            media_records.append({"kind": kind, "path": relative.as_posix(), "sha256": digest, "bytes": size})
        kinds = [item.kind for item in media]
        if kinds.count("image") > max_images or kinds.count("video") > max_videos:
            raise ValueError(f"fixture {ident} exceeds configured media item limits")
        cases.append(Case(ident, prompt, expected, tuple(media)))
        records.append({"id": ident, "prompt": prompt, "expected": expected, "media": media_records})
    covered = {tuple(case.modalities) for case in cases}
    if not {("text",), ("image",), ("video",)}.issubset(covered) or len({c.prompt.strip() for c in cases}) < 3:
        raise ValueError("supply standalone text and distinct prompts covering real image and video files")
    return cases, _digest({"version": 1, "cases": records}), records


def _checked(argv: list[str], *, timeout: float, env: dict | None = None, stderr: bool = False) -> str:
    try:
        result = subprocess.run(argv, capture_output=True, env=env, timeout=timeout, check=True)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"{' '.join(argv[:2])} timed out") from error
    except subprocess.CalledProcessError as error:
        # Engine or Docker output can contain credentials and paths. Keep this report compact.
        raise RuntimeError(f"{' '.join(argv[:2])} returned {error.returncode}") from error
    output = result.stdout + result.stderr if stderr else result.stdout
    if len(output) > 2 * 1024 * 1024:
        raise RuntimeError(f"{' '.join(argv[:2])} output exceeds evidence budget")
    return output.decode("utf-8", "replace")


def _inspect(identifier: str, *, timeout: float = 5.0, image: bool = False) -> dict:
    kind = "image" if image else "container"
    payload = json.loads(_checked(["docker", kind, "inspect", identifier], timeout=timeout))
    if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], dict):
        raise RuntimeError(f"Docker {kind} inspection did not return one object")
    return payload[0]


def _remaining(deadline: float, maximum: float) -> float:
    value = deadline - time.monotonic()
    if value <= 0:
        raise RuntimeError("qualification startup deadline expired")
    return min(maximum, value)


def _port_binding(container: dict) -> int:
    settings = container.get("NetworkSettings") or {}
    ports = settings.get("Ports") or {}
    bindings = ports.get("8000/tcp") or []
    if len(bindings) != 1 or bindings[0].get("HostIp") != "127.0.0.1":
        raise RuntimeError("managed service does not have a sole IPv4 loopback binding")
    try:
        port = int(bindings[0]["HostPort"])
    except (TypeError, ValueError, KeyError) as error:
        raise RuntimeError("managed service has no usable published port") from error
    if not 1 <= port <= 65535:
        raise RuntimeError("managed service published an invalid port")
    return port


def _preflight(logs: str, profile: Profile) -> dict:
    expected_type = "npu" if profile.is_ascend else "cuda"
    for line in logs.splitlines():
        if not line.startswith('{"preflight":'):
            continue
        payload = json.loads(line)["preflight"]
        devices = payload.get("devices", [])
        if (
            payload.get("backend") != profile.backend or payload.get("vllm", "").split("+")[0] != BASE_VLLM
            or (profile.is_ascend and payload.get("vllm_ascend", "").split("+")[0] != ASCEND_VLLM)
            or not isinstance(devices, list) or len(devices) != len(profile.devices)
            or any(
                not isinstance(device, dict) or device.get("device") != f"{expected_type}:{index}" or not device.get("name")
                for index, device in enumerate(devices)
            )
        ):
            raise RuntimeError("container preflight does not prove the requested accelerator backend")
        return payload
    raise RuntimeError("no accelerator preflight record was emitted by the managed container")


def _check_owner(container: dict, cid: str, nonce: str) -> None:
    config = container.get("Config") or {}
    labels = config.get("Labels") or {}
    if container.get("Id") != cid or labels.get(LABEL) != nonce:
        raise RuntimeError("managed container identity or qualification label changed")


def _source_commit(checkout: Path) -> str:
    base = ["git", "-C", str(checkout)]
    sha = _checked([*base, "rev-parse", "HEAD"], timeout=5).strip()
    if not GIT_SHA.fullmatch(sha):
        raise RuntimeError("qualification source has no auditable Git commit")
    if _checked(
        [*base, "status", "--porcelain", "--untracked-files=all", "--", "pg_qwenvl", "pg_eval"], timeout=5
    ).strip():
        raise RuntimeError("commit the qualification runtime and evaluation code before collecting hardware evidence")
    return sha


def _checkpoint_identity(root: Path) -> dict:
    # Use streaming hashing rather than loading model shards in memory.
    entries = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while data := stream.read(4 * 1024 * 1024):
                digest.update(data)
        entries.append({"path": path.relative_to(root).as_posix(), "sha256": digest.hexdigest()})
    return {"kind": "local_checkpoint", "sha256_or_revision": _digest(entries), "files": len(entries)}


def _runtime_snapshot(checkout: Path, destination: Path, source_sha: str) -> None:
    package = destination / "pg_qwenvl"
    package.mkdir(parents=True)
    base = ["git", "-C", str(checkout)]
    listing = _checked([*base, "ls-tree", "-r", "--name-only", source_sha, "--", "pg_qwenvl", "pg_eval"], timeout=5)
    names = listing.splitlines()
    if not names or any(not re.fullmatch(r"pg_qwenvl/[A-Za-z0-9_]+\.py", item) for item in names):
        raise RuntimeError("qualification source has an unexpected runtime package layout")
    for item in names:
        content = _checked([*base, "show", f"{source_sha}:{item}"], timeout=5)
        (destination / item).write_text(content, encoding="utf-8")


def _wait_ready(cid: str, nonce: str, profile: Profile, api_key: str, deadline: float, timeout: float):
    last_error = None
    while True:
        container = _inspect(cid, timeout=_remaining(deadline, 5))
        _check_owner(container, cid, nonce)
        state = container.get("State") or {}
        if state.get("Status") in {"exited", "dead", "removing"}:
            raise RuntimeError(f"managed service exited before readiness (status {state.get('ExitCode')})")
        try:
            port = _port_binding(container)
            origin = f"http://127.0.0.1:{port}/v1"
            client = Client(
                base_url=origin, model=profile.model, api_key=api_key,
                timeout=_remaining(deadline, 3), require_reported_model=True,
            )
            models = client.list_models()
        except (ClientError, RuntimeError) as error:
            last_error = error
            try:
                time.sleep(_remaining(deadline, 1.0))
            except RuntimeError as expired:
                raise RuntimeError(f"qualification startup deadline expired: {last_error}") from expired
            continue
        if models != [profile.model]:
            raise RuntimeError("qualified endpoint registered a different model ID or multiple models")
        unauthenticated = Client(base_url=origin, api_key="", timeout=_remaining(deadline, 3))
        try:
            unauthenticated.list_models()
        except HttpStatusError as error:
            if error.status_code != 401:
                raise RuntimeError("managed endpoint authentication did not return HTTP 401") from error
        else:
            raise RuntimeError("managed endpoint did not require the qualification credential")
        logs = _checked(["docker", "logs", "--tail", "250", cid], timeout=_remaining(deadline, 5), stderr=True)
        proof = _preflight(logs, profile)
        client.timeout = timeout
        return client, proof, port


def _cleanup(cid: str | None, name: str, nonce: str, created: bool) -> dict:
    if not created:
        return {"ok": True, "attempted": False}
    try:
        # Even if create timed out, recover only by our randomly generated name and label.
        container = _inspect(cid or name, timeout=8)
        recovered = container.get("Id")
        if not isinstance(recovered, str) or not CID.fullmatch(recovered):
            raise RuntimeError("managed container ID could not be recovered")
        _check_owner(container, cid or recovered, nonce)
        cid = recovered
    except (OSError, ValueError, RuntimeError):
        return {"ok": False, "attempted": True, "recovery_name": name}
    graceful = True
    if (container.get("State") or {}).get("Running"):
        try:
            _checked(["docker", "stop", "--time", "8", cid], timeout=12)
        except (OSError, RuntimeError):
            graceful = False
    try:
        removed = _checked(["docker", "rm", "-f", cid], timeout=20).strip()
        return {"ok": removed == cid, "attempted": True, "container_id": cid, "graceful": graceful}
    except (OSError, RuntimeError):
        return {"ok": False, "attempted": True, "container_id": cid, "recovery_name": name}


def _private_eval_snapshot(data: Path, split: str, snapshot: Path):
    from pg_eval.verify import load_tasks, media_kind, media_path

    tasks = load_tasks(data, (split,))
    if not 1 <= len(tasks) <= 1000:
        raise ValueError("same-container evaluation requires 1–1000 tasks")
    remaining = 2 * 1024 * 1024 * 1024
    for row in tasks.values():
        kind = media_kind(row)
        source = media_path(data, row)
        target = snapshot / row[kind]
        target.parent.mkdir(parents=True, exist_ok=True)
        limit = MAX_IMAGE_BYTES if kind == "image" else MAX_VIDEO_BYTES
        size, digest = _read_asset(source, target, min(limit, remaining))
        remaining -= size
        if digest != row["sha256"]:
            raise ValueError("evaluation media changed while taking the snapshot")
    return tasks


def _eval_file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _record_evaluation(client, tasks, snapshots, evidence_dir, split, max_tokens):
    from pg_eval.runner import evaluate

    def predict(prompt, path, kind):
        response = client.complete(prompt=prompt, media=(Media(kind, path),), max_tokens=max_tokens)
        if response["finish_reason"] != "stop":
            raise ValueError("evaluation response did not finish normally")
        return response["text"]

    predictions = evidence_dir / "predictions.jsonl"
    timings = evidence_dir / "timings.jsonl"
    counts, status = evaluate(snapshots, tasks, predictions, predict, timings)
    return {
        "split": split, "max_new_tokens": max_tokens, "warmup_requests": 0,
        "ordered_tasks_sha256": _digest(list(tasks.values())),
        "predictions_sha256": _eval_file_digest(predictions),
        "timings_sha256": _eval_file_digest(timings),
        "outputs": counts["outputs"], "runtime_errors": counts["runtime_errors"],
    }, status


def qualify(
    profile: Profile,
    *,
    checkout: Path,
    fixtures: Path,
    evidence_dir: Path,
    cache: Path,
    image: str | None = None,
    offline: bool = False,
    startup_timeout: float = 900,
    request_timeout: float = 120,
    retain_text: bool = False,
    eval_data: Path | None = None,
    eval_split: str = "test",
    eval_max_tokens: int = 64,
) -> dict:
    if not 15 <= startup_timeout <= 3600 or not 1 <= request_timeout <= 600:
        raise ValueError("startup timeout must be 15–3600 and request timeout 1–600 seconds")
    if profile.revision is None and profile.checkpoint is None:
        raise ValueError("hardware qualification requires --revision or --checkpoint-dir for model provenance")
    if profile.images < 1 or profile.videos < 1:
        raise ValueError("hardware qualification requires both image and video input")
    if eval_split not in ("dev", "test") or type(eval_max_tokens) is not int or not 1 <= eval_max_tokens <= 512:
        raise ValueError("same-container evaluation needs dev/test and a 1–512 token limit")
    evidence_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = {
        "kind": "qwen-hardware", "schema_version": 1, "backend": profile.backend,
        "model": profile.model, "started_at": _utc(), "ok": False, "checks": [],
        "profile": {
            "dtype": "bfloat16", "quantization": profile.quantization, "device_count": len(profile.devices),
            "context": profile.context, "max_seqs": profile.max_seqs,
            "images": profile.images, "videos": profile.videos, "video_frames": profile.video_frames,
            "memory_fraction": profile.memory_fraction, "graphs": profile.graphs,
        },
    }
    stage = "fixtures"
    nonce = uuid.uuid4().hex
    name = f"pg-qwenvl-qualification-{nonce}"
    cid = None
    created = False
    try:
        with tempfile.TemporaryDirectory(prefix="pg-qwenvl-fixtures-") as snapshot:
            cases, fixtures_sha, fixture_inventory = load_cases(
                fixtures, Path(snapshot), max_images=profile.images, max_videos=profile.videos
            )
            report["fixtures_sha256"] = fixtures_sha
            report["fixture_inventory"] = [
                {
                    "id": row["id"],
                    "media": [
                        {key: media[key] for key in ("kind", "sha256", "bytes")} for media in row["media"]
                    ],
                }
                for row in fixture_inventory
            ]
            snapshots = Path(snapshot) / "evaluation"
            tasks = None
            if eval_data is not None:
                stage = "eval_data"
                tasks = _private_eval_snapshot(eval_data, eval_split, snapshots)
                smoke_digests = {media["sha256"] for row in fixture_inventory for media in row["media"]}
                if smoke_digests.intersection(row["sha256"] for row in tasks.values()):
                    raise ValueError("smoke fixtures share media with the evaluation split")
            stage = "host"
            verify_host(profile)
            source_sha = _source_commit(checkout)
            report["source_commit"] = source_sha
            cache.mkdir(parents=True, exist_ok=True)
            if profile.revision:
                model_identity = {"kind": "hf_revision", "sha256_or_revision": profile.revision}
            else:
                model_identity = _checkpoint_identity(profile.checkpoint.resolve())
            report["model_identity"] = model_identity
            stage = "create"
            runtime = Path(snapshot) / "runtime"
            _runtime_snapshot(checkout, runtime, source_sha)
            api_key = secrets.token_hex(32)
            deadline = time.monotonic() + startup_timeout
            plan = profile.docker_argv(
                checkout=runtime, cache=cache, name=name, image=image, offline=offline,
                qualification_id=nonce,
            )
            created = True
            identifier = _checked(plan, timeout=_remaining(deadline, startup_timeout),
                                  env={**os.environ, "VLLM_API_KEY": api_key}).strip()
            if not CID.fullmatch(identifier):
                raise RuntimeError("Docker create did not return a full container ID")
            cid = identifier
            report["container_id"] = cid
            managed = _inspect(cid, timeout=_remaining(deadline, 5))
            _check_owner(managed, cid, nonce)
            image_id = managed.get("Image")
            if not isinstance(image_id, str) or not SHA256.fullmatch(image_id):
                raise RuntimeError("managed image does not have an immutable image ID")
            image_info = _inspect(image_id, timeout=_remaining(deadline, 5), image=True)
            repo_digests = image_info.get("RepoDigests") or []
            if image_info.get("Id") != image_id or not isinstance(repo_digests, list) or any(
                not isinstance(digest, str) or not SHA256.fullmatch(digest.partition("@")[2])
                for digest in repo_digests
            ):
                raise RuntimeError("managed image metadata does not match immutable image identity")
            report["image"] = {"id": image_id, "repo_digests": sorted(repo_digests)}
            stage = "startup"
            _checked(["docker", "start", cid], timeout=_remaining(deadline, 30))
            client, proof, port = _wait_ready(cid, nonce, profile, api_key, deadline, request_timeout)
            report["preflight"] = proof
            stage = "inference"
            for case in cases:
                out = client.complete(prompt=case.prompt, media=case.media, max_tokens=96)
                check = {
                    "id": case.id, "modalities": case.modalities,
                    "latency_ms": out["latency_ms"], "finish_reason": out["finish_reason"],
                    "ok": _normalized(out["text"]) == _normalized(case.expected) and out["finish_reason"] == "stop",
                }
                if retain_text:
                    check.update({"expected": case.expected, "output": out["text"]})
                report["checks"].append(check)
            smoke_passed = all(check["ok"] for check in report["checks"])
            eval_status = 0
            if smoke_passed and tasks is not None:
                stage = "evaluation"
                report["evaluation"], eval_status = _record_evaluation(
                    client, tasks, snapshots, evidence_dir, eval_split, eval_max_tokens
                )
                report["evaluation"]["prior_smoke_requests"] = len(report["checks"])
            stage = "finalize"
            managed = _inspect(cid)
            _check_owner(managed, cid, nonce)
            if not (managed.get("State") or {}).get("Running") or _port_binding(managed) != port:
                raise RuntimeError("ready container or loopback binding changed during qualification")
            if _source_commit(checkout) != source_sha:
                raise RuntimeError("qualification source changed during the run")
            if profile.checkpoint and _checkpoint_identity(profile.checkpoint.resolve()) != model_identity:
                raise RuntimeError("local checkpoint files changed during the run")
            report["ok"] = smoke_passed and not eval_status
            if not smoke_passed:
                report["failure"] = {"stage": "verifiers", "message": "one or more fixture answers failed"}
            elif eval_status:
                report["failure"] = {"stage": "evaluation", "message": "one or more evaluation requests failed"}
    except (OSError, ValueError, RuntimeError) as error:
        report["failure"] = {"stage": stage, "message": str(error)}
    except KeyboardInterrupt:
        report["failure"] = {"stage": stage, "message": "interrupted"}
    finally:
        report["cleanup"] = _cleanup(cid, name, nonce, created)
        report["ok"] = report["ok"] and report["cleanup"]["ok"]
        report["finished_at"] = _utc()
        temporary = evidence_dir / "evidence.json.tmp"
        temporary.write_bytes(_as_bytes(report) + b"\n")
        temporary.replace(evidence_dir / "evidence.json")
    return report
