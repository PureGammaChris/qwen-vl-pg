"""Seal evaluation inputs and compare fixed-revision, paired device runs."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

from pg_eval.compare import compare_models
from pg_eval.verify import (
    index_rows, load_gold, load_predictions, load_tasks, read_jsonl, score_predictions, summarize,
)

SCHEMA = 1
RECORD = "run.json"
OBSERVATIONS = ("predictions.jsonl", "timings.jsonl", "hardware.json")
MAX_ARTIFACT = 64 * 1024 * 1024
MAX_METADATA = 256 * 1024
KIND = {"npu": "ascend", "cuda": "cuda", "cpu": "cpu"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def is_hex(value, width):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{" + str(width) + r"}", value) is not None


def dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def serial_hash(value):
    return hashlib.sha256(dumps(value).encode("utf-8")).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def pairs(items):
    result = {}
    for key, value in items:
        require(key not in result, "metadata contains duplicate JSON keys")
        result[key] = value
    return result


def bad_constant(constant):
    raise ValueError(f"invalid JSON constant {constant}")


def read_object(path):
    with path.open("rb") as stream:
        data = stream.read(MAX_METADATA + 1)
    require(len(data) <= MAX_METADATA, "metadata JSON exceeds its size limit")
    try:
        value = json.loads(data, object_pairs_hook=pairs, parse_constant=bad_constant)
    except RecursionError as exc:
        raise ValueError("metadata is nested too deeply") from exc
    require(isinstance(value, dict), "metadata must be a JSON object")
    return value


def evidence_file(bundle, name):
    path = bundle / name
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= MAX_ARTIFACT,
            f"{name} must be a regular evidence file with at most 64 MiB")
    return path


def validate_settings(engine, model, model_identity, source_commit, device, mode, protocol, cohort):
    require(engine in ("llava", "qwen"), "unknown model runner")
    require(isinstance(model, str) and 1 <= len(model) <= 160 and model == model.strip() and
            re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*", model), "use a model identifier, not a local path")
    require(is_hex(source_commit, 40), "source commit must be a full lowercase Git SHA")
    require(isinstance(model_identity, dict) and set(model_identity) == {"kind", "sha256_or_revision"},
            "invalid model identity")
    key, value = model_identity["kind"], model_identity["sha256_or_revision"]
    require((key == "hf_revision" and is_hex(value, 40)) or
            (key == "local_checkpoint" and is_hex(value, 64)), "invalid checkpoint revision or inventory hash")
    require(isinstance(device, str) and re.fullmatch(r"cpu|(?:cuda|npu):(?:0|[1-9][0-9]{0,3})", device),
            "device must be cpu, cuda:<index> or npu:<index>")
    require(cohort in ("synthetic", "heldout"), "cohort must be synthetic or heldout")
    require((mode == "accelerator" and device != "cpu") or
            (mode in ("cpu-reference", "replay") and device == "cpu"),
            "accelerator mode requires an accelerator and replay/CPU modes require CPU")
    require(engine != "qwen" or mode != "cpu-reference",
            "the Qwen deployment client cannot establish CPU model placement")
    require(isinstance(protocol, dict) and set(protocol) ==
            {"precision", "max_new_tokens", "video_frames", "decoding", "warmup_requests", "concurrency"},
            "invalid measurement protocol")
    require(protocol["precision"] in ("float16", "bfloat16", "float32"), "unrecognized precision")
    for name, high, low in (("max_new_tokens", 512, 1), ("video_frames", 16, 1), ("warmup_requests", 100, 0)):
        require(type(protocol[name]) is int and low <= protocol[name] <= high, f"invalid protocol {name}")
    require(protocol["warmup_requests"] == 0 or mode == "replay",
            "the inference runner does not issue warmup requests")
    require(protocol["decoding"] == "greedy" and type(protocol["concurrency"]) is int and
            protocol["concurrency"] == 1, "the supplied eval runner measures serial greedy requests")


def backend_for(device):
    return KIND[device.split(":", 1)[0]]


def validate_hardware(report, *, engine, mode, device, model, model_identity, source_commit, protocol,
                      files, task_identity, split):
    if mode == "replay":
        require(report == {"kind": "offline-replay"}, "offline replay must use the explicit replay marker")
        return
    if engine == "llava":
        require(report.get("matmul_ok") is True and report.get("device") == device
                and report.get("dtype") == protocol["precision"] and bool(report.get("torch"))
                and bool(report.get("device_name")), "LLaVA probe device or precision does not match the declaration")
        require(device.split(":")[0] != "npu" or bool(report.get("torch_npu")), "NPU probe lacks TorchNPU version")
        require(report.get("kind") == "llava-eval-runtime" and report.get("model") == model
                and model_identity == {"kind": "hf_revision", "sha256_or_revision": report.get("hf_revision")},
                "LLaVA runtime report must match the executed model and exact Hub revision")
        require(all(report.get(key) == protocol[key] for key in ("max_new_tokens", "video_frames", "warmup_requests")),
                "LLaVA runtime report has different execution settings")
        return None
    require(report.get("kind") == "qwen-hardware" and type(report.get("schema_version")) is int
            and report.get("schema_version") == SCHEMA and report.get("ok") is True,
            "Qwen hardware qualification did not pass")
    declared_backend = backend_for(device)
    backend = report.get("backend")
    require(backend in (("ascend-a2", "ascend-a3") if declared_backend == "ascend" else ("cuda",)),
            "Qwen hardware qualification is for a different backend")
    actual_identity = report.get("model_identity")
    require(report.get("model") == model and report.get("source_commit") == source_commit
            and isinstance(actual_identity, dict) and all(actual_identity.get(key) == value
            for key, value in model_identity.items()), "Qwen hardware evidence uses different code or weights")
    if model_identity["kind"] == "local_checkpoint":
        require(type(actual_identity.get("files")) is int and actual_identity["files"] > 0,
                "Qwen local checkpoint evidence lacks its inventory count")
    serving = report.get("profile")
    require(isinstance(serving, dict) and serving.get("dtype") == protocol["precision"] == "bfloat16"
            and serving.get("video_frames") == protocol["video_frames"], "Qwen launch protocol does not match dtype or video frames")
    shared = ("dtype", "quantization", "device_count", "context", "max_seqs", "images", "videos", "video_frames", "graphs")
    require(set(shared) <= serving.keys()
            and type(serving["device_count"]) is int and 1 <= serving["device_count"] <= 4,
            "Qwen serving profile is incomplete")
    preflight, image, cleanup = (report.get(name) for name in ("preflight", "image", "cleanup"))
    require(all(isinstance(x, dict) for x in (preflight, image, cleanup)), "Qwen launch evidence is incomplete")
    require(cleanup.get("ok") is True, "Qwen qualification container cleanup is incomplete")
    devices = preflight.get("devices")
    require(preflight.get("backend") == backend and isinstance(devices, list) and len(devices) == serving["device_count"] and any(
        isinstance(row, dict) and row.get("device") == device and row.get("name")
        for row in devices
    ), "Qwen preflight does not list the declared accelerator")
    require(isinstance(image.get("id"), str) and image["id"].startswith("sha256:")
            and is_hex(image["id"][7:], 64), "Qwen qualification lacks a resolved image ID")
    require(is_hex(report.get("fixtures_sha256"), 64), "Qwen hardware fixtures fingerprint is missing")
    checks = report.get("checks")
    require(isinstance(checks, list) and checks and all(
        isinstance(check, dict) and check.get("ok") is True and isinstance(check.get("modalities"), list)
        for check in checks
    ), "Qwen qualification has failed or missing checks")
    modalities = {label for check in checks for label in check["modalities"] if isinstance(label, str)}
    require({"text", "image", "video"} <= modalities, "Qwen qualification lacks text, image or video evidence")
    run = report.get("evaluation")
    require(isinstance(run, dict)
            and run.get("split") == split and run.get("max_new_tokens") == protocol["max_new_tokens"]
            and run.get("warmup_requests") == protocol["warmup_requests"]
            and run.get("prior_smoke_requests") == len(checks)
            and run.get("ordered_tasks_sha256") == task_identity["ordered_tasks_sha256"]
            and run.get("predictions_sha256") == files["predictions.jsonl"]
            and run.get("timings_sha256") == files["timings.jsonl"]
            and run.get("outputs") == task_identity["items"] and run.get("runtime_errors") == 0,
            "Qwen qualification does not bind these tasks, predictions and timings to its managed container")
    return ({key: serving[key] for key in shared}, report["fixtures_sha256"])


def task_protocol(data, split):
    require(split in ("dev", "test"), "compare on dev or test")
    all_tasks = load_tasks(data)
    tasks = {item_id: row for item_id, row in all_tasks.items() if row["split"] == split}
    require(tasks, "selected split is empty")
    gold = load_gold(data, tasks, splits=(split,))
    return tasks, gold, {"ordered_tasks_sha256": serial_hash(list(tasks.values())),
                         "gold_sha256": serial_hash(gold), "items": len(tasks),
                         "groups": len({row["group"] for row in tasks.values()})}


def observed(bundle, files, tasks, gold):
    predictions = load_predictions(evidence_file(bundle, "predictions.jsonl"), tasks)
    outcomes = score_predictions(tasks, gold, predictions)
    report = summarize(tasks, outcomes)
    timing_rows = index_rows(read_jsonl(evidence_file(bundle, "timings.jsonl")), "timings")
    require(set(timing_rows) == {item_id for item_id, row in predictions.items() if "text" in row},
            "timing IDs must match exactly the received text outputs")
    timings = {}
    for item_id, row in timing_rows.items():
        v = row.get("latency_ms")
        require(set(row) == {"id", "latency_ms"} and type(v) in (int, float)
                and 0.000001 <= v < 1e12 and math.isfinite(v), "invalid per-item milliseconds")
        timings[item_id] = v
    for filename, digest in files.items():
        require(file_hash(evidence_file(bundle, filename)) == digest, f"{filename} changed during validation")
    return outcomes, report, timings


def seal(bundle, data, *, split, engine, model, model_identity, source_commit, device, mode, protocol, cohort):
    bundle = Path(bundle)
    require(not (bundle / RECORD).exists() and not (bundle / RECORD).is_symlink(), "run.json already exists")
    validate_settings(engine, model, model_identity, source_commit, device, mode, protocol, cohort)
    tasks, gold, identity = task_protocol(data, split)
    files = {name: file_hash(evidence_file(bundle, name)) for name in OBSERVATIONS}
    validate_hardware(read_object(evidence_file(bundle, "hardware.json")), engine=engine, mode=mode,
                      device=device, model=model, model_identity=model_identity, source_commit=source_commit,
                      protocol=protocol, files=files, task_identity=identity, split=split)
    _, stats, _ = observed(bundle, files, tasks, gold)
    manifest = {"schema_version": SCHEMA, "engine": engine, "model": model, "model_identity": model_identity,
                "source_commit": source_commit, "protocol": protocol, "device": device,
                "mode": mode, "cohort": cohort, "split": split, "task_identity": identity, "files": files}
    with (bundle / RECORD).open("x", encoding="utf-8") as stream:
        stream.write(dumps(manifest) + "\n")
    return {"record_sha256": serial_hash(manifest), "mode": mode, "device": device,
            "items": stats["overall"]["items"], "accuracy": stats["overall"]["accuracy"],
            "verifier_coverage": stats["overall"]["verifier_coverage"],
            "statuses": stats["overall"]["statuses"]}


def read_bundle(path, tasks, gold, identity, split):
    bundle = Path(path)
    record = read_object(evidence_file(bundle, RECORD))
    fields = {"schema_version", "engine", "model", "model_identity", "source_commit", "protocol", "device",
              "mode", "cohort", "split", "task_identity", "files"}
    require(set(record) == fields and type(record["schema_version"]) is int and record["schema_version"] == SCHEMA,
            "invalid run manifest schema")
    require(record["split"] == split and record["task_identity"] == identity, "run task or gold identity differs")
    fields = ("engine", "model", "model_identity", "source_commit", "device", "mode", "protocol", "cohort")
    validate_settings(**{key: record[key] for key in fields})
    files = record["files"]
    require(isinstance(files, dict) and set(files) == set(OBSERVATIONS) and
            all(is_hex(v, 64) for v in files.values()), "invalid evidence file inventory")
    profile = validate_hardware(read_object(evidence_file(bundle, "hardware.json")),
                                files=files, task_identity=identity, split=split, **{key: record[key] for key in fields if key != "cohort"})
    outcomes, summary, timing = observed(bundle, files, tasks, gold)
    return record, outcomes, summary, timing, profile


def p95(values):
    values = sorted(values)
    return values[math.ceil(len(values) * 0.95) - 1]


def compare(data, baseline, candidate, *, split, purpose, min_accuracy, min_coverage,
            max_accuracy_drop, max_slice_drop, min_groups, max_p95_ratio=None):
    for value in (min_accuracy, min_coverage, max_accuracy_drop, max_slice_drop):
        require(type(value) in (int, float) and 0 <= value <= 1, "score thresholds must be finite fractions")
    require(type(min_groups) is int and 1 <= min_groups <= 100_000, "invalid group threshold")
    require(max_p95_ratio is None or (type(max_p95_ratio) in (int, float) and
            0 < max_p95_ratio <= 1e6), "invalid latency ratio limit")
    require(Path(baseline).resolve() != Path(candidate).resolve(), "use distinct run directories")
    tasks, gold, identity = task_protocol(data, split)
    a, a_out, a_stats, a_times, a_profile = read_bundle(baseline, tasks, gold, identity, split)
    b, b_out, b_stats, b_times, b_profile = read_bundle(candidate, tasks, gold, identity, split)
    for field in ("engine", "model", "model_identity", "source_commit", "protocol", "cohort"):
        require(a[field] == b[field], f"paired runs differ in {field}")
    require(a_profile == b_profile, "paired runs differ in their Qwen serving profile or smoke fixtures")
    require(purpose in ("portability", "replay"), "unrecognized comparison purpose")
    if purpose == "portability":
        require(a["mode"] == b["mode"] == "accelerator" and
                {backend_for(a["device"]), backend_for(b["device"])} == {"ascend", "cuda"},
                "portability requires distinct Ascend and CUDA accelerator evidence")
    elif a["mode"] == "accelerator" or b["mode"] == "accelerator":
        raise ValueError("use the portability gate for accelerator evidence")
    reasons = []
    if identity["groups"] < min_groups:
        reasons.append("cohort contains too few independent task groups")
    for role, stats in (("baseline", a_stats), ("candidate", b_stats)):
        overall = stats["overall"]
        counts = overall["statuses"]
        if counts["missing"] or counts["error"]:
            reasons.append(f"{role} has incomplete inference results")
        if overall["accuracy"] < min_accuracy:
            reasons.append(f"{role} misses the minimum accuracy")
        if overall["verifier_coverage"] < min_coverage:
            reasons.append(f"{role} misses the minimum verifier coverage")
    pair = compare_models(tasks, a_out, b_out)
    if pair["overall"]["accuracy_delta"] < -max_accuracy_drop - 1e-12:
        reasons.append("candidate accuracy regression exceeds the configured limit")
    for label, slice_ in pair["by_family"].items():
        if slice_["accuracy_delta"] < -max_slice_drop - 1e-12:
            reasons.append(f"candidate regression exceeds the configured limit for {label}")
    perf = None
    if set(a_times) == set(b_times) == set(tasks):
        p_a, p_b = p95(list(a_times.values())), p95(list(b_times.values()))
        perf = {"requests": len(tasks), "baseline_p95_ms": p_a, "candidate_p95_ms": p_b,
                "candidate_to_baseline": p_b / p_a, "boundary": "serial end-to-end non-streaming requests"}
        if max_p95_ratio is not None and perf["candidate_to_baseline"] > max_p95_ratio:
            reasons.append("candidate p95 ratio exceeds the configured limit")
    elif max_p95_ratio is not None:
        reasons.append("complete timing evidence is required for the p95 threshold")
    return {"schema_version": SCHEMA, "passed": not reasons, "reasons": reasons, "purpose": purpose,
            "cohort": a["cohort"], "split": split, "task_identity": identity,
            "baseline_record_sha256": serial_hash(a), "candidate_record_sha256": serial_hash(b),
            "device_pair": [a["device"], b["device"]], "comparison": pair, "latency": perf,
            "thresholds": {"min_accuracy": min_accuracy, "min_coverage": min_coverage,
                           "max_accuracy_drop": max_accuracy_drop, "max_slice_drop": max_slice_drop,
                           "min_groups": min_groups, "max_p95_ratio": max_p95_ratio},
            "scope": "artifact consistency and measured cohort only; hardware reports are not cryptographic attestations"}
