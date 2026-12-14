"""Generate gold-free manifests and audit matching exported runs offline."""

import os
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from pg_eval.verify import load_gold, load_tasks, media_kind
from pg_vl_batch.manifest import load, stable

from .metrics import acceptance, compare, rollup
from .records import digest_object, load_export


@contextmanager
def private_output(path):
    """Publish an owner-only file atomically without replacing an existing name."""
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    descriptor, temporary = tempfile.mkstemp(prefix=".pg-vl-quality-", dir=path.parent)
    temp = Path(temporary)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            yield stream, temp
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temp, path, follow_symlinks=False)
    finally:
        temp.unlink(missing_ok=True)


def _load_data(root, split, family):
    all_tasks = load_tasks(root, splits=(split,))
    tasks = {ident: task for ident, task in all_tasks.items() if family is None or task["family"] == family}
    if not tasks:
        raise ValueError(f"no tasks match split {split} and family {family}")
    return tasks, all_tasks


def _plan(manifest, tasks):
    requests, manifest_sha = load(Path(manifest))
    if {request.id for request in requests} != set(tasks):
        raise ValueError("batch manifest must cover exactly the selected holdout task IDs")
    expected = {}
    for ordinal, request in enumerate(requests):
        task = tasks[request.id]
        kind = media_kind(task)
        want = (kind, task[kind], task["sha256"])
        if request.prompt != task["prompt"] or len(request.media) != 1:
            raise ValueError(f"{request.id}: prompt or media count differs from the evaluation task")
        asset = request.media[0]
        if (asset.kind, asset.path, asset.sha256) != want:
            raise ValueError(f"{request.id}: media kind, path, or SHA-256 differs from the evaluation task")
        expected[request.id] = {
            "ordinal": ordinal, "modalities": request.modalities, "request_sha256": request.sha256,
        }
    return {
        "requests": expected, "manifest_sha256": manifest_sha,
        "max_tokens_values": sorted({request.max_tokens for request in requests}),
    }


def prepare(data, output, *, split, family=None, max_tokens=64):
    """Prepare a runner manifest from exactly one model-facing evaluation split."""
    tasks, _ = _load_data(data, split, family)
    if type(max_tokens) is not int or not 1 <= max_tokens <= 4096:
        raise ValueError("max_tokens must be an integer from 1 to 4096")
    with private_output(output) as (stream, temp):
        for task in tasks.values():
            kind = media_kind(task)
            row = {"version": 1, "id": task["id"], "prompt": task["prompt"], "max_tokens": max_tokens,
                   "media": [{"kind": kind, "path": task[kind], "sha256": task["sha256"]}]}
            stream.write(stable(row) + b"\n")
        # Use the runner's own parser to reject any unusable manifest before publication.
        stream.flush()
        plan = _plan(temp, tasks)
    return {
        "version": 1, "split": split, "family": family, "tasks": len(tasks),
        "by_modality": dict(sorted(Counter(media_kind(task) for task in tasks.values()).items())),
        "manifest_sha256": plan["manifest_sha256"],
    }


def report(data, manifest, candidate, *, split, family=None, baseline=None, resamples=2000,
           expect_candidate_model=None, expect_baseline_model=None,
           min_accuracy=None, min_stop_rate=None, max_accuracy_drop=None, max_p95_ratio=None):
    if expect_baseline_model is not None and baseline is None:
        raise ValueError("--expect-baseline-model requires --baseline")
    tasks, all_tasks = _load_data(data, split, family)
    plan = _plan(manifest, tasks)
    # Gold is used exclusively by the offline scorer. Reuse the reference
    # loader to reject missing/incompatible gold before assigning any scores.
    loaded_gold = load_gold(data, all_tasks, splits=(split,))
    gold = {ident: loaded_gold[ident] for ident in tasks}
    candidate_rows, candidate_source = load_export(candidate, plan)
    if expect_candidate_model is not None and candidate_source["model"] != expect_candidate_model:
        raise ValueError("candidate export does not report the expected model ID")
    candidate_run, candidate_outcomes = rollup(tasks, gold, candidate_rows)
    result = {
        "version": 1, "split": split, "family": family,
        "identity": {
            "manifest_sha256": plan["manifest_sha256"], "tasks_sha256": digest_object(tasks),
            "references_sha256": digest_object(gold), "max_tokens_values": plan["max_tokens_values"],
        },
        "cohort": {"tasks": len(tasks), "groups": len({task["group"] for task in tasks.values()})},
        "candidate": {"export": candidate_source, **candidate_run},
        "latency_scope": "Final successful stop response only. HTTP, service queue, generation, and response body.",
        "timing_excludes": "Media preparation, local dispatch wait, previous attempts, and backoff.",
        "end_to_end_scope": "UTC first reservation to success or failure, including retries and backoff. "
                            "Excludes initial queueing. Descriptive cohort comparison only.",
        "evidence_scope": "Offline batch diagnostics. The exports do not attest device placement or model revision.",
    }
    if baseline is not None:
        baseline_rows, baseline_source = load_export(baseline, plan)
        if expect_baseline_model is not None and baseline_source["model"] != expect_baseline_model:
            raise ValueError("baseline export does not report the expected model ID")
        baseline_run, baseline_outcomes = rollup(tasks, gold, baseline_rows)
        result["baseline"] = {"export": baseline_source, **baseline_run}
        result["paired"] = compare(
            tasks, (baseline_rows, baseline_outcomes), (candidate_rows, candidate_outcomes), resamples=resamples,
        )
    result["gate"] = acceptance(
        result, min_accuracy=min_accuracy, min_stop_rate=min_stop_rate,
        max_accuracy_drop=max_accuracy_drop, max_p95_ratio=max_p95_ratio,
    )
    return result
