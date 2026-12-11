"""Evaluate paired candidate regressions on the same validated held-out tasks."""

import math
from pathlib import Path

from pg_eval.compare import compare_models
from pg_eval.verify import index_rows, load_gold, load_predictions, read_jsonl, score_predictions, summarize

from .data import file_sha, require_fraction, split_tasks, task_digest


def _timings(path, tasks):
    items = index_rows(read_jsonl(path), path)
    if set(items) != set(tasks):
        raise ValueError(f"{path}: timing IDs must match the entire evaluation split")
    values = []
    for item_id, row in items.items():
        raw = row.get("latency_ms")
        if type(raw) not in (int, float) or not 0 < raw < 1e12 or not math.isfinite(raw):
            raise ValueError(f"{path}: invalid latency for {item_id}")
        values.append(float(raw))
    ordered = sorted(values)
    return {"p50_ms": ordered[math.ceil(0.50 * len(values)) - 1],
            "p95_ms": ordered[math.ceil(0.95 * len(values)) - 1], "n": len(values)}


def release_gate(root, baseline, candidate, *, split="dev", max_accuracy_drop=0.02, max_slice_drop=0.05,
                 min_accuracy=0.5, min_coverage=0.9, baseline_timings=None, candidate_timings=None,
                 max_p95_ratio=None):
    if split not in ("dev", "test"):
        raise ValueError("Only dev and test are permitted for a quality gate")
    for name, value in [("max_accuracy_drop", max_accuracy_drop), ("max_slice_drop", max_slice_drop),
                        ("min_accuracy", min_accuracy), ("min_coverage", min_coverage)]:
        require_fraction(value, name)
    if (baseline_timings is None) != (candidate_timings is None):
        raise ValueError("Both timing files are required for a paired latency comparison")
    if max_p95_ratio is not None:
        if baseline_timings is None:
            raise ValueError("A p95 ratio threshold requires both timing files")
        if type(max_p95_ratio) not in (int, float) or not math.isfinite(max_p95_ratio) or max_p95_ratio <= 0:
            raise ValueError("max_p95_ratio must be a finite positive number")

    tasks = split_tasks(root, split)
    gold = load_gold(root, tasks, splits=(split,))
    paired = [score_predictions(tasks, gold, load_predictions(path, tasks)) for path in (baseline, candidate)]
    reference, variant = (summarize(tasks, result) for result in paired)
    reasons = []
    for name, report in (("baseline", reference), ("candidate", variant)):
        overall = report["overall"]
        if overall["statuses"]["missing"] or overall["statuses"]["error"]:
            reasons.append(f"{name} has missing predictions or transport errors")
        if overall["accuracy"] < min_accuracy:
            reasons.append(f"{name} accuracy below {min_accuracy:g}")
        if overall["verifier_coverage"] < min_coverage:
            reasons.append(f"{name} verifier coverage below {min_coverage:g}")
    tolerance = 1e-12
    if reference["overall"]["accuracy"] - variant["overall"]["accuracy"] > max_accuracy_drop + tolerance:
        reasons.append(f"overall accuracy drop exceeds {max_accuracy_drop:g}")
    for dimension in ("by_family", "by_difficulty"):
        for name, value in reference[dimension].items():
            if value["accuracy"] - variant[dimension][name]["accuracy"] > max_slice_drop + tolerance:
                reasons.append(f"{dimension}/{name} accuracy drop exceeds {max_slice_drop:g}")

    perf = None
    if baseline_timings:
        base = _timings(baseline_timings, tasks)
        quant = _timings(candidate_timings, tasks)
        ratio = quant["p95_ms"] / base["p95_ms"]
        perf = {"baseline": base, "candidate": quant, "candidate_to_baseline_p95": ratio,
                "baseline_timings_sha256": file_sha(baseline_timings),
                "candidate_timings_sha256": file_sha(candidate_timings)}
        if max_p95_ratio is not None and ratio > max_p95_ratio:
            reasons.append(f"p95 latency ratio exceeds {max_p95_ratio:g}")

    return {
        "schema": 1, "passed": not reasons, "reasons": reasons, "split": split,
        "method": "paired exact-verifier outcomes with point-estimate guardrails",
        "scope": "offline quality and optional latency checks; no hardware or production certification",
        "tasks_sha256": task_digest(tasks),
        "gold_manifest_sha256": file_sha(Path(root) / f"gold-{split}.jsonl"),
        "baseline_predictions_sha256": file_sha(baseline),
        "candidate_predictions_sha256": file_sha(candidate),
        "thresholds": {
            "max_accuracy_drop": max_accuracy_drop, "max_slice_drop": max_slice_drop,
            "min_accuracy": min_accuracy, "min_coverage": min_coverage, "max_p95_ratio": max_p95_ratio,
        },
        "comparison": compare_models(tasks, *paired),
        "latency": perf,
    }
