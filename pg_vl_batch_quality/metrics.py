"""Strict verification, execution diagnostics, and paired comparisons."""

from collections import Counter
from math import ceil, isfinite

from pg_eval.compare import compare_models
from pg_eval.verify import media_kind, score_predictions, summarize

_STATES = ("pending", "running", "retry", "succeeded", "failed", "uncertain", "missing")
_VERIFIER_TEXT_LIMIT = 16384


def _fraction(value, name):
    if type(value) not in (int, float) or not 0 <= value <= 1 or not isfinite(value):
        raise ValueError(f"{name} must be between 0 and 1")


def _nearest_rank(sorted_values, quantile):
    return sorted_values[ceil(quantile * len(sorted_values)) - 1] if sorted_values else None


def latency_summary(values):
    ordered = sorted(values)
    return {
        "samples": len(ordered),
        "p50_ms": _nearest_rank(ordered, 0.50),
        "p95_ms": _nearest_rank(ordered, 0.95),
        "p99_ms": _nearest_rank(ordered, 0.99),
    }


def _successful_stop(row):
    return row is not None and row["status"] == "succeeded" and row["result"]["finish_reason"] == "stop"


def _response_rows(ids, rows):
    predictions = {}
    for ident in ids:
        row = rows.get(ident)
        if row is None:
            continue
        if _successful_stop(row):
            text = row["result"]["text"]
            # Match the normal pg_eval prediction budget. Keep an oversized
            # but completed transport response in batch latency diagnostics.
            predictions[ident] = {"id": ident, "text": text if len(text) <= _VERIFIER_TEXT_LIMIT else ""}
        else:
            reason = "non_stop_completion" if row["status"] == "succeeded" else row["status"]
            predictions[ident] = {"id": ident, "error": reason}
    return predictions


def _slice(tasks, outcomes, rows):
    counts = Counter()
    failures = Counter()
    statuses = Counter()
    attempts = retried = 0
    latencies = []
    for ident in tasks:
        row = rows.get(ident)
        if row is None:
            counts["missing"] += 1
            continue
        counts[row["status"]] += 1
        attempts += row["attempts"]
        retried += row["attempts"] > 1
        if row["error"]:
            failures[row["error"]["code"]] += 1
            if row["error"]["http_status"] is not None:
                statuses[str(row["error"]["http_status"])] += 1
        if _successful_stop(row):
            latencies.append(row["result"]["latency_ms"])
            if len(row["result"]["text"]) > _VERIFIER_TEXT_LIMIT:
                failures["answer_exceeds_verifier_limit"] += 1
        elif row["status"] == "succeeded":
            failures["non_stop_completion"] += 1

    count = len(tasks)
    latency = latency_summary(latencies)
    latency["coverage"] = len(latencies) / count
    elapsed = latency_summary(rows[i]["elapsed_ms"] for i in tasks if "elapsed_ms" in rows.get(i, {}))
    elapsed["coverage"] = elapsed["samples"] / count
    elapsed["interrupted"] = sum(rows.get(i, {}).get("timing", {}).get("interrupted", False) for i in tasks)
    return {
        "quality": summarize(tasks, outcomes)["overall"],
        "operation": {
            "states": {status: counts[status] for status in _STATES},
            "results_coverage": (count - counts["missing"]) / count,
            "stop_completion_rate": len(latencies) / count,
            "attempts": attempts,
            "jobs_with_multiple_attempts": retried,
            "latest_error_codes": dict(sorted(failures.items())),
            "latest_http_statuses": dict(sorted(statuses.items())),
            "successful_stop_latency": latency,
            "end_to_end": elapsed,
        },
    }


def rollup(tasks, gold, rows):
    """Measure scoring accuracy against all expected IDs, including missing records."""
    outcomes = score_predictions(tasks, gold, _response_rows(tasks, rows))
    result = _slice(tasks, outcomes, rows)
    result["quality"] = summarize(tasks, outcomes)
    result["by_modality"] = {}
    for modality in ("image", "video"):
        subset = {ident: task for ident, task in tasks.items() if media_kind(task) == modality}
        if subset:
            result["by_modality"][modality] = _slice(subset, outcomes, rows)
    return result, outcomes


def _paired_latency(task_ids, baseline, candidate):
    ids = [ident for ident in task_ids if _successful_stop(baseline.get(ident)) and _successful_stop(candidate.get(ident))]
    previous = latency_summary(baseline[ident]["result"]["latency_ms"] for ident in ids)
    current = latency_summary(candidate[ident]["result"]["latency_ms"] for ident in ids)
    baseline_p95 = previous["p95_ms"]
    candidate_p95 = current["p95_ms"]
    ratio = candidate_p95 / baseline_p95 if baseline_p95 else None
    return {
        "tasks": len(task_ids),
        "matched_stop_completions": len(ids),
        "matched_fraction": len(ids) / len(task_ids),
        "baseline": previous,
        "candidate": current,
        "p95_ratio": ratio if ratio is not None and isfinite(ratio) else None,
    }


def _paired_wall(tasks, baseline, candidate, quality):
    """Keep terminal failures in timings, but never reward a faster failed response."""
    old, old_scores = baseline
    new, new_scores = candidate
    ids = [i for i in tasks if "elapsed_ms" in old.get(i, {}) and "elapsed_ms" in new.get(i, {})]
    a = latency_summary(old[i]["elapsed_ms"] for i in ids)
    b = latency_summary(new[i]["elapsed_ms"] for i in ids)
    reasons = []
    if len(ids) != len(tasks):
        reasons.append("incomplete paired wall times")
    if ids and old[ids[0]]["timing"]["policy"] != new[ids[0]]["timing"]["policy"]:
        reasons.append("different run policies")
    if any(row["timing"]["interrupted"] for i in ids for row in (old[i], new[i])):
        reasons.append("interrupted attempts")
    if any(row["elapsed_ms"] <= 0 for i in ids for row in (old[i], new[i])):
        reasons.append("insufficient clock resolution")
    if any(not _successful_stop(row) for i in ids for row in (old[i], new[i])):
        reasons.append("failed or non-stop requests")
    if quality["groups"] < 2:
        reasons.append("fewer than two independent task groups")
    if not quality["candidate_accuracy"] and not quality["baseline_accuracy"]:
        reasons.append("neither run solved a task")
    improved = None
    if not reasons:
        delta = quality["accuracy_delta"]
        improved = (delta >= 0 and b["p50_ms"] <= a["p50_ms"] and b["p95_ms"] <= a["p95_ms"]
                    and (delta > 0 or b["p50_ms"] < a["p50_ms"] or b["p95_ms"] < a["p95_ms"]))
    return {
        "tasks": len(tasks), "matched_terminal": len(ids), "matched_fraction": len(ids) / len(tasks),
        "baseline": a, "candidate": b, "p95_ratio": b["p95_ms"] / a["p95_ms"] if a["p95_ms"] else None,
        "paired_delta": latency_summary(new[i]["elapsed_ms"] - old[i]["elapsed_ms"] for i in ids),
        "quality_regression_ordinals": sorted(
            old[i]["ordinal"] for i in tasks
            if old_scores[i]["status"] == "correct" and new_scores[i]["status"] != "correct"
        ),
        "slower_tasks": sum(new[i]["elapsed_ms"] > old[i]["elapsed_ms"] for i in ids),
        "pareto_improvement": improved, "inconclusive_reasons": reasons,
    }


def compare(tasks, baseline, candidate, *, resamples=2000, seed=42):
    """Compare on identical task groups and paired successful request timings."""
    baseline_rows, baseline_outcomes = baseline
    candidate_rows, candidate_outcomes = candidate
    paired = compare_models(tasks, baseline_outcomes, candidate_outcomes, resamples=resamples, seed=seed)
    paired["latency"] = _paired_latency(tasks, baseline_rows, candidate_rows)
    paired["end_to_end"] = _paired_wall(tasks, baseline, candidate, paired["overall"])
    paired["by_modality"] = {}
    for modality in ("image", "video"):
        subset = {ident: task for ident, task in tasks.items() if media_kind(task) == modality}
        if subset:
            paired["by_modality"][modality] = {
                "quality": compare_models(
                    subset, {ident: baseline_outcomes[ident] for ident in subset},
                    {ident: candidate_outcomes[ident] for ident in subset}, resamples=resamples, seed=seed,
                )["overall"],
                "latency": _paired_latency(subset, baseline_rows, candidate_rows),
            }
            section = paired["by_modality"][modality]
            section["end_to_end"] = _paired_wall(subset, baseline, candidate, section["quality"])
    return paired


def acceptance(report, *, min_accuracy=None, min_stop_rate=None, max_accuracy_drop=None, max_p95_ratio=None):
    for name, threshold in (("min_accuracy", min_accuracy), ("min_stop_rate", min_stop_rate),
                            ("max_accuracy_drop", max_accuracy_drop)):
        if threshold is not None:
            _fraction(threshold, name)
    if max_p95_ratio is not None and (
            type(max_p95_ratio) not in (int, float) or not isfinite(max_p95_ratio) or max_p95_ratio <= 0):
        raise ValueError("max_p95_ratio must be positive and finite")
    paired = report.get("paired")
    if (max_accuracy_drop is not None or max_p95_ratio is not None) and paired is None:
        raise ValueError("Paired thresholds require a baseline export")
    reasons = []
    candidate = report["candidate"]
    if min_accuracy is not None and candidate["quality"]["overall"]["accuracy"] < min_accuracy:
        reasons.append("candidate accuracy below threshold")
    if min_stop_rate is not None and candidate["operation"]["stop_completion_rate"] < min_stop_rate:
        reasons.append("candidate stop completion rate below threshold")
    if max_accuracy_drop is not None and paired["overall"]["accuracy_delta"] + max_accuracy_drop < -1e-12:
        reasons.append("paired accuracy drop exceeds threshold")
    if max_p95_ratio is not None:
        latency = paired["latency"]
        ratio = latency["p95_ratio"]
        if latency["matched_stop_completions"] != latency["tasks"] or ratio is None:
            reasons.append("p95 gate requires complete paired timings and a finite ratio based on a positive baseline p95")
        elif ratio > max_p95_ratio:
            reasons.append("candidate p95 ratio exceeds threshold")
    thresholds = {"min_accuracy": min_accuracy, "min_stop_rate": min_stop_rate,
                  "max_accuracy_drop": max_accuracy_drop, "max_p95_ratio": max_p95_ratio}
    return {
        "passed": not reasons if any(value is not None for value in thresholds.values()) else None,
        "reasons": reasons,
        "thresholds": thresholds,
    }
