"""Pair scores on identical items and treat related scenes as clusters."""

import math
import random
from collections import Counter


def _correct(outcomes, item_id):
    return int(outcomes[item_id]["status"] == "correct")


def _percentile(ordered, fraction):
    position = (len(ordered) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _paired(tasks, baseline, candidate, resamples, seed):
    cross = Counter()
    clusters = {}
    for item_id, task in tasks.items():
        a, b = _correct(baseline, item_id), _correct(candidate, item_id)
        cross[a, b] += 1
        counts = clusters.setdefault(task["group"], [0, 0])
        counts[0] += b - a
        counts[1] += 1
    groups = list(clusters.values())
    change = sum(delta for delta, _ in groups)
    interval = None
    if len(groups) >= 2:
        rng = random.Random(seed)
        draws = []
        for _ in range(resamples):
            sample = rng.choices(groups, k=len(groups))
            draws.append(sum(delta for delta, _ in sample) / sum(size for _, size in sample))
        draws.sort()
        interval = [_percentile(draws, 0.025), _percentile(draws, 0.975)]

    # Paired group sign permutation. Zero deltas do not affect the statistic.
    val = Counter({0: 1})
    for delta, _ in groups:
        if delta == 0:
            continue
        distribution = Counter()
        for score, ways in val.items():
            distribution[score + delta] += ways
            distribution[score - delta] += ways
        val = distribution
    p_value = sum(ways for score, ways in val.items() if abs(score) >= abs(change)) / sum(val.values())
    return {
        "items": len(tasks), "groups": len(groups),
        "baseline_accuracy": (cross[1, 0] + cross[1, 1]) / len(tasks),
        "candidate_accuracy": (cross[0, 1] + cross[1, 1]) / len(tasks),
        "accuracy_delta": change / len(tasks),
        "bootstrap_95_ci": interval, "cluster_sign_permutation_p_two_sided": p_value,
        "baseline_only": cross[1, 0], "candidate_only": cross[0, 1],
        "both_correct": cross[1, 1], "both_failed": cross[0, 0],
    }


def compare_models(tasks, baseline_outcomes, candidate_outcomes, *, resamples=2000, seed=42):
    if not tasks or set(tasks) != set(baseline_outcomes) or set(tasks) != set(candidate_outcomes):
        raise ValueError("Comparison requires nonempty, identical task IDs")
    if type(resamples) is not int or not 100 <= resamples <= 10000:
        raise ValueError("Bootstrap repetitions must be in [100, 10000]")
    result = {
        "overall": _paired(tasks, baseline_outcomes, candidate_outcomes, resamples, seed),
        "by_family": {}, "by_difficulty": {}, "bootstrap_resamples": resamples, "seed": seed,
    }
    for field in ("family", "difficulty"):
        for label in sorted({task[field] for task in tasks.values()}):
            subset = {item_id: task for item_id, task in tasks.items() if task[field] == label}
            result[f"by_{field}"][label] = _paired(subset, baseline_outcomes, candidate_outcomes, resamples, seed)
    return result


def _pearson(a, b):
    a_avg, b_avg = sum(a) / len(a), sum(b) / len(b)
    cross = sum((x - a_avg) * (y - b_avg) for x, y in zip(a, b))
    squares = sum((x - a_avg)**2 for x in a) * sum((y - b_avg)**2 for y in b)
    return cross / math.sqrt(squares) if squares > 0 else None


def item_panel(tasks, model_outcomes):
    """Inspect item difficulty and corrected discrimination across model runs."""
    if len(model_outcomes) < 2 or not tasks or any(set(tasks) != set(outcomes) for outcomes in model_outcomes):
        raise ValueError("Item panel requires at least two runs on identical tasks")
    ids_by_group = {}
    for item_id, task in tasks.items():
        ids_by_group.setdefault(task["group"], []).append(item_id)
    totals = [sum(_correct(outcomes, item_id) for item_id in tasks) for outcomes in model_outcomes]
    result = []
    for item_id, task in tasks.items():
        group_ids = ids_by_group[task["group"]]
        current = [_correct(outcomes, item_id) for outcomes in model_outcomes]
        rest = [
            total - sum(_correct(outcomes, group_item) for group_item in group_ids)
            for total, outcomes in zip(totals, model_outcomes)
        ]
        result.append(
            dict(
                id=item_id, runs=len(model_outcomes), difficulty=task["difficulty"], family=task["family"],
                fraction_correct=sum(current) / len(current),
                point_biserial_leave_group_out=_pearson(current, rest) if len(current) >= 4 else None,
            )
        )
    return result
