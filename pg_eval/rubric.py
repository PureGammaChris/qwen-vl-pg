"""Track task acceptance and task reviewer agreement on fixed criteria."""

import math
from collections import Counter, defaultdict

CRITERIA = ("correctness", "verifiable", "leakage_free", "difficulty", "clarity")


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _wilson(success, n):
    if n == 0:
        return None
    z = 1.959963984540054
    rate = success / n
    factor = 1 + z**2 / n
    middle = (rate + z**2 / (2 * n)) / factor
    half = z * math.sqrt(rate * (1 - rate) / n + z**2 / (4 * n**2)) / factor
    return [max(0, middle - half), min(1, middle + half)]


def _agreement(a, b):
    n = len(a)
    if n == 0:
        return {"paired": 0, "observed": None, "kappa": None, "confusion": None}
    counts = Counter(zip(a, b))
    p = (counts[True, True] + counts[False, False]) / n
    rate_a, rate_b = sum(a) / n, sum(b) / n
    expected = rate_a * rate_b + (1 - rate_a) * (1 - rate_b)
    return {
        "paired": n, "observed": p,
        "kappa": (p - expected) / (1 - expected) if expected < 1 else None,
        "confusion": {
            "both_pass": counts[True, True], "both_fail": counts[False, False],
            "a_pass_only": counts[True, False], "b_pass_only": counts[False, True],
        },
    }


def review_report(tasks, rows, rater_a, rater_b, *, family=None):
    """Validate all reviews in the split before selecting a task family."""
    _check(rater_a != rater_b, "Use distinct rater IDs")
    reviewers = defaultdict(dict)
    roles = {}
    for row in rows:
        _check(set(row) == {"id", "rater", "kind", "criteria", "reason"}, "Invalid review fields")
        item_id, name, kind = row["id"], row["rater"], row["kind"]
        _check(isinstance(item_id, str) and item_id in tasks, f"Unknown reviewed task {item_id!r}")
        _check(isinstance(name, str) and 1 <= len(name.strip()) <= 100, "Invalid rater")
        _check(kind in ("human", "judge"), f"Invalid rater kind for {name}")
        _check(roles.setdefault(name, kind) == kind, f"Inconsistent rater kind for {name}")
        _check(item_id not in reviewers[name], f"Duplicate review {name}/{item_id}")
        criteria = row["criteria"]
        _check(isinstance(criteria, dict) and set(criteria) == set(CRITERIA), f"Invalid criteria for {name}/{item_id}")
        _check(all(type(value) is bool for value in criteria.values()), f"Criteria must be booleans for {name}/{item_id}")
        reason = row["reason"]
        _check(isinstance(reason, str) and len(reason) <= 1000, "Invalid review reason")
        _check(all(criteria.values()) or bool(reason.strip()), f"Rejected task requires reason for {name}/{item_id}")
        reviewers[name][item_id] = criteria

    if family is not None:
        tasks = {key: task for key, task in tasks.items() if task["family"] == family}
        reviewers = {
            name: {key: review for key, review in reviews.items() if key in tasks}
            for name, reviews in reviewers.items()
            if not tasks.keys().isdisjoint(reviews)
        }
    _check(rater_a in reviewers and rater_b in reviewers, "Both raters need at least one review in the selection")
    by_rater = {}
    for name, reviews in sorted(reviewers.items()):
        passed = sum(all(criteria.values()) for criteria in reviews.values())
        by_rater[name] = {
            "kind": roles[name], "reviews": len(reviews), "review_coverage": len(reviews) / len(tasks),
            "accepted": passed, "accept_rate": passed / len(reviews),
            "descriptive_wilson_95_ci": _wilson(passed, len(reviews)),
            "rejections_by_criterion": {
                criterion: sum(not values[criterion] for values in reviews.values()) for criterion in CRITERIA
            },
        }
    overlap = sorted(set(reviewers[rater_a]) & set(reviewers[rater_b]))
    a, b = [reviewers[rater_a][item_id] for item_id in overlap], [reviewers[rater_b][item_id] for item_id in overlap]
    return {
        "by_rater": by_rater, "rater_a": rater_a, "rater_b": rater_b,
        "rater_kinds": [roles[rater_a], roles[rater_b]],
        "acceptance_agreement": _agreement([all(x.values()) for x in a], [all(x.values()) for x in b]),
        "by_criterion_agreement": {
            key: _agreement([x[key] for x in a], [x[key] for x in b]) for key in CRITERIA
        },
    }
