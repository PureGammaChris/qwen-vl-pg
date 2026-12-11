"""Prepare verified train-only calibration and assistant-response fixtures."""

import hashlib
import json
import math
import re
import shutil
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from pg_eval.verify import check_answer, image_path, load_gold, load_predictions, load_tasks

_SHA = re.compile(r"[0-9a-f]{64}")
_COMMIT = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")


class TeacherAcceptanceError(ValueError):
    """Curation completed but did not meet requirements for a training export."""

    def __init__(self, reasons, report):
        super().__init__("Teacher export declined: " + "; ".join(reasons))
        self.reasons = reasons
        self.report = report


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n",
                          encoding="utf-8")


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")


@contextmanager
def new_output_dir(output):
    """Stage all output together. Existing outputs are left unchanged."""
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pg-vl-", dir=output.parent) as work:
        payload = Path(work) / "payload"
        payload.mkdir(mode=0o700)
        yield payload
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        payload.rename(output)


def require_fraction(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1]")


def require_revision(value):
    if not isinstance(value, str) or not _COMMIT.fullmatch(value):
        raise ValueError("Use an immutable lowercase 40- or 64-character hexadecimal artifact revision")


def split_tasks(root, split):
    # Validate all task manifests once for cross-split groups and image hashes.
    # Gold labels are only loaded for the one explicitly authorized split.
    tasks = load_tasks(root)
    result = {key: item for key, item in tasks.items() if item["split"] == split}
    if not result:
        raise ValueError(f"Missing or empty {split} tasks")
    return result


def task_digest(tasks):
    blob = json.dumps(sorted(tasks.values(), key=lambda row: row["id"]),
                      ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def image_training_tasks(tasks):
    selected = {key: item for key, item in tasks.items() if item.get("image")}
    if not selected:
        raise ValueError("No single-image training tasks")
    return selected


def _select_calibration(tasks, limit):
    # Select one representative per latent group and alternate strata.
    groups = defaultdict(list)
    for task in tasks.values():
        groups[task["group"]].append(task)
    strata = defaultdict(deque)
    for group in sorted(groups):
        task = min(groups[group], key=lambda row: row["id"])
        strata[(task["family"], task["difficulty"])].append(task)
    selected = []
    while len(selected) < limit and any(strata.values()):
        for key in sorted(strata):
            if strata[key] and len(selected) < limit:
                selected.append(strata[key].popleft())
    return selected


def prepare_calibration(root, output, *, limit=30, min_groups=3):
    if type(limit) is not int or type(min_groups) is not int or not 1 <= min_groups <= limit <= 512:
        raise ValueError("Require 1 <= min_groups <= limit <= 512")
    train = image_training_tasks(split_tasks(root, "train"))
    selected = _select_calibration(train, limit)
    if len(selected) < min_groups:
        raise ValueError(f"Only {len(selected)} distinct training groups, need {min_groups}")
    index = []
    metadata = []
    with new_output_dir(output) as destination:
        for item in selected:
            name = item["id"] + ".png"
            shutil.copyfile(image_path(root, item), destination / name)
            if file_sha(destination / name) != item["sha256"]:
                raise ValueError(f"{item['id']}: copied image hash differs from its manifest")
            index.append({"image": name, "text": item["prompt"]})
            metadata.append({"id": item["id"], "file": name, "group": item["group"],
                             "family": item["family"], "sha256": item["sha256"]})
        dataset_index = destination / "calib_data.jsonl"
        write_jsonl(dataset_index, index)
        report = {"schema": 1, "split": "train", "source_tasks_sha256": task_digest(train),
                  "index_sha256": file_sha(dataset_index), "samples": metadata}
        # This hidden report has a .meta suffix so it is not read by ModelSlim's image-directory loader.
        write_json(destination / ".calibration.meta", report)
    return report


def _canonical_response(family, response):
    cleaned = response.strip()
    if family == "spatial":
        return cleaned.casefold()
    if family == "grounding":
        return json.dumps(json.loads(cleaned), separators=(",", ":"))
    return cleaned


def curate_teacher(root, predictions, output, *, teacher_model, teacher_revision,
                   minimum_iou=0.9, min_accept_rate=0.5, min_family_accept_rate=0.0,
                   require_complete_groups=False, expected_tasks_sha256=None):
    """Filter typed teacher responses and emit training-compatible JSONL."""
    if not isinstance(teacher_model, str) or not teacher_model.strip():
        raise ValueError("Provide a teacher model identifier")
    require_revision(teacher_revision)
    require_fraction(minimum_iou, "minimum_iou")
    require_fraction(min_accept_rate, "min_accept_rate")
    require_fraction(min_family_accept_rate, "min_family_accept_rate")
    if minimum_iou < 0.5:
        raise ValueError("minimum_iou cannot be below the verifier's 0.5 floor")
    all_train = split_tasks(root, "train")
    train = image_training_tasks(all_train)
    tasks_sha256 = task_digest(train)
    if expected_tasks_sha256 is not None and tasks_sha256 != expected_tasks_sha256:
        raise ValueError("Training task snapshot changed since collection")
    # Snapshot the only two inputs whose exact bytes need to match the
    # recorded digest. Reference answers are only opened here, during curation.
    with TemporaryDirectory(prefix="pg-teacher-") as work:
        snapshot = Path(work) / "teacher.jsonl"
        shutil.copyfile(predictions, snapshot)
        prediction_digest = file_sha(snapshot)
        rows = load_predictions(snapshot, train)
        gold_snapshot = Path(work) / "gold-train.jsonl"
        shutil.copyfile(Path(root) / gold_snapshot.name, gold_snapshot)
        gold_digest = file_sha(gold_snapshot)
        gold = load_gold(work, all_train, splits=("train",))
    accepted = []
    counts = Counter()
    family_outcomes = defaultdict(Counter)
    grouped = defaultdict(list)
    outcomes = {}
    for item_id, item in train.items():
        row = rows.get(item_id)
        response = row.get("text") if row else None
        if row is None:
            status = "missing"
        elif response is None:
            status = "error"
        else:
            status, iou = check_answer(item["family"], response, gold[item_id])
            if status == "correct" and iou is not None and iou < minimum_iou:
                status = "insufficient_iou"
        grouped[item["group"]].append(item_id)
        outcomes[item_id] = status
    complete_groups = {group for group, ids in grouped.items()
                       if all(outcomes[item_id] == "correct" for item_id in ids)}
    for item_id, item in sorted(train.items()):
        status = outcomes[item_id]
        if status == "correct" and require_complete_groups and item["group"] not in complete_groups:
            status = "incomplete_group"
        counts[status] += 1
        family_outcomes[item["family"]][status] += 1
        if status == "correct":
            accepted.append({"id": item_id, "split": "train", "group_id": item["group"],
                             "images": [item["image"]], "prompt": item["prompt"],
                             "response": _canonical_response(item["family"], rows[item_id]["text"])})
    rate = len(accepted) / len(train)
    family_rates = {family: statuses["correct"] / sum(statuses.values())
                    for family, statuses in family_outcomes.items()}
    reasons = []
    if not accepted or rate < min_accept_rate:
        reasons.append(f"accepted {len(accepted)}/{len(train)} rows, below acceptance gate {min_accept_rate:g}")
    for family, family_rate in sorted(family_rates.items()):
        if family_rate < min_family_accept_rate:
            reasons.append(f"{family} accept rate {family_rate:g} below {min_family_accept_rate:g}")
    report = {
        "schema": 1,
        "method": "verified sequence-level response distillation",
        "split": "train",
        "teacher_model": teacher_model,
        "teacher_revision": teacher_revision,
        "teacher_predictions_sha256": prediction_digest,
        "source_tasks_sha256": tasks_sha256,
        "source_train_gold_sha256": gold_digest,
        "excluded_nonimage_tasks": len(all_train) - len(train),
        "accept_rate": rate, "counts": dict(counts), "minimum_iou": minimum_iou,
        "min_accept_rate": min_accept_rate, "min_family_accept_rate": min_family_accept_rate,
        "require_complete_groups": require_complete_groups,
        "complete_groups": len(complete_groups), "groups": len(grouped),
        "by_family": {family: dict(statuses) for family, statuses in family_outcomes.items()},
        "accept_rate_by_family": family_rates,
    }
    if reasons:
        raise TeacherAcceptanceError(reasons, report)
    with new_output_dir(output) as destination:
        manifest = destination / "train.jsonl"
        write_jsonl(manifest, accepted)
        report["training_manifest_sha256"] = file_sha(manifest)
        write_json(destination / "provenance.json", report)
    return report
