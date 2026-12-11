"""Validate image and video assets and verify typed multimodal answers."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from .fixtures import FAMILIES, LEVELS, SIZE, SPLIT_SIZES
from .video import normalize_order

_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}")
_OCR = re.compile(r"[0-9]{5}|[一-鿿]{2,6}")
_HASH = re.compile(r"[a-f0-9]{64}")
_PNG = b"\x89PNG\r\n\x1a\n"
_MAX_JSON_LINE = 1024 * 1024
_MAX_IMAGE = 8 * 1024 * 1024
_MAX_VIDEO = 16 * 1024 * 1024


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _object_pairs(pairs):
    output = {}
    for key, value in pairs:
        _require(key not in output, f"Duplicate JSON key {key!r}")
        output[key] = value
    return output


def _reject_constant(constant):
    raise ValueError(f"Invalid JSON constant {constant}")


def read_jsonl(path):
    path = Path(path)
    rows = []
    with path.open(encoding="utf-8") as file:
        line_no = 0
        while line := file.readline(_MAX_JSON_LINE + 1):
            line_no += 1
            try:
                _require(len(line) <= _MAX_JSON_LINE, "JSONL record too large")
                row = json.loads(line, object_pairs_hook=_object_pairs, parse_constant=_reject_constant)
                _require(isinstance(row, dict), "expected a JSON object")
                rows.append(row)
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"{path}:{line_no} {exc}") from exc
    return rows


def index_rows(rows, source):
    by_id = {}
    for row in rows:
        item_id = row.get("id")
        _require(isinstance(item_id, str) and _ID.fullmatch(item_id), f"{source}: invalid id {item_id!r}")
        _require(item_id not in by_id, f"{source}: duplicate id {item_id}")
        by_id[item_id] = row
    return by_id


def media_kind(item):
    kind = "video" if item.get("family") == "temporal" else "image"
    other = "image" if kind == "video" else "video"
    _require(kind in item and other not in item, f"{item['id']}: expected one {kind} asset")
    return kind


def media_path(root, item):
    root = Path(root).resolve()
    kind = media_kind(item)
    name = item[kind]
    _require(isinstance(name, str) and name and "\\" not in name, f"{item['id']}: invalid {kind} path")
    relative = Path(name)
    _require(not relative.is_absolute() and ".." not in relative.parts, f"{item['id']}: {kind} must be relative")
    path = (root / relative).resolve()
    _require(path.is_relative_to(root) and path.is_file(), f"{item['id']}: {kind} outside data root or missing")
    return path


def image_path(root, item):
    _require(media_kind(item) == "image", f"{item['id']}: expected an image task")
    return media_path(root, item)


def _verify_image(path, item):
    _require(path.stat().st_size <= _MAX_IMAGE, f"{item['id']}: image too large")
    with path.open("rb") as file:
        data = file.read(_MAX_IMAGE + 1)
    _require(len(data) <= _MAX_IMAGE, f"{item['id']}: image too large")
    header = data[16:24]
    _require(
        data.startswith(_PNG) and data[12:16] == b"IHDR" and len(header) == 8
        and int.from_bytes(header[:4], "big") == SIZE and int.from_bytes(header[4:], "big") == SIZE,
        f"{item['id']}: expected a {SIZE}x{SIZE} PNG header",
    )
    _require(hashlib.sha256(data).hexdigest() == item["sha256"], f"{item['id']}: image sha256 mismatch")


def _mp4_atoms(data):
    index = 0
    while index < len(data):
        if index + 8 > len(data):
            raise ValueError("truncated MP4 atom")
        size = int.from_bytes(data[index : index + 4], "big")
        kind, header = bytes(data[index + 4 : index + 8]), 8
        if size == 1:
            if index + 16 > len(data):
                raise ValueError("truncated MP4 extended atom")
            size, header = int.from_bytes(data[index + 8 : index + 16], "big"), 16
        elif size == 0:
            size = len(data) - index
        if size < header or index + size > len(data):
            raise ValueError("invalid MP4 atom length")
        yield kind, data[index + header : index + size]
        index += size


def _verify_video(path, item):
    _require(path.suffix.casefold() == ".mp4", f"{item['id']}: expected an MP4 filename")
    _require(0 < path.stat().st_size <= _MAX_VIDEO, f"{item['id']}: video empty or too large")
    with path.open("rb") as file:
        data = file.read(_MAX_VIDEO + 1)
    _require(0 < len(data) <= _MAX_VIDEO, f"{item['id']}: video empty or too large")
    has_movie, has_samples = False, False
    try:
        atoms = _mp4_atoms(memoryview(data))
        kind, header = next(atoms, (None, b""))
        _require(kind == b"ftyp" and len(header) >= 8, "expected MP4 file type atom")
        for kind, content in atoms:
            if kind == b"mdat" and content:
                has_samples = True
            if kind == b"moov":
                for track, track_data in _mp4_atoms(content):
                    if track != b"trak":
                        continue
                    for media, media_data in _mp4_atoms(track_data):
                        if media != b"mdia":
                            continue
                        if any(atom == b"hdlr" and payload[8:12] == b"vide"
                               for atom, payload in _mp4_atoms(media_data)):
                            has_movie = True
        _require(has_movie and has_samples, "MP4 has no video track or sample data")
    except ValueError as exc:
        raise ValueError(f"{item['id']}: {exc}") from exc
    _require(hashlib.sha256(data).hexdigest() == item["sha256"], f"{item['id']}: video sha256 mismatch")


def load_tasks(root, splits=("train", "dev", "test")):
    tasks = {}
    groups, hashes, videos = {}, {}, {}
    for split in splits:
        _require(split in SPLIT_SIZES, f"Invalid split {split!r}")
        for item_id, row in index_rows(read_jsonl(Path(root) / f"tasks-{split}.jsonl"), split).items():
            _require(item_id not in tasks, f"Duplicate task ID {item_id}")
            kind = media_kind(row)
            expected = {"id", "schema", "split", "group", "difficulty", "family", kind, "sha256", "prompt"}
            _require(set(row) == expected, f"{item_id}: unexpected task fields")
            _require(type(row["schema"]) is int and row["schema"] == 1 and row["split"] == split,
                     f"{item_id}: invalid schema or split")
            _require(row["family"] in FAMILIES and row["difficulty"] in LEVELS, f"{item_id}: invalid family or difficulty")
            group, digest, prompt = row["group"], row["sha256"], row["prompt"]
            _require(isinstance(group, str) and _ID.fullmatch(group), f"{item_id}: invalid group")
            _require(isinstance(digest, str) and _HASH.fullmatch(digest), f"{item_id}: invalid {kind} digest")
            _require(isinstance(prompt, str) and 1 <= len(prompt.strip()) <= 4096, f"{item_id}: invalid prompt")
            group_key = (split, row["family"], row["difficulty"])
            _require(groups.setdefault(group, group_key) == group_key, f"{item_id}: group overlaps splits or strata")
            _require(digest not in hashes, f"{item_id}: duplicate {kind} of {hashes.get(digest)}")
            hashes[digest] = item_id
            path = media_path(root, row)
            if kind == "video":
                _verify_video(path, row)
                videos.setdefault(group, []).append(prompt)
            else:
                _verify_image(path, row)
            tasks[item_id] = row
    for group, prompts in videos.items():
        _require(len(prompts) == 2 and prompts[0] == prompts[1], f"{group}: expected two video siblings with the same prompt")
    _require(tasks, "Empty task selection")
    return tasks


def valid_box(value):
    return (
        isinstance(value, list) and len(value) == 4
        and all(type(coord) is int and 0 <= coord <= SIZE for coord in value)
        and value[0] < value[2] and value[1] < value[3]
    )


def load_gold(root, tasks, splits=("train", "dev", "test")):
    gold, video_orders = {}, {}
    for split in splits:
        for item_id, row in index_rows(read_jsonl(Path(root) / f"gold-{split}.jsonl"), split).items():
            _require(item_id in tasks and tasks[item_id]["split"] == split and item_id not in gold,
                     f"{item_id}: gold row has no unique task in this split")
            _require(set(row) == {"id", "value"}, f"{item_id}: invalid gold fields")
            family, value = tasks[item_id]["family"], row["value"]
            valid = (
                type(value) is int and 0 <= value <= 16 if family == "count"
                else value in ("left", "right") if family == "spatial"
                else type(value) is int and 0 <= value <= 999 if family == "table"
                else isinstance(value, str) and _OCR.fullmatch(value) if family == "ocr"
                else isinstance(value, str) and normalize_order(value) == value if family == "temporal"
                else valid_box(value)
            )
            _require(valid, f"{item_id}: invalid gold label")
            if family == "temporal":
                video_orders.setdefault(tasks[item_id]["group"], []).append(value)
            gold[item_id] = value
    missing = set(tasks) - set(gold)
    _require(not missing, f"Missing {len(missing)} gold labels")
    for group, labels in video_orders.items():
        _require(len(labels) == 2 and labels[0].split() == labels[1].split()[::-1],
                 f"{group}: expected reversed video gold orders")
    return gold


def load_predictions(path, tasks):
    rows = index_rows(read_jsonl(path), path)
    for item_id, row in rows.items():
        _require(item_id in tasks, f"{item_id}: prediction has no corresponding task")
        _require(set(row) in ({"id", "text"}, {"id", "error"}), f"{item_id}: answer must have text or error")
        value = row.get("text", row.get("error"))
        _require(isinstance(value, str) and len(value) <= 16384, f"{item_id}: invalid prediction text or error")
    return rows


def box_iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = w * h
    a_area = (a[2] - a[0]) * (a[3] - a[1])
    b_area = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (a_area + b_area - intersection)


def check_answer(family, text, gold):
    """Return one of correct, wrong, or invalid and optional grounding IoU."""
    value = text.strip()
    if family in ("count", "table"):
        if not re.fullmatch(r"0|[1-9][0-9]{0,2}", value):
            return "invalid", None
        number = int(value)
        if number > (16 if family == "count" else 999):
            return "invalid", None
        return ("correct" if number == gold else "wrong"), None
    if family == "spatial":
        relation = value.casefold()
        if relation not in ("left", "right"):
            return "invalid", None
        return ("correct" if relation == gold else "wrong"), None
    if family == "ocr":
        if not _OCR.fullmatch(value):
            return "invalid", None
        return ("correct" if value == gold else "wrong"), None
    if family == "temporal":
        order = normalize_order(value)
        if order is None:
            return "invalid", None
        return ("correct" if order == gold else "wrong"), None
    if family != "grounding":
        raise ValueError(f"Unknown task family {family!r}")
    try:
        box = json.loads(value, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return "invalid", None
    if not valid_box(box):
        return "invalid", None
    overlap = box_iou(box, gold)
    return ("correct" if overlap >= 0.5 else "wrong"), overlap


def score_predictions(tasks, gold, rows):
    outcomes = {}
    for item_id, item in tasks.items():
        row = rows.get(item_id)
        if row is None:
            status, overlap = "missing", None
        elif "error" in row:
            status, overlap = "error", None
        else:
            status, overlap = check_answer(item["family"], row["text"], gold[item_id])
        outcomes[item_id] = dict(status=status, iou=overlap)
    return outcomes


def summarize(tasks, outcomes):
    def subset(ids):
        counts = Counter(outcomes[item_id]["status"] for item_id in ids)
        ious = [outcomes[item_id]["iou"] for item_id in ids if outcomes[item_id]["iou"] is not None]
        correctly_parsed = counts["correct"] + counts["wrong"]
        return dict(
            items=len(ids), accuracy=counts["correct"] / len(ids),
            verifier_coverage=correctly_parsed / len(ids),
            grounding_mean_iou=sum(ious) / len(ious) if ious else None,
            grounding_parseable=len(ious),
            statuses={status: counts[status] for status in ("correct", "wrong", "invalid", "missing", "error")},
        )
    result = {"overall": subset(list(tasks)), "by_family": {}, "by_difficulty": {}}
    for field in ("family", "difficulty"):
        for label in sorted({task[field] for task in tasks.values()}):
            result[f"by_{field}"][label] = subset([item_id for item_id, task in tasks.items() if task[field] == label])
    groups = {}
    for item_id, task in tasks.items():
        groups.setdefault(task["group"], []).append(item_id)
    related = [ids for ids in groups.values() if len(ids) > 1]
    result["all_siblings_correct"] = {
        "groups": len(related),
        "rate": sum(all(outcomes[id_]["status"] == "correct" for id_ in ids) for ids in related) / len(related) if related else None,
    }
    return result
