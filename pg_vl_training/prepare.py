"""Build a portable Qwen3-VL SFT dataset from verified pg_eval image tasks."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import struct
import sys

from pg_eval.fixtures import IMAGE_FAMILIES, SIZE
from pg_eval.verify import check_answer, load_gold, load_tasks, media_path

from .artifact import new_directory, write_json
from .data import MAX_MANIFEST_BYTES, MAX_ROWS, audit

SPLITS = ("train", "dev", "test")
ASSET_LIMIT = 8 * 1024 * 1024
VERSION = "pg-vl-sft-import-v1"


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _digest(tag, value):
    return hashlib.sha256(tag.encode("ascii") + b"\n" + _encoded(value)).hexdigest()


def _check_manifests(data, references, imported_splits):
    inputs = [(data, f"tasks-{split}.jsonl") for split in SPLITS]
    inputs.extend((references, f"gold-{split}.jsonl") for split in imported_splits)
    total = 0
    for root, name in inputs:
        path = (root / name).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError(f"source {name} escapes the data directory")
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"source {name} is not a regular file")
        total += info.st_size
    if total > MAX_MANIFEST_BYTES:
        raise ValueError("source task and selected gold manifests exceed 128 MiB")


def _verified_image(data, task):
    from PIL import Image, ImageOps

    origin = media_path(data, task)
    fd = os.open(origin, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= ASSET_LIMIT:
            raise ValueError(f"{task['id']}: source image became unreadable or too large")
        blob = stream.read(ASSET_LIMIT + 1)
    if not blob or len(blob) > ASSET_LIMIT or hashlib.sha256(blob).hexdigest() != task["sha256"]:
        raise ValueError(f"{task['id']}: source image changed after task validation")
    try:
        with Image.open(io.BytesIO(blob), formats=["PNG"]) as source:
            if source.size != (SIZE, SIZE) or getattr(source, "n_frames", 1) != 1:
                raise ValueError("expected one static PNG image at the original annotation size")
            if task["family"] == "grounding" and source.getexif().get(274, 1) != 1:
                raise ValueError("grounding media must have normalized EXIF orientation")
            image = ImageOps.exif_transpose(source).convert("RGB")
            pixels = hashlib.sha256(struct.pack(">II", *image.size) + image.tobytes()).hexdigest()
    except (ValueError, OSError, Image.DecompressionBombError) as error:
        raise ValueError(f"{task['id']}: invalid source image: {error}") from error
    return blob, pixels


def _answer(task, gold):
    family = task["family"]
    if family in ("count", "table"):
        answer = str(gold)
    elif family == "grounding":
        answer = _encoded(gold).decode("utf-8")
    elif family in ("ocr", "spatial"):
        answer = gold
    else:
        raise ValueError(f"unsupported SFT task family {family}")
    if check_answer(family, answer, gold)[0] != "correct":
        raise ValueError(f"{task['id']}: SFT response failed the source verifier")
    return answer


def prepare(data, output, *, references=None, families=IMAGE_FAMILIES, include_dev=False):
    """Verify the full split layout while importing only selected image labels."""
    data = Path(data).resolve(strict=True)
    if not data.is_dir() or type(include_dev) is not bool:
        raise ValueError("expected a data directory and boolean dev selection")
    families = tuple(families)
    if not families or len(families) != len(set(families)) or any(item not in IMAGE_FAMILIES for item in families):
        raise ValueError("choose unique, supported image task families")
    imported_splits = ("train", "dev") if include_dev else ("train",)
    detached = references is not None
    references = Path(references).resolve(strict=True) if detached else data
    _check_manifests(data, references, imported_splits)

    def release_identity():
        if not detached:
            return None
        from pg_dataset.release import verify_release_inputs

        return verify_release_inputs(data, references, gold_splits=imported_splits)

    release_id = release_identity()
    tasks = load_tasks(data, splits=SPLITS)
    if len(tasks) > MAX_ROWS:
        raise ValueError("source contains more than 100,000 tasks")
    source_id = _digest("pg-eval-task-inventory-v1", tasks)
    chosen = {key: task for key, task in tasks.items()
              if task["split"] in imported_splits and task["family"] in families}
    selected_counts = Counter(task["split"] for task in chosen.values())
    if any(not selected_counts[role] for role in imported_splits):
        raise ValueError("each selected split requires at least one eligible image task")

    # load_gold verifies complete labels for the named splits. Test gold is never read.
    labeled_tasks = {key: task for key, task in tasks.items() if task["split"] in imported_splits}
    gold = load_gold(references, labeled_tasks, splits=imported_splits)
    selected_gold_sha256 = _digest("pg-eval-sft-selected-gold-v1", {key: gold[key] for key in chosen})

    with new_directory(output) as stage:
        stage.chmod(0o700)
        media = stage / "media"
        media.mkdir()
        inventory, seen_prompt, written = {}, set(), set()
        counter = {split: Counter() for split in SPLITS}
        with (stage / "manifest.jsonl").open("xb") as manifest, (stage / "lineage.jsonl").open("xb") as lineage:
            for key, task in sorted(tasks.items()):
                role = (task["split"], task["group"])
                if task["family"] not in IMAGE_FAMILIES:
                    continue
                blob, pixels = _verified_image(data, task)
                previous = inventory.setdefault(pixels, role)
                if previous != role:
                    raise ValueError(f"{key}: same decoded image occurs across source groups or splits")
                pair = (pixels, task["prompt"].strip())
                if pair in seen_prompt:
                    raise ValueError(f"{key}: duplicate decoded image and prompt")
                seen_prompt.add(pair)

                if key not in chosen:
                    continue
                relative = f"media/{task['sha256']}.png"
                if relative not in written:
                    with (stage / relative).open("xb") as snapshot:
                        snapshot.write(blob)
                    written.add(relative)

                group = "group-" + _digest("pg-eval-origin-group-v1", [source_id, task["group"]])
                ident = "item-" + _digest("pg-eval-origin-item-v1", [source_id, key])
                source = {
                    "source_id": key, "source_group": task["group"], "sft_id": ident, "sft_group_id": group,
                    "family": task["family"], "split": task["split"], "difficulty": task["difficulty"],
                    "asset_sha256": task["sha256"],
                }
                record = {
                    "id": ident, "group_id": group, "split": task["split"], "images": [relative],
                    "prompt": task["prompt"], "response": _answer(task, gold[key]),
                }
                manifest.write(_encoded(record) + b"\n")
                lineage.write(_encoded(source) + b"\n")
                counter[task["split"]][task["family"]] += 1

        audited, audit_report = audit(stage / "manifest.jsonl", stage)
        if Counter(row.split for row in audited) != selected_counts:
            raise RuntimeError("SFT audit returned an unexpected split inventory")
        if release_identity() != release_id:
            raise ValueError("source release changed during SFT export")
        source_counts = Counter(task["split"] for task in tasks.values())
        family_counts = Counter(task["family"] for task in tasks.values())
        report = {
            "schema_version": 1,
            "method": VERSION,
            "source": {
                "release_id": release_id,
                "task_inventory_sha256": source_id,
                "selected_gold_sha256": selected_gold_sha256,
                "rows_by_split": dict(source_counts),
                "rows_by_family": dict(family_counts),
                "verified_image_tasks": sum(family_counts[family] for family in IMAGE_FAMILIES),
            },
            "selection": {
                "included_splits": list(imported_splits),
                "included_families": sorted(families),
                "selected_rows_by_split_and_family": {
                    split: dict(counter[split]) for split in imported_splits
                },
                "excluded_rows_by_split": {
                    split: source_counts[split] - selected_counts[split] for split in SPLITS
                },
                "test_gold_opened": False,
            },
            "dataset": audit_report,
        }
        with (stage / "lineage.jsonl").open("rb") as stream:
            report["lineage_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        write_json(stage / "source_report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="pg_eval scoring root or released model_input")
    parser.add_argument("--references", type=Path, help="detached pg_dataset private directory with receipt")
    parser.add_argument("--output", type=Path, required=True, help="new standalone SFT directory")
    parser.add_argument("--families", nargs="+", choices=IMAGE_FAMILIES, default=IMAGE_FAMILIES,
                        help="import these image task families")
    parser.add_argument("--include-dev", action="store_true", help="include dev labels for held-out SFT diagnostics")
    args = parser.parse_args(argv)
    try:
        report = prepare(args.data, args.output, references=args.references,
                         families=args.families, include_dev=args.include_dev)
        print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
        return 0
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"pg_vl_training.prepare: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
