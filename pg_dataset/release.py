"""Prepare a reviewed benchmark release and keep scoring references isolated."""

import hashlib
import json
import os
import re
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import mkdtemp
from urllib.parse import urlsplit

from pg_eval.fixtures import FAMILIES, LEVELS, write_jsonl
from pg_eval.verify import check_answer, index_rows, load_gold, load_tasks, media_kind, read_jsonl

from .media import LIMITS, SUFFIXES, decode_mp4, digest_bytes, read_asset, read_reviewed
from .partition import DEFAULT_WEIGHTS, SPLITS, partition

_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_LINEAGE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:@-]{0,159}")
_HASH = re.compile(r"[0-9a-f]{64}")
_FIELDS = {"schema", "id", "group", "family", "difficulty", "prompt", "answer", "media", "source", "review", "leakage_keys"}
_SCOPE = ("internal", "redistributable")
_CLASSIFICATION = ("public", "deidentified")


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _fields(value, expected, message):
    _check(isinstance(value, dict) and set(value) == expected, message)


def _string(value, max_len):
    return isinstance(value, str) and 0 < len(value.strip()) <= max_len and len(value) <= max_len


def _object_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        while data := file.read(128 * 1024):
            digest.update(data)
    return digest.hexdigest()


def _plain_json(record):
    return json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _json_file(path, record):
    Path(path).write_text(json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _validate_source(source, item_id, license_allow):
    _fields(source, {"collection", "record", "license", "uri", "classification", "distribution"}, f"{item_id}: invalid source fields")
    for name in ("collection", "record"):
        _check(isinstance(source[name], str) and _ID.fullmatch(source[name]), f"{item_id}: invalid source {name}")
    license_name = source["license"]
    _check(_string(license_name, 160) and license_name.strip() == license_name, f"{item_id}: missing or invalid source license")
    if license_allow is not None:
        _check(license_name in license_allow, f"{item_id}: license is outside the configured allowlist")
    _check(source["classification"] in _CLASSIFICATION, f"{item_id}: source must be classified public or deidentified")
    _check(source["distribution"] in _SCOPE, f"{item_id}: source needs a valid distribution scope")
    uri = source["uri"]
    _check(_string(uri, 512) and not any(character.isspace() for character in uri), f"{item_id}: invalid source URI")
    try:
        parsed = urlsplit(uri)
    except ValueError as exc:
        raise ValueError(f"{item_id}: invalid source URI") from exc
    _check(
        uri.startswith(("https://", "urn:")) and parsed.scheme in ("https", "urn")
        and ((parsed.scheme == "https" and parsed.hostname) or (parsed.scheme == "urn" and parsed.path))
        and not parsed.username and not parsed.password and not parsed.query and not parsed.fragment,
        f"{item_id}: source URI must be a clean HTTPS or URN reference",
    )


def _validate_answer(row):
    item_id, family, answer = row["id"], row["family"], row["answer"]
    if family in ("count", "table"):
        valid = type(answer) is int
    elif family == "grounding":
        valid = isinstance(answer, list) and len(answer) == 4 and all(type(coord) is int for coord in answer)
    else:
        valid = isinstance(answer, str) and answer == " ".join(answer.split()) and answer == answer.casefold()
    _check(valid, f"{item_id}: answer does not match the {family} verifier contract")
    text = answer if isinstance(answer, str) else _plain_json(answer).decode()
    _check(check_answer(family, text, answer)[0] == "correct", f"{item_id}: invalid verifier answer")


def _records(manifest, license_allow):
    rows = index_rows(read_jsonl(manifest), "curated manifest")
    _check(rows, "curated manifest is empty")
    records = []
    for item_id, row in sorted(rows.items()):
        _check(set(row) in (_FIELDS, _FIELDS | {"split"}), f"{item_id}: unexpected curated fields")
        _check(type(row["schema"]) is int and row["schema"] == 1, f"{item_id}: unsupported collection schema")
        _check(isinstance(row["group"], str) and _ID.fullmatch(row["group"]), f"{item_id}: invalid group")
        _check(row["family"] in FAMILIES and row["difficulty"] in LEVELS, f"{item_id}: invalid family or difficulty")
        _check(_string(row["prompt"], 4096) and "\0" not in row["prompt"], f"{item_id}: invalid prompt")
        _check(row.get("split") is None or row["split"] in SPLITS, f"{item_id}: invalid explicit split")
        _fields(row["media"], {"path", "sha256"}, f"{item_id}: invalid media fields")
        digest = row["media"]["sha256"]
        _check(isinstance(digest, str) and _HASH.fullmatch(digest), f"{item_id}: invalid source SHA-256")
        _validate_source(row["source"], item_id, license_allow)
        review = row["review"]
        _fields(
            review, {"review_id", "rights_confirmed", "privacy_reviewed", "label_verified", "approved_for_model_use"},
            f"{item_id}: invalid review fields",
        )
        _check(isinstance(review["review_id"], str) and _ID.fullmatch(review["review_id"]), f"{item_id}: invalid review ID")
        _check(all(review[name] is True for name in review if name != "review_id"), f"{item_id}: unresolved rights, privacy, label, or model-use review")
        keys = row["leakage_keys"]
        _check(isinstance(keys, list) and 1 <= len(keys) <= 32 and all(isinstance(key, str) and _LINEAGE.fullmatch(key) for key in keys),
               f"{item_id}: supply one or more opaque lineage keys")
        _check(len(set(keys)) == len(keys), f"{item_id}: duplicate lineage key")
        _validate_answer(row)
        # Records of one source document stay together even when manually
        # assigned lineage keys differ across annotation teams.
        source = row["source"]
        source_key = f"_source_record/{source['collection']}/{source['record']}"
        records.append({**row, "split": row.get("split"), "leakage_keys": sorted([*keys, source_key])})
    return records


@contextmanager
def _atomic_tree(output):
    output = Path(output)
    parent = output.parent.resolve(strict=True)
    final = parent / output.name
    if final.exists() or final.is_symlink():
        raise FileExistsError(f"output already exists: {output}")
    staging = Path(mkdtemp(prefix=".pg-dataset-", dir=parent))
    try:
        yield staging
        # Reserve the destination only at publication so a conflicting
        # directory is never clobbered by os.replace.
        final.mkdir(mode=0o700, exist_ok=False)
        try:
            staging.replace(final)
        except BaseException:
            final.rmdir()
            raise
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _names(prefix):
    return {split: f"{prefix}-{split}.jsonl" for split in SPLITS}


def _copy_regular(path, target, *, limit):
    data = read_asset(path, limit) if Path(path).stat().st_size else b""
    Path(target).write_bytes(data)


def _make_receipt(tasks_hash, gold_hash, provenance_hashes):
    payload = {"schema": 1, "tasks": tasks_hash, "gold": gold_hash, "provenance": provenance_hashes}
    return {**payload, "release_id": digest_bytes(_plain_json(payload))}


def build_release(
    manifest, media_root, output, *, seed="pg-dataset-v1", weights=DEFAULT_WEIGHTS,
    near_duplicate_distance=None, license_allow=None, verify_decode=False,
):
    """Validate a reviewed manifest and atomically publish segregated assets."""
    _check(isinstance(seed, str) and 1 <= len(seed) <= 128 and "\0" not in seed, "invalid split seed")
    _check(
        isinstance(weights, (tuple, list)) and len(weights) == 3
        and all(type(value) is int and 1 <= value <= 10000 for value in weights),
        "split weights must contain three positive integers for train/dev/test",
    )
    _check(near_duplicate_distance is None or type(near_duplicate_distance) is int and 0 <= near_duplicate_distance <= 8,
           "perceptual Hamming distance must be in [0, 8]")
    source_digest = _object_digest(manifest)
    records = _records(manifest, license_allow)
    _check(_object_digest(manifest) == source_digest, "curated manifest changed during ingestion")
    with _atomic_tree(output) as stage:
        publish, private = stage / "model_input", stage / "private"
        publish.mkdir()
        private.mkdir(mode=0o700)
        (publish / "assets").mkdir()
        fingerprints, seen, assets = {}, {}, {}
        for row in records:
            item_id = row["id"]
            try:
                kind, data, fingerprint = read_reviewed(
                    media_root, row, perceptual=near_duplicate_distance is not None, verify_decode=verify_decode,
                )
            except (OSError, ValueError) as exc:
                reason = str(exc) if isinstance(exc, ValueError) else "could not read reviewed media"
                raise ValueError(f"{item_id}: {reason}") from exc
            sha = row["media"]["sha256"]
            _check(sha not in seen, f"{item_id}: exact duplicate media of {seen.get(sha)}")
            seen[sha] = item_id
            relative = f"assets/{item_id}{SUFFIXES[kind]}"
            staged_asset = publish / relative
            staged_asset.write_bytes(data)
            if kind == "video" and verify_decode:
                try:
                    decode_mp4(staged_asset)
                except ValueError as exc:
                    raise ValueError(f"{item_id}: {exc}") from exc
            assets[item_id] = kind, relative, sha
            if fingerprint is not None:
                fingerprints[item_id] = fingerprint

        by_group, overview = partition(
            records, fingerprints, seed=seed, weights=weights, near_duplicate_distance=near_duplicate_distance,
        )
        task_rows = {split: [] for split in SPLITS}
        gold_rows = {split: [] for split in SPLITS}
        evidence = []
        for row in records:
            item_id, group = row["id"], row["group"]
            kind, relative, sha = assets[item_id]
            split = by_group[group]
            task_rows[split].append({
                "schema": 1, "id": item_id, "group": group, "family": row["family"],
                "difficulty": row["difficulty"], "split": split, "prompt": row["prompt"],
                kind: relative, "sha256": sha,
            })
            gold_rows[split].append({"id": item_id, "value": row["answer"]})
            evidence.append({
                "id": item_id, "group": group, "split": split, "sha256": sha,
                "leakage_keys": [key for key in row["leakage_keys"] if not key.startswith("_source_record/")],
                "source": row["source"], "review": row["review"],
            })
        tasks_hash, gold_hash = {}, {}
        # Validate with the actual consumer before the reference files leave
        # staging. Only task manifests and media will be published under model_input.
        for split in SPLITS:
            task_name, gold_name = _names("tasks")[split], _names("gold")[split]
            write_jsonl(publish / task_name, task_rows[split])
            write_jsonl(publish / gold_name, gold_rows[split])
            tasks_hash[task_name] = _object_digest(publish / task_name)
            gold_hash[gold_name] = _object_digest(publish / gold_name)
        validated = load_tasks(publish)
        load_gold(publish, validated)
        for gold_name in gold_hash:
            (publish / gold_name).replace(private / gold_name)

        overview["manifest_sha256"] = source_digest
        overview["partition"] = {"seed": seed, "weights": dict(zip(SPLITS, weights)), "near_duplicate_distance": near_duplicate_distance}
        overview["media_decode_verification"] = bool(verify_decode)
        overview["distribution"] = "internal" if any(row["source"]["distribution"] == "internal" for row in records) else "redistributable"
        _json_file(private / "audit.json", overview)
        write_jsonl(private / "provenance.jsonl", evidence)
        receipt = _make_receipt(tasks_hash, gold_hash, {
            filename: _object_digest(private / filename) for filename in ("audit.json", "provenance.jsonl")
        })
        _json_file(private / "receipt.json", receipt)
    return {
        "release_id": receipt["release_id"], "items": len(records), "groups": overview["groups"],
        "components": overview["components"], "distribution": overview["distribution"],
        "splits": {split: overview["splits"][split]["rows"] for split in SPLITS},
    }


def _receipt(path):
    with Path(path).open("rb") as file:
        data = file.read(65537)
    _check(len(data) <= 65536, "receipt is too large")

    def unique(pairs):
        result = {}
        for key, value in pairs:
            _check(key not in result, "duplicate receipt JSON key")
            result[key] = value
        return result

    value = json.loads(data, object_pairs_hook=unique)
    _fields(value, {"schema", "release_id", "tasks", "gold", "provenance"}, "invalid receipt fields")
    _check(type(value["schema"]) is int and value["schema"] == 1, "unsupported receipt schema")
    for field, expected in (
        ("tasks", _names("tasks").values()), ("gold", _names("gold").values()),
        ("provenance", ("audit.json", "provenance.jsonl")),
    ):
        _fields(value[field], set(expected), f"invalid receipt {field} entries")
        _check(all(isinstance(sha, str) and _HASH.fullmatch(sha) for sha in value[field].values()), f"invalid receipt {field} digest")
    _check(value == _make_receipt(value["tasks"], value["gold"], value["provenance"]), "receipt integrity mismatch")
    return value


def _inside_file(root, name):
    root = Path(root).resolve(strict=True)
    path = (root / name).resolve(strict=True)
    _check(path.is_relative_to(root) and path.is_file(), "release file outside its root or missing")
    return path


def verify_release_inputs(model_input, references, *, gold_splits=("train",)) -> str:
    """Verify public manifests and selected detached gold without reading other references."""
    _check(isinstance(gold_splits, (tuple, list)), "gold_splits must contain named splits")
    _check(all(isinstance(split, str) and split in SPLITS for split in gold_splits),
           "gold_splits contains an invalid split")
    _check(len(set(gold_splits)) == len(gold_splits), "gold_splits contains a duplicate")
    receipt = _receipt(_inside_file(references, "receipt.json"))
    for filename, sha in receipt["tasks"].items():
        _check(_object_digest(_inside_file(model_input, filename)) == sha, f"receipt checksum mismatch for {filename}")
    gold_names = _names("gold")
    for split in gold_splits:
        filename = gold_names[split]
        _check(_object_digest(_inside_file(references, filename)) == receipt["gold"][filename],
               f"receipt checksum mismatch for {filename}")
    return receipt["release_id"]


def assemble_scoring(model_input, references, output):
    """Verify detached references and assemble an isolated pg_eval scoring root."""
    model_input, references = Path(model_input), Path(references)
    receipt = _receipt(_inside_file(references, "receipt.json"))
    with _atomic_tree(output) as stage:
        for field, source in (("tasks", model_input), ("gold", references)):
            for filename, sha in receipt[field].items():
                source_path = _inside_file(source, filename)
                _check(_object_digest(source_path) == sha, f"receipt checksum mismatch for {filename}")
                _copy_regular(source_path, stage / filename, limit=256 * 1024 * 1024)
                _check(_object_digest(stage / filename) == sha, f"copied {filename} no longer matches its receipt")
        for filename, sha in receipt["provenance"].items():
            _check(_object_digest(_inside_file(references, filename)) == sha, f"receipt checksum mismatch for {filename}")
        # Construct target paths only from the already receipt-bound task
        # manifests. No raw source path is copied into the scoring root.
        for filename in receipt["tasks"]:
            for item_id, item in index_rows(read_jsonl(stage / filename), filename).items():
                kind = media_kind(item)
                relative = f"assets/{item_id}{SUFFIXES[kind]}"
                _check(item[kind] == relative, f"{item_id}: unexpected release asset path")
                source = _inside_file(model_input, relative)
                target = stage / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                _copy_regular(source, target, limit=LIMITS[kind])
        # Re-validation of the staged assets catches substitutions in source files.
        staged_tasks = load_tasks(stage)
        load_gold(stage, staged_tasks)
    return {"release_id": receipt["release_id"], "items": len(staged_tasks)}
