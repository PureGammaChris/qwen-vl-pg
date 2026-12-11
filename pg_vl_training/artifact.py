"""Artifact identity and transactional output."""

import hashlib
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .data import _parse

# Config, template, tokenizer and tensor files that the local loader can consume.
CONTROL_EXT = frozenset((".json", ".jinja", ".model", ".txt", ".tiktoken"))
NON_MODEL = frozenset(("merge_receipt.json",))


def hash_files(paths, root):
    hashes = {}
    for path in sorted(paths):
        with path.open("rb") as handle:
            hashes[str(path.relative_to(root))] = hashlib.file_digest(handle, "sha256").hexdigest()
    encoded = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode("ascii")
    return {"sha256": hashlib.sha256(encoded).hexdigest(), "files": hashes}


def base_artifact(root):
    root = Path(root).resolve(strict=True)
    config_path = root / "config.json"
    config = _parse(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("model_type") != "qwen3_vl":
        raise ValueError("expected a dense Qwen3-VL model snapshot")
    if "quantization_config" in config or (root / "adapter_config.json").exists():
        raise ValueError("expected an unquantized full base checkpoint")
    index = root / "model.safetensors.index.json"
    standalone = root / "model.safetensors"
    if index.exists() and standalone.exists():
        raise ValueError("ambiguous checkpoint: both standalone and indexed model weights")
    if index.exists():
        payload = _parse(index.read_text(encoding="utf-8"))
        weight_map = payload.get("weight_map") if isinstance(payload, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("invalid model.safetensors.index.json weight_map")
        files = set()
        for shard in weight_map.values():
            if not isinstance(shard, str) or Path(shard).name != shard or not shard.endswith(".safetensors"):
                raise ValueError("only local, flat safetensors shards are accepted")
            files.add(root / shard)
    else:
        files = {standalone}
    if not all(path.is_file() for path in files):
        raise ValueError("checkpoint requires the complete safetensors weights")
    # Newer tokenizer snapshots use a chat_templates/ subdirectory.
    templates = root / "chat_templates"
    files.update(path for path in root.iterdir() if path.is_file() and path.suffix in CONTROL_EXT
                 and path.name not in NON_MODEL)
    if templates.is_dir():
        files.update(path for path in templates.glob("*.jinja") if path.is_file())
    return root, hash_files(files, root)


def adapter_artifact(root):
    root = Path(root).resolve(strict=True)
    paths = [root / filename for filename in ("adapter_config.json", "adapter_model.safetensors")]
    if not all(path.is_file() for path in paths):
        raise ValueError("adapter requires PEFT config and adapter_model.safetensors")
    return hash_files(paths, root)


def verified_training_pair(model, adapter):
    adapter = Path(adapter).resolve(strict=True)
    report = _parse((adapter / "training_report.json").read_text(encoding="utf-8"))
    if (not isinstance(report, dict) or report.get("schema_version") != 1
            or report.get("adapter") != adapter_artifact(adapter)):
        raise ValueError("adapter config or weights do not match the training report")
    base, base_report = base_artifact(model)
    if base_report != report.get("base"):
        raise ValueError("base snapshot does not match the training report")
    return base, adapter, report


def verified_merged(path, report):
    checkpoint, identity = base_artifact(path)
    receipt = _parse((checkpoint / "merge_receipt.json").read_text(encoding="utf-8"))
    if (not isinstance(receipt, dict) or receipt.get("schema_version") != 1
            or receipt.get("base") != report["base"] or receipt.get("adapter") != report["adapter"]
            or receipt.get("merged") != identity):
        raise ValueError("merged checkpoint or lineage does not match the merge receipt")
    return checkpoint, identity


@contextmanager
def new_directory(path):
    path = Path(path).absolute()
    if path.exists() or path.is_symlink():
        raise ValueError("output directory already exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{path.name}.", dir=path.parent) as temporary:
        stage = Path(temporary) / "artifact"
        stage.mkdir()
        yield stage
        if path.exists() or path.is_symlink():
            raise ValueError("output directory appeared while writing")
        stage.rename(path)


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf-8")
