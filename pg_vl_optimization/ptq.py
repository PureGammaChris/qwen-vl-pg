"""Prepare and run Huawei msModelSlim's Qwen3-VL-4B-Instruct W8A8 recipe."""

import json
import os
import re
import subprocess
import sys
from importlib.metadata import distribution, version
from pathlib import Path

from pg_eval.verify import read_jsonl

from .data import _SHA, file_sha, new_output_dir, require_revision, write_json

MODEL = "Qwen/Qwen3-VL-4B-Instruct"
MODEL_TYPE = MODEL.split("/")[-1]
MODELSLIM = "26.1.0"
TRANSFORMERS = "4.57.1"
RECIPE_ID = "qwen3_vl_4b_w8a8"
RECIPE_SHA256 = "abb9a80429ec635b95d0abed8a9a6a52aa76f22823aa39d47d2e2675afe632a1"
_SHARD = re.compile(r"model-([0-9]{5})-of-([0-9]{5})\.safetensors")
_OUTPUT_SHARD = re.compile(r"quant_model_weights-([0-9]{5})-of-([0-9]{5})\.safetensors")


def _read_object(path, limit=16 * 1024 * 1024):
    with Path(path).open("rb") as stream:
        payload = stream.read(limit + 1)
    if len(payload) > limit:
        raise ValueError(f"{path}: JSON document too large")
    result = json.loads(payload)
    if not isinstance(result, dict):
        raise ValueError(f"{path}: expected JSON object")
    return result


def _file(root, name):
    if not isinstance(name, str) or Path(name).name != name:
        raise ValueError(f"Expected a single filename, received {name!r}")
    file = root / name
    if not file.is_file() or file.stat().st_size <= 0:
        raise ValueError(f"Required artifact is missing or empty: {file}")
    return file


def _complete_shards(names, pattern):
    matches = [pattern.fullmatch(name) for name in names]
    if not matches or any(item is None for item in matches):
        raise ValueError("Unexpected safetensors shard filename")
    expected_totals = {int(item.group(2)) for item in matches}
    if expected_totals != {len(matches)} or {int(item.group(1)) for item in matches} != set(range(1, len(matches) + 1)):
        raise ValueError("Safetensors shard sequence is incomplete")


def _file_inventory(root, names):
    files = {name: _file(root, name) for name in sorted(names)}
    return {name: {"sha256": file_sha(path), "bytes": path.stat().st_size} for name, path in files.items()}


def _weight_map(path):
    weight_map = _read_object(path).get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map or not all(isinstance(x, str) for x in weight_map.values()):
        raise ValueError(f"{path}: invalid safetensors weight map")
    return weight_map


def _read_safetensors_header(path):
    with path.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 2 <= size <= 16 * 1024 * 1024:
            raise ValueError(f"{path}: invalid safetensors header size")
        header = json.loads(stream.read(size))
        payload_size = os.fstat(stream.fileno()).st_size - 8 - size
    if not isinstance(header, dict):
        raise ValueError(f"{path}: invalid safetensors header")
    header.pop("__metadata__", None)
    for name, tensor in header.items():
        offsets = tensor.get("data_offsets") if isinstance(tensor, dict) else None
        if (not isinstance(offsets, list) or len(offsets) != 2 or
                not all(type(x) is int for x in offsets) or not 0 <= offsets[0] <= offsets[1] <= payload_size):
            raise ValueError(f"{path}: invalid safetensors offset for {name}")
    return header


def _model_metadata(root, *, quantized):
    config = _read_object(_file(root, "config.json"))
    text = config.get("text_config", {})
    if (config.get("model_type") != "qwen3_vl" or
            config.get("architectures") != ["Qwen3VLForConditionalGeneration"] or not isinstance(text, dict) or
            (text.get("hidden_size"), text.get("num_hidden_layers")) != (2560, 36)):
        raise ValueError(f"Expected a local native Transformers snapshot of {MODEL}")
    if config.get("auto_map"):
        raise ValueError("Refusing custom model code in the checkpoint")
    if not quantized and (config.get("quantization_config") or text.get("quantization_config") or
                          (root / "quant_model_description.json").exists() or
                          text.get("dtype", text.get("torch_dtype")) not in ("bfloat16", "bf16")):
        raise ValueError("The ModelSlim input must be the unquantized BF16 base model")
    return config


def baseline_inventory(root):
    root = Path(root).resolve()
    _model_metadata(root, quantized=False)
    files = {"config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json"}
    optional = {"generation_config.json", "video_preprocessor_config.json", "chat_template.json",
                "chat_template.jinja", "processor_config.json", "special_tokens_map.json", "vocab.json",
                "merges.txt", "added_tokens.json"}
    files.update(name for name in optional if (root / name).is_file())
    if _read_object(_file(root, "tokenizer_config.json")).get("auto_map"):
        raise ValueError("Refusing custom tokenizer code in the checkpoint")
    if (root / "model.safetensors.index.json").is_file():
        index_name = "model.safetensors.index.json"
        weight_map = _weight_map(_file(root, index_name))
        shards = set(weight_map.values())
        _complete_shards(shards, _SHARD)
        files.add(index_name)
        files.update(shards)
    else:
        files.add("model.safetensors")
    if {path.name for path in root.glob("*.safetensors")} != {name for name in files if name.endswith(".safetensors")}:
        raise ValueError("Ambiguous or incomplete baseline safetensors files")
    return _file_inventory(root, files)


def quantized_inventory(root):
    root = Path(root).resolve()
    _model_metadata(root, quantized=True)
    description = "quant_model_description.json"
    desc = _read_object(_file(root, description))
    int8_keys = {name for name, kind in desc.items() if kind == "W8A8" and name.endswith(".weight")}
    if not int8_keys:
        raise ValueError("AscendV1 descriptor does not contain a static W8A8 weight")
    weights = {path.name for path in root.glob("*.safetensors")}
    index_name = "quant_model_weights.safetensors.index.json"
    if weights != {"quant_model_weights.safetensors"}:
        _complete_shards(weights, _OUTPUT_SHARD)
        weight_map = _weight_map(_file(root, index_name))
        if set(weight_map.values()) != weights:
            raise ValueError("AscendV1 index does not map to the available shards")
    else:
        weight_map = None
        if (root / index_name).exists():
            raise ValueError("Unexpected index for unsharded AscendV1 output")
    expected_keys = set(int8_keys)
    seen = set()
    for name in sorted(weights):
        header = _read_safetensors_header(_file(root, name))
        if seen.intersection(header) or (weight_map is not None and
                                        any(weight_map.get(key) != name for key in header)):
            raise ValueError("AscendV1 shard headers do not match the weight index")
        seen.update(header)
        for key in int8_keys.intersection(header):
            if header[key].get("dtype") != "I8":
                raise ValueError(f"AscendV1 W8A8 tensor {key} is not stored as INT8")
            expected_keys.discard(key)
    if expected_keys or (weight_map is not None and seen != set(weight_map)):
        raise ValueError("AscendV1 descriptor or index references missing tensors")
    files = {description, "config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json"}
    optional = {"generation_config.json", "video_preprocessor_config.json", "chat_template.json",
                "chat_template.jinja", "processor_config.json", "special_tokens_map.json",
                "quant_model_weights.safetensors.index.json", "vocab.json", "merges.txt", "added_tokens.json"}
    files.update(name for name in optional if (root / name).is_file())
    files.update(weights)
    return _file_inventory(root, files)


def validate_calibration(root):
    root = Path(root).resolve()
    report_path = _file(root, ".calibration.meta")
    report = _read_object(report_path)
    index = _file(root, "calib_data.jsonl")
    if (report.get("schema") != 1 or report.get("split") != "train" or
            report.get("index_sha256") != file_sha(index) or
            not _SHA.fullmatch(str(report.get("source_tasks_sha256", "")))):
        raise ValueError("Calibration provenance or index digest is invalid")
    rows = read_jsonl(index)
    samples = report.get("samples")
    if not isinstance(samples, list) or not samples or len(samples) != len(rows):
        raise ValueError("Calibration index does not match the sample manifest")
    groups, files = set(), set()
    for sample, row in zip(samples, rows):
        if not isinstance(sample, dict) or set(row) != {"image", "text"} or sample.get("file") != row["image"]:
            raise ValueError("Invalid calibration index row")
        file = _file(root, row["image"])
        group = sample.get("group")
        if (not isinstance(group, str) or not group or group in groups or file.name in files or
                file.suffix != ".png" or not isinstance(row["text"], str) or not row["text"].strip() or
                sample.get("sha256") != file_sha(file)):
            raise ValueError("Calibration groups, image bytes, or prompts are invalid")
        groups.add(group)
        files.add(file.name)
    if {file.name for file in root.iterdir()} != files | {index.name, report_path.name}:
        raise ValueError("Unexpected calibration files")
    return report


def _recipe(recipe, calibration):
    # The same YAML parser bundled with ModelSlim is sufficient in planning mode.
    import yaml

    raw = Path(recipe).read_bytes()
    if len(raw) > 128 * 1024:
        raise ValueError("ModelSlim recipe exceeds the size limit")
    definition = yaml.safe_load(raw)
    if not isinstance(definition, dict):
        raise ValueError("Invalid ModelSlim recipe")
    metadata = definition.get("metadata", {})
    spec = definition.get("spec", {})
    if (definition.get("apiversion") != "multimodal_vlm_modelslim_v1" or
            not isinstance(metadata, dict) or not isinstance(spec, dict) or
            metadata.get("config_id") != RECIPE_ID or
            metadata.get("verified_model_types") != [MODEL_TYPE] or
            metadata.get("label") != {"w_bit": 8, "a_bit": 8, "is_sparse": False, "kv_cache": False}):
        raise ValueError(f"Use the official msModelSlim {MODELSLIM} {RECIPE_ID} recipe")
    converters = spec.get("process")
    saver = spec.get("save")
    if (not isinstance(converters, list) or not all(isinstance(row, dict) for row in converters) or
            [entry.get("type") for entry in converters] != ["iter_smooth", "linear_quant"] or
            not isinstance(saver, list) or len(saver) != 1 or not isinstance(saver[0], dict) or
            saver[0].get("type") != "ascendv1_saver"):
        raise ValueError("Require the upstream Iterative Smooth, Linear Quant, AscendV1 pipeline")
    qconfig = converters[1].get("qconfig", {})
    if not isinstance(qconfig, dict):
        raise ValueError("Malformed linear quantization configuration")
    for name, scope in (("act", "per_tensor"), ("weight", "per_channel")):
        config = qconfig.get(name, {})
        if not isinstance(config, dict) or (config.get("scope"), config.get("dtype")) != (scope, "int8"):
            raise ValueError("The W8A8 recipe must use static per-tensor activations and per-channel weights")
    spec["dataset"] = str(calibration)
    return yaml.safe_dump(definition, sort_keys=False, allow_unicode=True)


def _run_modelslim(argv, workdir):
    if version("msmodelslim") != MODELSLIM or version("transformers") != TRANSFORMERS:
        raise ValueError(f"Install msmodelslim {MODELSLIM} and transformers {TRANSFORMERS}")
    executable = Path(sys.executable).absolute().with_name("msmodelslim")
    if not executable.is_file():
        raise ValueError("ModelSlim console entry point is missing from this Python environment")
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    # Probe arithmetic before loading model parameters. No CPU fallback is
    # allowed during device selection.
    probe = ("import torch, torch_npu\n"
             "if not torch.npu.is_available(): raise RuntimeError('Ascend NPU unavailable')\n"
             "x = torch.ones((2, 2), device='npu:0'); y = x + x\n"
             "torch.npu.synchronize()\n"
             "if y.device.type != 'npu' or y.cpu().tolist() != [[2, 2], [2, 2]]:\n"
             "    raise RuntimeError('Unexpected Ascend arithmetic result')\n")
    with (workdir / "modelslim.log").open("xb") as log:
        subprocess.run([sys.executable, "-c", probe], cwd=workdir, env=env, check=True,
                       stdout=log, stderr=subprocess.STDOUT, timeout=90)
        subprocess.run([str(executable), *argv[1:]], cwd=workdir, env=env, check=True,
                       stdout=log, stderr=subprocess.STDOUT)


def prepare_ptq(model, model_revision, calibration, workdir, *, recipe=None, execute=False):
    """Write a replay record and optionally produce and validate AscendV1 weights."""
    require_revision(model_revision)
    model, calibration, workdir = (Path(value).resolve() for value in (model, calibration, workdir))
    if workdir.is_relative_to(model) or workdir.is_relative_to(calibration):
        raise ValueError("Keep the PTQ work directory outside the input artifact trees")
    calibration_report = validate_calibration(calibration)
    model_files = baseline_inventory(model)
    recipe_path = workdir / "recipe.yaml"
    target = workdir / "weights"
    if recipe is None:
        recipe = distribution("msmodelslim").locate_file(
            f"msmodelslim/lab_practice/qwen3_vl/{RECIPE_ID}.yaml")
    recipe_digest = file_sha(recipe)
    if recipe_digest != RECIPE_SHA256:
        raise ValueError(f"Recipe digest differs from the official ModelSlim {MODELSLIM} PyPI wheel")
    recipe_text = _recipe(recipe, calibration)
    if file_sha(recipe) != recipe_digest:
        raise ValueError("Source recipe was changed during preparation")
    argv = ["msmodelslim", "quant", "--model_path", str(model), "--save_path", str(target),
            "--device", "npu", "--model_type", MODEL_TYPE, "--config_path", str(recipe_path),
            "--trust_remote_code", "False"]
    report = {
        "schema": 1, "status": "planned", "model_id": MODEL, "model_source_revision": model_revision,
        "model_files": model_files, "calibration": calibration_report, "recipe_source_sha256": recipe_digest,
        "modelslim_version": MODELSLIM, "transformers_version": TRANSFORMERS,
        "argv": argv, "quantized_output": str(target),
    }
    with new_output_dir(workdir) as staging:
        staged_recipe = staging / recipe_path.name
        staged_recipe.write_text(recipe_text, encoding="utf-8")
        report["recipe_sha256"] = file_sha(staged_recipe)
        write_json(staging / "ptq.json", report)

    if execute:
        try:
            _run_modelslim(argv, workdir)
            report["quantized_files"] = quantized_inventory(target)
            report["status"] = "artifacts_checked"
        except (ValueError, OSError, subprocess.SubprocessError, ImportError) as exc:
            report["status"] = "failed"
            report["error_type"] = type(exc).__name__
            raise
        finally:
            write_json(workdir / "ptq.json", report)
    return report
