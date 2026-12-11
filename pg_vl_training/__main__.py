"""Auditable single-device Qwen3-VL image/text LoRA SFT."""

import argparse
import gc
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
from types import SimpleNamespace
import sys
import time

from .artifact import (
    adapter_artifact, base_artifact, new_directory, verified_merged, verified_training_pair, write_json,
)
from .data import audit
from .evaluation import compare, score_model, subset_digest, summarize
from .runtime import IGNORE, attach_adapter, encode, loss_sum, prepare_device, runtime_versions

PINNED_TRANSFORMERS = "4.57.6"
PINNED_PEFT = "0.18.1"


def _stack(device, dtype):
    if version("transformers") != PINNED_TRANSFORMERS or version("peft") != PINNED_PEFT:
        raise ValueError("install the pinned Transformers and PEFT versions in requirements.txt")
    torch, device, dtype = prepare_device(device, dtype)
    import peft
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    return torch, device, dtype, peft, AutoProcessor, Qwen3VLForConditionalGeneration


def _load_model(model_class, root, dtype):
    model, info = model_class.from_pretrained(
        root, dtype=dtype, attn_implementation="eager", use_safetensors=True,
        local_files_only=True, output_loading_info=True,
    )
    incomplete = tuple(key for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs") if info.get(key))
    if incomplete:
        raise ValueError(f"checkpoint did not load exactly: {', '.join(incomplete)}")
    return model


def _processor(processor_class, root, image_tokens=None):
    processor = processor_class.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    if type(processor).__name__ != "Qwen3VLProcessor":
        raise ValueError("expected the stock Qwen3VLProcessor")
    if not processor.chat_template:
        # The official 4B snapshot embeds the template in tokenizer_config.json.
        # ProcessorMixin v4.57.6 does not always copy that template on load.
        processor.chat_template = processor.tokenizer.chat_template
    if not isinstance(processor.chat_template, str) or not processor.chat_template.strip():
        raise ValueError("checkpoint requires a single Qwen3-VL Jinja chat template")
    if image_tokens is not None:
        edge = processor.image_processor.merge_size * processor.image_processor.patch_size
        patch_area = edge * edge
        processor.image_processor.size = {
            "shortest_edge": 4 * patch_area,
            "longest_edge": image_tokens * patch_area,
        }
    return processor


def _check_model_inputs(model, processor, max_tokens):
    vision = model.config.vision_config
    image_processor = processor.image_processor
    if (image_processor.patch_size, image_processor.temporal_patch_size, image_processor.merge_size,
            processor.image_token_id) != (vision.patch_size, vision.temporal_patch_size,
                                           vision.spatial_merge_size, model.config.image_token_id):
        raise ValueError("checkpoint and image processor disagree on image tokens or patch layout")
    if max_tokens > model.config.text_config.max_position_embeddings:
        raise ValueError("--max-tokens exceeds the model's positional capacity")


def _move_model(model, device):
    model.to(device)
    if any(parameter.device != device for parameter in model.parameters()):
        raise RuntimeError("model parameters did not move to the requested backend")
    return model


def _sample(torch, device, dtype, processor, args, root, row):
    try:
        inputs, labels, offset = encode(processor, row, row.open_image(root),
                                        args.max_tokens, args.max_image_tokens)
        token_count = int((labels != IGNORE).sum().item())
        inputs = {name: tensor.to(device=device, dtype=dtype) if torch.is_floating_point(tensor)
                  else tensor.to(device=device) for name, tensor in inputs.items()}
        return inputs, labels.to(device=device), offset, token_count
    except (ValueError, OSError) as error:
        raise ValueError(f"row {row.id}: {error}") from error


def _dev(torch, model, device, dtype, processor, args, root, rows):
    if not rows:
        return {}
    model.eval()
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for row in rows:
            inputs, labels, offset, count = _sample(torch, device, dtype, processor, args, root, row)
            value = loss_sum(torch, model, inputs, labels, offset).item()
            if not math.isfinite(value):
                raise RuntimeError(f"non-finite dev loss on row {row.id}")
            total_loss += value
            total_tokens += count
    return {"dev_response_nll": total_loss / total_tokens, "dev_supervised_tokens": total_tokens}


def train(args):
    if os.environ.get("WORLD_SIZE", "1") != "1":
        raise ValueError("this runner uses exactly one device; do not launch it as multi-process DDP")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("--lr must be finite and positive")
    if args.max_image_tokens + 4 >= args.max_tokens:
        raise ValueError("--max-tokens must leave room for chat text after image tokens")
    started = time.monotonic()
    root = args.image_root.resolve(strict=True)
    rows, data_report = audit(args.manifest, root)
    train_data = sorted((row for row in rows if row.split == "train"), key=lambda row: row.id)
    dev_data = sorted((row for row in rows if row.split == "dev"), key=lambda row: row.id)
    with new_directory(args.output) as stage:
        torch, device, dtype, peft, processor_class, model_class = _stack(args.device, args.dtype)
        base, base_report = base_artifact(args.model)
        torch.manual_seed(args.seed)
        rng = random.Random(args.seed)
        processor = _processor(processor_class, base, args.max_image_tokens)
        base_model = _load_model(model_class, base, dtype)
        _check_model_inputs(base_model, processor, args.max_tokens)
        model, parameters, targets = attach_adapter(base_model, peft, torch, args.rank, args.alpha)
        _move_model(model, device)
        opt = torch.optim.AdamW(parameters, lr=args.lr, foreach=False, fused=False)
        steps, summaries = 0, []
        for epoch in range(args.epochs):
            model.train()
            base_model.visual.eval()
            batch = train_data.copy()
            rng.shuffle(batch)
            epoch_tokens, epoch_loss, pending, seen = 0, 0.0, 0, 0
            opt.zero_grad(set_to_none=True)
            for i, row in enumerate(batch, start=1):
                inputs, labels, offset, count = _sample(torch, device, dtype, processor, args, root, row)
                loss = loss_sum(torch, model, inputs, labels, offset)
                value = loss.detach().item()
                if not math.isfinite(value):
                    raise RuntimeError(f"non-finite train loss on row {row.id}; adapter not saved")
                loss.backward()
                del loss, inputs, labels
                pending += count
                epoch_tokens += count
                epoch_loss += value
                seen += 1
                if i % args.accumulate == 0 or i == len(batch):
                    for parameter in parameters:
                        if parameter.grad is None:
                            raise RuntimeError("a configured LoRA parameter has no gradient")
                        parameter.grad.div_(pending)
                    torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True, foreach=False)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    pending = 0
                    steps += 1
                    if args.max_steps and steps >= args.max_steps:
                        break
            summary = {
                "epoch": epoch + 1,
                "optimizer_steps_total": steps,
                "train_rows_seen": seen,
                "train_supervised_tokens": epoch_tokens,
                "train_response_nll": epoch_loss / epoch_tokens,
                **_dev(torch, model, device, dtype, processor, args, root, dev_data),
            }
            summaries.append(summary)
            print(json.dumps(summary, sort_keys=True), file=sys.stderr)
            if args.max_steps and steps >= args.max_steps:
                break
        # Prohibit private local directory names in the portable adapter config.
        model.peft_config["default"].base_model_name_or_path = args.base_id
        model.save_pretrained(stage, safe_serialization=True, save_embedding_layers=False)
        report = {
            "schema_version": 1, "base_id": args.base_id, "base": base_report,
            "dataset": data_report, "adapter": adapter_artifact(stage),
            "runtime": runtime_versions(), "device": str(device), "dtype": args.dtype,
            "seed": args.seed, "elapsed_seconds": round(time.monotonic() - started, 3),
            "hyperparameters": {key: getattr(args, key) for key in (
                "max_tokens", "max_image_tokens", "epochs", "max_steps", "accumulate", "rank", "alpha", "lr",
            )},
            "trainable_parameters": sum(item.numel() for item in parameters),
            "target_modules": targets, "epochs": summaries,
        }
        write_json(stage / "training_report.json", report)
    return report


def merge(args):
    base, adapter_root, report = verified_training_pair(args.model, args.adapter)
    base_report = report["base"]
    with new_directory(args.output) as stage:
        _, device, dtype, peft, processor_class, model_class = _stack(args.device, args.dtype)
        model = _load_model(model_class, base, dtype).to(device)
        adapted = peft.PeftModel.from_pretrained(model, adapter_root, local_files_only=True)
        merged = adapted.merge_and_unload(safe_merge=True)
        merged.save_pretrained(stage, safe_serialization=True, max_shard_size="4GB")
        _processor(processor_class, base).save_pretrained(stage)
        _, merged_report = base_artifact(stage)
        receipt = {
            "schema_version": 1, "base": base_report, "adapter": report["adapter"],
            "merged": merged_report, "runtime": runtime_versions(), "device": str(device), "dtype": args.dtype,
        }
        # This receipt is kept out of the model's hashed control-file set.
        write_json(stage / "merge_receipt.json", receipt)
    return receipt


def evaluate(args):
    if os.environ.get("WORLD_SIZE", "1") != "1":
        raise ValueError("evaluation uses exactly one device")
    root = args.image_root.resolve(strict=True)
    rows, dataset = audit(args.manifest, root)
    selected = sorted((row for row in rows if row.split == args.split), key=lambda row: row.id)
    if not selected:
        raise ValueError(f"manifest has no {args.split} rows")
    with new_directory(args.output) as stage:
        base, adapter, run = verified_training_pair(args.model, args.adapter)
        if dataset != run.get("dataset"):
            raise ValueError("dataset differs from the audited training manifest")
        merged, merged_id = verified_merged(args.merged, run) if args.merged else (None, None)
        settings = run["hyperparameters"]
        max_tokens = settings["max_tokens"]
        image_tokens = settings["max_image_tokens"]
        if (type(max_tokens) is not int or type(image_tokens) is not int
                or not 32 <= max_tokens <= 8192 or not 4 <= image_tokens <= 1536
                or image_tokens + 4 >= max_tokens):
            raise ValueError("training report has invalid sequence or image token limits")
        options = SimpleNamespace(max_tokens=max_tokens, max_image_tokens=image_tokens)
        torch, device, dtype, peft, processor_class, model_class = _stack(args.device, args.dtype)
        processor = _processor(processor_class, base, image_tokens)
        generation_budget = None if args.nll_only else args.max_new_tokens

        def score(model):
            return score_model(
                torch, model, selected, lambda row: _sample(torch, device, dtype, processor, options, root, row),
                processor, generation_budget, max_tokens,
            )

        base_model = _load_model(model_class, base, dtype)
        _check_model_inputs(base_model, processor, max_tokens)
        _move_model(base_model, device)
        baseline = score(base_model)
        active = peft.PeftModel.from_pretrained(base_model, adapter, local_files_only=True)
        _move_model(active, device)
        trained = score(active)
        report = {
            "schema_version": 1,
            "method": "pg-vl-paired-heldout-v1",
            "split": args.split,
            "dataset": dataset,
            "holdout_sha256": subset_digest(selected),
            "device": str(device),
            "dtype": args.dtype,
            "runtime": runtime_versions(),
            "max_image_tokens": image_tokens,
            "max_tokens": max_tokens,
            "greedy_max_new_tokens": generation_budget,
            "artifacts": {"base": run["base"], "adapter": run["adapter"]},
            "results": {"base": summarize(baseline), "adapter": summarize(trained)},
            "paired": {"adapter_minus_base": compare(baseline, trained)},
        }
        if merged is not None:
            del active, base_model
            gc.collect()
            release = getattr(getattr(torch, device.type, None), "empty_cache", None)
            if release is not None:
                release()
            model = _load_model(model_class, merged, dtype)
            _check_model_inputs(model, processor, max_tokens)
            merged_rows = score(_move_model(model, device))
            report["artifacts"]["merged"] = merged_id
            report["results"]["merged"] = summarize(merged_rows)
            report["paired"]["merged_minus_adapter"] = compare(trained, merged_rows)
        write_json(stage / "evaluation_report.json", report)
    return report


def _bounded(low, high):
    def parse(raw):
        value = int(raw)
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"expected value in [{low}, {high}]")
        return value
    return parse


def _backend(parser):
    parser.add_argument("--device", required=True, help="npu:N, cuda:N or cpu")
    parser.add_argument("--dtype", required=True, choices=("bfloat16", "float32"))


def _data(parser):
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    inspect = sub.add_parser("audit", help="check schema, groups, split isolation and local images")
    _data(inspect)
    doctor = sub.add_parser("doctor", help="probe explicitly requested device and dtype")
    _backend(doctor)
    fit = sub.add_parser("train", help="fit a Qwen3-VL adapter from local input files")
    _data(fit)
    _backend(fit)
    fit.add_argument("--model", type=Path, required=True)
    fit.add_argument("--base-id", choices=("Qwen/Qwen3-VL-4B-Instruct", "Qwen/Qwen3-VL-8B-Instruct", "local-qwen3-vl"),
                     default="Qwen/Qwen3-VL-4B-Instruct", help="provenance label; model bytes are independently hashed")
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--max-image-tokens", type=_bounded(4, 1536), default=256)
    fit.add_argument("--max-tokens", type=_bounded(32, 8192), default=1024)
    fit.add_argument("--epochs", type=_bounded(1, 100), default=1)
    fit.add_argument("--max-steps", type=_bounded(1, 1_000_000))
    fit.add_argument("--accumulate", type=_bounded(1, 256), default=4)
    fit.add_argument("--rank", type=_bounded(1, 64), default=8)
    fit.add_argument("--alpha", type=_bounded(1, 256), default=16)
    fit.add_argument("--lr", type=float, default=1e-4)
    fit.add_argument("--seed", type=_bounded(0, 2**32 - 1), default=42)
    fuse = sub.add_parser("merge", help="merge the adapter into its exact verified base checkpoint")
    _backend(fuse)
    fuse.add_argument("--model", type=Path, required=True)
    fuse.add_argument("--adapter", type=Path, required=True)
    fuse.add_argument("--output", type=Path, required=True)
    score = sub.add_parser("evaluate", help="compare exact base, adapter and merged artifacts on a fixed split")
    _backend(score)
    _data(score)
    score.add_argument("--model", type=Path, required=True)
    score.add_argument("--adapter", type=Path, required=True)
    score.add_argument("--merged", type=Path)
    score.add_argument("--split", required=True, choices=("dev", "test"))
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--max-new-tokens", type=_bounded(1, 1024), default=128)
    score.add_argument("--nll-only", action="store_true", help="skip greedy generation")
    args = parser.parse_args(argv)
    try:
        if args.cmd == "audit":
            _, result = audit(args.manifest, args.image_root)
        elif args.cmd == "doctor":
            _, device, _ = prepare_device(args.device, args.dtype)
            result = {"device": str(device), "dtype": args.dtype, "runtime": runtime_versions(), "probe": "passed"}
        elif args.cmd == "train":
            result = train(args)
        elif args.cmd == "merge":
            result = merge(args)
        else:
            result = evaluate(args)
        print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False))
        return 0
    except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"pg_vl_training: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
