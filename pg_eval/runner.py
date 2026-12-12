"""Run model-facing tasks without opening any reference answers."""

import json
import re
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns

from .verify import media_kind, media_path


def _build_backend(args):
    if args.backend == "llava":
        from pg_llava import LlavaRuntime, RuntimeConfig

        model = LlavaRuntime.load(RuntimeConfig(model=args.model, device=args.device, revision=args.revision,
                                                precision=getattr(args, "precision", "auto"), offline=args.offline))

        def predict(prompt, path, kind):
            options = {"video": path, "video_frames": args.video_frames} if kind == "video" else {"images": [str(path)]}
            return model.generate(prompt, **options, max_new_tokens=args.max_tokens).text

        if getattr(args, "runtime_report", None) is not None:
            if Path(args.model).is_dir() or not re.fullmatch(r"[a-f0-9]{40}", args.revision or ""):
                raise ValueError("Runtime evidence requires a named Hugging Face model and its exact 40-character revision")
            resolved = getattr(model.model.config, "_commit_hash", None)
            if resolved != args.revision:
                raise ValueError("The loaded LLaVA snapshot does not match the requested revision")
            predict.runtime_report = {
                **model.metadata, "kind": "llava-eval-runtime", "model": args.model, "hf_revision": resolved,
                "max_new_tokens": args.max_tokens, "video_frames": args.video_frames, "warmup_requests": 0,
            }

    else:
        from pg_qwenvl.client import Client, Media

        model = Client(base_url=args.base_url, model=args.model, timeout=args.timeout, require_reported_model=True)

        def predict(prompt, path, kind):
            response = model.complete(
                prompt=prompt, media=(Media(kind, path),), max_tokens=args.max_tokens
            )
            if response["finish_reason"] != "stop":
                raise ValueError("evaluation response did not finish normally")
            return response["text"]

    return predict


def evaluate(root, tasks, output, predict, timings=None):
    """Capture raw text or typed runtime failures in an exclusive JSONL output."""
    accepted, errors = 0, 0
    with ExitStack() as stack:
        result = stack.enter_context(Path(output).open("x", encoding="utf-8", newline="\n"))
        timing_file = (
            stack.enter_context(Path(timings).open("x", encoding="utf-8", newline="\n"))
            if timings is not None else None
        )
        for item_id, item in tasks.items():
            row = {"id": item_id}
            try:
                path = media_path(root, item)
                kind = media_kind(item)
                started = perf_counter_ns()
                response = predict(item["prompt"], path, kind)
                latency_ms = max(1, perf_counter_ns() - started) / 1_000_000
                if not isinstance(response, str) or len(response) > 16384:
                    raise ValueError("Expected decoded model text of at most 16384 characters")
                # Reject unpaired surrogates before counting a success or writing its timing.
                response.encode("utf-8")
                row["text"] = response
                accepted += 1
            except (RuntimeError, ValueError, OSError, KeyError) as exc:
                # Exception text may include prompts, secrets, or local paths.
                row["error"] = type(exc).__name__
                errors += 1
            if "text" in row and timing_file is not None:
                timing_file.write(json.dumps({"id": item_id, "latency_ms": latency_ms}) + "\n")
                timing_file.flush()
            result.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            result.flush()
    return {"outputs": accepted, "runtime_errors": errors}, int(errors > 0)
