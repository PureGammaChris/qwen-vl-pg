"""Seal a multimodal eval run and compare equivalent runs across devices."""
import argparse
import json
from pathlib import Path

from .evidence import compare, seal


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("seal", "compare"):
        command = commands.add_parser(name)
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--split", choices=("dev", "test"), required=True)
    capture = commands.choices["seal"]
    capture.add_argument("--bundle", type=Path, required=True)
    capture.add_argument("--engine", choices=("llava", "qwen"), required=True)
    capture.add_argument("--model", required=True)
    identity = capture.add_mutually_exclusive_group(required=True)
    identity.add_argument("--hf-revision")
    identity.add_argument("--checkpoint-sha256")
    capture.add_argument("--source-commit", required=True)
    capture.add_argument("--device", required=True)
    capture.add_argument("--mode", choices=("accelerator", "cpu-reference", "replay"), required=True)
    capture.add_argument("--cohort", choices=("synthetic", "heldout"), required=True)
    capture.add_argument("--precision", required=True)
    capture.add_argument("--max-tokens", type=int, required=True)
    capture.add_argument("--video-frames", type=int, required=True)
    capture.add_argument("--warmup-requests", type=int, required=True)
    compare_runs = commands.choices["compare"]
    for name in ("baseline", "candidate"):
        compare_runs.add_argument(f"--{name}", type=Path, required=True)
    compare_runs.add_argument("--purpose", choices=("portability", "replay"), required=True)
    for name in ("min-accuracy", "min-coverage", "max-accuracy-drop", "max-slice-drop", "max-p95-ratio"):
        compare_runs.add_argument(f"--{name}", type=float, required=name != "max-p95-ratio")
    compare_runs.add_argument("--min-groups", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "seal":
            identity = {"kind": "hf_revision" if args.hf_revision else "local_checkpoint",
                        "sha256_or_revision": args.hf_revision or args.checkpoint_sha256}
            protocol = {"precision": args.precision, "max_new_tokens": args.max_tokens,
                        "video_frames": args.video_frames, "warmup_requests": args.warmup_requests,
                        "decoding": "greedy", "concurrency": 1}
            result = seal(args.bundle, args.data, split=args.split, engine=args.engine, model=args.model,
                          model_identity=identity, source_commit=args.source_commit,
                          device=args.device, mode=args.mode, protocol=protocol, cohort=args.cohort)
        else:
            parameters = {key: value for key, value in vars(args).items() if key != "command"}
            result = compare(**parameters)
    except (OSError, TypeError, RuntimeError, ValueError, KeyError) as exc:
        parser.exit(2, f"pg_acceptance: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 1 if result.get("passed") is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
