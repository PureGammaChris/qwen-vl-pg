"""CLI for multimodal fixture generation, inference, scoring, and review."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from .compare import compare_models, item_panel
from .fixtures import FAMILIES, SPLIT_SIZES, make_fixtures
from .rubric import review_report
from .runner import _build_backend, evaluate
from .verify import load_gold, load_predictions, load_tasks, read_jsonl, score_predictions, summarize


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fixture = commands.add_parser("fixtures", help="Generate reproducible media, tasks, and separate gold")
    fixture.add_argument("--output", required=True, type=Path)
    fixture.add_argument("--seed", type=int, default=42)
    fixture.add_argument("--include-video", action="store_true", help="Add local MP4 fixtures via FFmpeg")
    fixture.add_argument("--video-groups-per-split", type=int, help="Override paired video groups per split")
    fixture.add_argument("--cjk-font", type=Path, help="Optional local CJK font; requires Pillow")
    fixture.add_argument("--font-index", type=int, default=0, help="Face index for an optional font collection")
    validate = commands.add_parser("validate", help="Validate assets, schema, split groups, and gold")
    validate.add_argument("--data", required=True, type=Path)
    validate.add_argument("--tasks-only", action="store_true", help="Validate the task manifest without gold labels")

    def split_options(name, help_):
        command = commands.add_parser(name, help=help_)
        command.add_argument("--data", required=True, type=Path)
        command.add_argument("--split", default="test", choices=tuple(SPLIT_SIZES))
        command.add_argument("--family", choices=FAMILIES, help="Select one task family within the split")
        return command

    run = split_options("run", "Run an Ascend adapter on one split without reading gold")
    run.add_argument("--backend", choices=("llava", "qwen"), required=True)
    run.add_argument("--model", required=True, help="Local checkpoint directory or the model to request from the service")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--timings", type=Path, help="Optional per-item end-to-end timing JSONL")
    run.add_argument("--device", default="npu:0", help="LLaVA device name")
    run.add_argument("--precision", choices=("auto", "float16", "bfloat16", "float32"), default="auto",
                     help="LLaVA runtime precision")
    run.add_argument("--runtime-report", type=Path, help="Optional LLaVA report from the loaded runtime")
    run.add_argument("--revision", help="LLaVA checkpoint revision")
    run.add_argument("--offline", action="store_true", help="Use only locally available LLaVA model files")
    run.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="Qwen service API base URL")
    run.add_argument("--timeout", type=float, default=120, help="Qwen request deadline in seconds")
    run.add_argument("--max-tokens", type=int, default=64)
    run.add_argument("--video-frames", type=int, default=8, help="Number of native LLaVA video frames to sample")
    score = split_options("score", "Score one model's predictions")
    score.add_argument("--predictions", required=True, type=Path)
    cmp_ = split_options("compare", "Paired accuracy changes and cluster confidence intervals")
    cmp_.add_argument("--baseline", required=True, type=Path)
    cmp_.add_argument("--candidate", required=True, type=Path)
    cmp_.add_argument("--resamples", type=int, default=2000)
    cmp_.add_argument("--seed", type=int, default=42)
    panel = split_options("panel", "Review item difficulty and separation across several runs")
    panel.add_argument("--predictions", action="append", required=True, type=Path)
    review = split_options("review", "Summarize human or judge acceptance and agreement")
    review.add_argument("--reviews", required=True, type=Path)
    review.add_argument("--rater-a", required=True)
    review.add_argument("--rater-b", required=True)
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    status = 0
    try:
        if args.command == "fixtures":
            make_fixtures(
                args.output, seed=args.seed, cjk_font=args.cjk_font, font_index=args.font_index,
                include_video=args.include_video, video_groups_per_split=args.video_groups_per_split,
            )
            result = {"fixture_root": str(args.output), "seed": args.seed, "synthetic": True}
        elif args.command == "validate":
            tasks = load_tasks(args.data)
            if not args.tasks_only:
                load_gold(args.data, tasks)
            result = {
                "tasks": len(tasks), "groups": len({task["group"] for task in tasks.values()}),
                "validated_gold": not args.tasks_only,
                "by_family": dict(sorted(Counter(task["family"] for task in tasks.values()).items())),
            }
        else:
            selected = (args.split,)
            split_tasks = load_tasks(args.data, selected)
            tasks = {item_id: task for item_id, task in split_tasks.items()
                     if args.family is None or task["family"] == args.family}
            if not tasks:
                raise ValueError(f"No {args.family} tasks in split {args.split}")
            if args.command == "run":
                if not 1 <= args.max_tokens <= 4096:
                    raise ValueError("max-tokens must be between 1 and 4096")
                if not 1 <= args.video_frames <= 16:
                    raise ValueError("video-frames must be between 1 and 16")
                if args.backend == "llava" and args.video_frames < 3 and any("video" in task for task in tasks.values()):
                    raise ValueError("Temporal tasks require at least three video frames")
                if args.backend == "qwen" and (args.runtime_report is not None or args.precision != "auto"):
                    raise ValueError("Configure precision and runtime evidence on the Qwen serving host")
                output_paths = tuple(path for path in (args.output, args.timings, args.runtime_report) if path is not None)
                if len({path.resolve() for path in output_paths}) != len(output_paths):
                    raise ValueError("Each output path must be different")
                for path in output_paths:
                    if not path.parent.is_dir():
                        raise ValueError(f"Output directory does not exist or is not a directory: {path.parent}")
                    if path.exists():
                        raise ValueError(f"Output already exists: {path}")
                backend = _build_backend(args)
                if args.runtime_report is not None:
                    with args.runtime_report.open("x", encoding="utf-8") as stream:
                        json.dump(backend.runtime_report, stream, ensure_ascii=False, allow_nan=False)
                        stream.write("\n")
                result, status = evaluate(args.data, tasks, args.output, backend, args.timings)
            elif args.command == "review":
                result = review_report(
                    split_tasks, read_jsonl(args.reviews), args.rater_a, args.rater_b, family=args.family,
                )
            else:
                gold = load_gold(args.data, split_tasks, selected)

                def load_outcomes(path):
                    return score_predictions(tasks, gold, load_predictions(path, split_tasks))

                if args.command == "score":
                    result = summarize(tasks, load_outcomes(args.predictions))
                elif args.command == "compare":
                    result = compare_models(
                        tasks, load_outcomes(args.baseline), load_outcomes(args.candidate),
                        resamples=args.resamples, seed=args.seed,
                    )
                else:
                    if len(set(path.resolve() for path in args.predictions)) != len(args.predictions):
                        raise ValueError("Each panel run must use a distinct predictions file")
                    result = item_panel(tasks, [load_outcomes(path) for path in args.predictions])
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        return status
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"pg_eval: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
