"""Command-line workflows for Ascend PTQ, teacher curation and offline gates."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .data import curate_teacher, prepare_calibration
from .gate import release_gate
from .ptq import prepare_ptq


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    calibration = commands.add_parser("calibration", help="Export grouped train-only image/prompt pairs for ModelSlim")
    calibration.add_argument("--tasks-root", type=Path, required=True)
    calibration.add_argument("--output", type=Path, required=True)
    calibration.add_argument("--limit", type=int, default=30)
    calibration.add_argument("--min-groups", type=int, default=3)

    distill = commands.add_parser("distill", help="Filter train-only teacher outputs to a LoRA manifest")
    distill.add_argument("--tasks-root", type=Path, required=True)
    distill.add_argument("--predictions", type=Path, required=True)
    distill.add_argument("--output", type=Path, required=True)
    distill.add_argument("--teacher-model", required=True)
    distill.add_argument("--teacher-revision", required=True)
    distill.add_argument("--minimum-iou", type=float, default=0.9)
    distill.add_argument("--min-accept-rate", type=float, default=0.5)
    distill.add_argument("--min-family-accept-rate", type=float, default=0.0)
    distill.add_argument("--require-complete-groups", action="store_true")

    teacher = commands.add_parser("teacher-run", help="Collect and verify answers from a loopback teacher")
    teacher.add_argument("--tasks-root", type=Path, required=True)
    teacher.add_argument("--output", type=Path, required=True)
    teacher.add_argument("--teacher-model", required=True)
    teacher.add_argument("--teacher-revision", required=True)
    teacher.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    teacher.add_argument("--api-key-env", help="Explicit environment variable name for the loopback service")
    teacher.add_argument("--timeout", type=float, default=120.0)
    teacher.add_argument("--max-tokens", type=int, default=64)
    teacher.add_argument("--max-requests", type=int, default=256)
    teacher.add_argument("--max-request-errors", type=int, default=0)
    teacher.add_argument("--minimum-iou", type=float, default=0.9)
    teacher.add_argument("--min-accept-rate", type=float, default=0.5)
    teacher.add_argument("--min-family-accept-rate", type=float, default=0.25)
    teacher.add_argument("--allow-partial-groups", dest="require_complete_groups", action="store_false")

    ptq = commands.add_parser("ptq", help="Plan or execute Qwen3-VL-4B W8A8 PTQ in a new work directory")
    ptq.add_argument("--model", type=Path, required=True)
    ptq.add_argument("--model-revision", required=True)
    ptq.add_argument("--recipe", type=Path, help="Exact recipe extracted from the pinned ModelSlim wheel")
    ptq.add_argument("--calibration", type=Path, required=True)
    ptq.add_argument("--workdir", type=Path, required=True)
    ptq.add_argument("--execute", action="store_true", help="Run ModelSlim on a visible Ascend device")

    gate = commands.add_parser("gate", help="Compare held-out baseline and candidate quality and latency")
    gate.add_argument("--tasks-root", type=Path, required=True)
    gate.add_argument("--baseline", type=Path, required=True)
    gate.add_argument("--candidate", type=Path, required=True)
    gate.add_argument("--split", choices=("dev", "test"), default="dev")
    gate.add_argument("--max-accuracy-drop", type=float, default=0.02)
    gate.add_argument("--max-slice-drop", type=float, default=0.05)
    gate.add_argument("--min-accuracy", type=float, default=0.5)
    gate.add_argument("--min-coverage", type=float, default=0.9)
    gate.add_argument("--baseline-timings", type=Path)
    gate.add_argument("--candidate-timings", type=Path)
    gate.add_argument("--max-p95-ratio", type=float)
    gate.add_argument("--output", type=Path, required=True)
    return parser


def main(argv=None):
    args = vars(_parser().parse_args(argv))
    command = args.pop("command")
    if "tasks_root" in args:
        args["root"] = args.pop("tasks_root")
    try:
        if command == "calibration":
            report = prepare_calibration(**args)
        elif command == "distill":
            report = curate_teacher(**args)
        elif command == "teacher-run":
            from .teacher import run_teacher

            report = run_teacher(**args)
            print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
            return 0 if report["passed"] else 2
        elif command == "ptq":
            report = prepare_ptq(**args)
        else:
            output = args.pop("output")
            report = release_gate(**args)
            with output.open("x", encoding="utf-8") as destination:
                json.dump(report, destination, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
                destination.write("\n")
            print(json.dumps({"passed": report["passed"], "reasons": report["reasons"]}, ensure_ascii=False))
            return 0 if report["passed"] else 2
        print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
        return 0
    except (ValueError, OSError, RuntimeError, ImportError, subprocess.SubprocessError) as exc:
        print(f"{command}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
