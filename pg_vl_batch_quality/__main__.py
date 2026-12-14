"""Prepare and score offline Qwen multimodal batch evaluation cohorts."""

import argparse
import json
import sys
from pathlib import Path

from pg_eval.fixtures import FAMILIES

from .report import prepare, private_output, report


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Build inference-only JSONL without reading gold answers")
    score = commands.add_parser("score", help="Join batch output to verified task and gold ID, then summarize")
    for command in (prep, score):
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--split", choices=("dev", "test"), required=True)
        command.add_argument("--family", choices=FAMILIES)
    prep.add_argument("--max-tokens", type=int, default=64)
    prep.add_argument("--output", type=Path, required=True)
    score.add_argument("--manifest", type=Path, required=True)
    score.add_argument("--candidate", type=Path, required=True)
    score.add_argument("--baseline", type=Path)
    score.add_argument("--expect-candidate-model", help="reject a missing or different candidate model ID")
    score.add_argument("--expect-baseline-model", help="require a baseline export with this model ID")
    score.add_argument("--resamples", type=int, default=2000)
    score.add_argument("--min-accuracy", type=float)
    score.add_argument("--min-stop-rate", type=float)
    score.add_argument("--max-accuracy-drop", type=float)
    score.add_argument("--max-p95-ratio", type=float)
    score.add_argument("--output", type=Path)
    return parser


def main(argv=None):
    args = vars(_parser().parse_args(argv))
    command = args.pop("command")
    try:
        if command == "prepare":
            result = prepare(**args)
        else:
            output = args.pop("output")
            result = report(**args)
            if output is not None:
                with private_output(output) as (stream, _):
                    body = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
                    stream.write(body.encode("utf-8") + b"\n")
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))
        if command == "score" and result["gate"]["passed"] is False:
            return 2
        return 0
    except (ValueError, OSError, UnicodeError, RecursionError) as exc:
        print(f"pg-vl-batch-quality: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
