"""Command line for a private, resumable Qwen multimodal batch."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from pg_qwenvl.client import ClientError

from . import state
from .runner import FLASH_PROFILE, run


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    launch = commands.add_parser("run", help="create or resume a batch")
    launch.add_argument("--manifest", type=Path, required=True)
    launch.add_argument("--workdir", type=Path, required=True)
    launch.add_argument("--media-root", type=Path)
    launch.add_argument("--profile", choices=("default", FLASH_PROFILE), default="default",
                        help="deepseek-1214 uses a separate loopback server and a fixed model ID")
    launch.add_argument("--base-url", help="OpenAI-compatible endpoint, default port 8000 or 8001 for Flash")
    launch.add_argument("--model", help="exact served ID, defaults to Qwen3-VL unless using a profile")
    launch.add_argument("--parallel", type=int, default=2)
    launch.add_argument("--record-timing", action="store_true",
                        help="lock concurrency on resume and export version 2 per-request wall times")
    launch.add_argument("--request-timeout", type=float, default=90.0)
    launch.add_argument("--max-attempts", type=int, default=1)
    launch.add_argument("--retry-uncertain", action="store_true", help="retry unresolved dispatches if budget remains")
    launch.add_argument("--allow-remote", action="store_true", help="allow an explicitly configured remote HTTPS endpoint")
    read = commands.add_parser("status", help="read counts for the current durable state")
    read.add_argument("--workdir", type=Path, required=True)
    export = commands.add_parser("export", help="write ordered JSONL without replacing another file")
    export.add_argument("--workdir", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    return parser


def _out(payload) -> None:
    print(json.dumps(payload, ensure_ascii=False, allow_nan=False, sort_keys=True))


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "run":
            summary = run(
                manifest=args.manifest, workdir=args.workdir, root=args.media_root,
                profile=args.profile, origin=args.base_url, model=args.model, request_timeout=args.request_timeout,
                parallel=args.parallel, max_attempts=args.max_attempts, record_timing=args.record_timing,
                retry_uncertain=args.retry_uncertain, allow_remote=args.allow_remote,
            )
            _out(summary)
            return 0 if summary["ok"] else 1
        with state.layout(args.workdir, write=False) as db:
            if args.command == "status":
                _out(state.summary(db))
            else:
                _out({"version": state.export_version(state.identity(db)),
                      "rows": state.export(db, args.output), "output": str(args.output)})
            return 0
    except KeyboardInterrupt:
        print("pg-vl-batch: stopping after committing completed requests", file=sys.stderr)
        return 130
    except (ClientError, ValueError, OSError, RuntimeError, sqlite3.Error) as error:
        print(f"pg-vl-batch: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
