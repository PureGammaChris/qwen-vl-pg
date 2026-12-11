"""Build and reconstruct separated, reviewed pg_eval dataset packages."""

import argparse
import json
import sys
from pathlib import Path

from .partition import DEFAULT_WEIGHTS
from .release import assemble_scoring, build_release


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Validate reviewed inputs and publish a separated release")
    build.add_argument("--manifest", type=Path, required=True)
    build.add_argument("--media-root", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--seed", default="pg-dataset-v1", help="Fixed string for deterministic split assignment")
    build.add_argument("--weights", type=int, nargs=3, metavar=("TRAIN", "DEV", "TEST"), default=DEFAULT_WEIGHTS)
    build.add_argument("--near-duplicate-distance", type=int, help="Optional 64-bit image dHash radius, 0 to 8 (Pillow)")
    build.add_argument("--verify-decode", action="store_true", help="Decode PNGs with Pillow and MP4s with local FFmpeg")
    build.add_argument("--allow-license", action="append", help="Accept only these reviewed license identifiers")
    score = commands.add_parser("assemble-scoring", help="Verify a matching receipt and rebuild a private score root")
    score.add_argument("--model-input", type=Path, required=True)
    score.add_argument("--references", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            report = build_release(
                args.manifest, args.media_root, args.output, seed=args.seed, weights=args.weights,
                near_duplicate_distance=args.near_duplicate_distance,
                license_allow=set(args.allow_license) if args.allow_license else None, verify_decode=args.verify_decode,
            )
        else:
            report = assemble_scoring(args.model_input, args.references, args.output)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"pg_dataset: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
