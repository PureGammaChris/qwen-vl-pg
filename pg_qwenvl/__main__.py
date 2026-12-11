"""CLI for service deployment, local media inference and smoke checks."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path

from . import DEFAULT_BASE_URL, DEFAULT_MODEL, __version__
from .client import Client, ClientError, Media
from .deploy import IMAGES, MODELS, Profile, probe, run_container, verify_host
from .qualification import qualify
from .smoke import run as run_smoke


class _AddMedia(argparse.Action):
    def __call__(self, parser, namespace, value, option_string=None):
        current = list(getattr(namespace, self.dest) or ())
        current.append(Media(option_string.removeprefix("--"), Path(value)))
        setattr(namespace, self.dest, current)


def _device_ids(value: str) -> tuple[int, ...]:
    try:
        return tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("device IDs must be comma-separated integers") from error


def _client_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--timeout", type=float, default=90.0)


def _profile_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--backend", choices=IMAGES, required=True)
    parser.add_argument("--model", choices=MODELS, default=DEFAULT_MODEL)
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--revision", help="40-character model repository commit SHA")
    weights.add_argument("--checkpoint-dir", type=Path, help="local merged Qwen3-VL weights")
    parser.add_argument("--quantization", choices=("ascend",), help="candidate local 4B Ascend W8A8 path")
    parser.add_argument("--devices", type=_device_ids, default=(0,), help="host indices such as 0 or 0,1")
    parser.add_argument("--a3-device-nodes", type=_device_ids, help="A3 physical device nodes, default 0,1")
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--max-seqs", type=int, default=4)
    parser.add_argument("--images", type=int, default=4)
    parser.add_argument("--videos", type=int, default=1)
    parser.add_argument("--video-frames", type=int, default=12)
    parser.add_argument("--memory-fraction", type=float, default=0.82)
    parser.add_argument("--graphs", action="store_true", help="allow the engine's device graph optimizations")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "pg-qwenvl")
    parser.add_argument("--container-image", help="matching registry mirror or immutable digest")
    parser.add_argument("--offline", action="store_true", help="load from local Hugging Face cache/checkpoint")


def _profile(args) -> Profile:
    return Profile(
        backend=args.backend, model=args.model, revision=args.revision,
        checkpoint=args.checkpoint_dir, quantization=args.quantization,
        devices=args.devices, a3_device_nodes=args.a3_device_nodes,
        context=args.context, max_seqs=args.max_seqs, images=args.images,
        videos=args.videos, video_frames=args.video_frames,
        memory_fraction=args.memory_fraction, graphs=args.graphs,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"pg-qwenvl {__version__}")
    commands = parser.add_subparsers(required=True, dest="command")

    serve = commands.add_parser("serve", help="start a pinned accelerator container")
    _profile_options(serve)
    serve.add_argument("--port", type=int, default=8000, help="host loopback port")
    serve.add_argument("--name", default="pg-qwenvl")
    mode = serve.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="print Docker argv without running it")
    mode.add_argument("--preflight-only", action="store_true", help="probe hardware then exit")

    gate = commands.add_parser("qualify", help="record an accelerator deployment from a Git checkout")
    _profile_options(gate)
    gate.add_argument("--fixtures", type=Path, required=True, help="versioned fixture JSON manifest")
    gate.add_argument("--evidence-dir", type=Path, required=True, help="new directory for evidence.json")
    gate.add_argument("--startup-timeout", type=float, default=900.0)
    gate.add_argument("--request-timeout", type=float, default=120.0)
    gate.add_argument("--retain-text", action="store_true", help="retain private model answers and exact references")
    gate.add_argument("--eval-data", type=Path, help="optional gold-free pg_eval corpus for this same container")
    gate.add_argument("--eval-split", choices=("dev", "test"), default="test")
    gate.add_argument("--eval-max-tokens", type=int, default=64)

    infer = commands.add_parser("infer", help="send text or local image/video inputs as a chat request")
    _client_options(infer)
    infer.add_argument("--prompt", required=True)
    infer.add_argument("--image", dest="media", action=_AddMedia)
    infer.add_argument("--video", dest="media", action=_AddMedia)
    infer.add_argument("--max-tokens", type=int, default=256)

    smoke = commands.add_parser("smoke", help="check text, images and optional labeled MP4")
    _client_options(smoke)
    smoke.add_argument("--video", type=Path)
    smoke.add_argument("--video-prompt")
    smoke.add_argument("--video-expected")

    inside = commands.add_parser("_inside", help="internal container preflight")
    inside.add_argument("--backend", choices=IMAGES, required=True)
    inside.add_argument("--device-count", type=int, required=True)
    inside.add_argument("--checkpoint", type=Path)
    inside.add_argument("--model", choices=MODELS, default=DEFAULT_MODEL)
    inside.add_argument("engine", nargs=argparse.REMAINDER)
    return parser


def _as_json(value, *, stream=None) -> None:
    print(json.dumps(value, ensure_ascii=False, allow_nan=False), file=stream or sys.stdout, flush=True)


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "serve":
            profile = _profile(args)
            command = profile.docker_argv(
                checkout=Path(__file__).resolve().parent.parent,
                cache=args.cache, name=args.name, port=args.port, image=args.container_image,
                offline=args.offline, preflight_only=args.preflight_only,
            )
            if args.dry_run:
                print(shlex.join(command))
                return 0
            verify_host(profile)
            args.cache.mkdir(parents=True, exist_ok=True)
            return run_container(command)
        if args.command == "qualify":
            checkout = Path(__file__).resolve().parent.parent
            if not (checkout / ".git").exists():
                raise RuntimeError("qualification requires a Git checkout; run python -m pg_qwenvl from its root")
            record = qualify(
                _profile(args), checkout=checkout,
                fixtures=args.fixtures, evidence_dir=args.evidence_dir, cache=args.cache,
                image=args.container_image, offline=args.offline,
                startup_timeout=args.startup_timeout, request_timeout=args.request_timeout,
                retain_text=args.retain_text, eval_data=args.eval_data,
                eval_split=args.eval_split, eval_max_tokens=args.eval_max_tokens,
            )
            _as_json({"ok": record["ok"], "evidence": str(args.evidence_dir / "evidence.json")})
            return 0 if record["ok"] else 1
        if args.command == "_inside":
            details = probe(args.backend, args.device_count, args.checkpoint, args.model)
            command = args.engine[1:] if args.engine[:1] == ["--"] else args.engine
            if command:
                if command[:2] != ["vllm", "serve"]:
                    raise ValueError("expected vLLM server command")
                _as_json({"preflight": details}, stream=sys.stderr)
                os.execvp(command[0], command)
            _as_json({"preflight": details})
            return 0
        client = Client(base_url=args.base_url, model=args.model, timeout=args.timeout)
        if args.command == "infer":
            _as_json(client.complete(prompt=args.prompt, media=args.media or (), max_tokens=args.max_tokens))
            return 0
        result = run_smoke(
            client, video=args.video, video_prompt=args.video_prompt, video_expected=args.video_expected
        )
        _as_json(result)
        return 0 if result["ok"] else 1
    except (ClientError, ValueError, RuntimeError, OSError) as error:
        print(f"pg-qwenvl: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
