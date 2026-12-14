"""Offline 1214 snapshot checks and an explicit, single-turn Flash comparison."""

import argparse
import base64
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

WEIGHTS = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
REVISION = "8108c1f477ea07125394e8be834696f6f9b13cfe"
API_MODEL = "deepseek-flash"
SHARDS = tuple(f"model-{i:05d}-of-00048.safetensors" for i in range(1, 49))


def read_small(path, limit):
    if not path.is_file() or not 0 < path.stat().st_size <= limit:
        raise ValueError(f"missing, empty or oversized file: {path.name}")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"size limit exceeded: {path.name}")
    return data


def check_snapshot(root):
    """Check the original HF layout without loading tensors or executing model code."""
    raw = read_small(root / "config.json", 1 << 20)
    config = json.loads(raw)
    if not isinstance(config, dict) or config.get("model_type") != "deepseek_v41":
        raise ValueError("expected deepseek_v41 in config.json")
    read_small(root / "chat_template.jinja", 1 << 20)
    index = root / "model.safetensors.index.json"
    if index.exists():
        obj = json.loads(read_small(index, 64 << 20))
        mapping = obj.get("weight_map") if isinstance(obj, dict) else None
        if not isinstance(mapping, dict) or set(mapping.values()) != set(SHARDS):
            raise ValueError("unexpected shard set in weight_map")
    total = 0
    for name in SHARDS:
        path = root / name
        if not path.is_file():
            raise ValueError(f"missing shard: {name}")
        with path.open("rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            length = int.from_bytes(stream.read(8), "little")
            if not 2 <= length <= min(100_000_000, size - 9):
                raise ValueError(f"invalid safetensors header or LFS pointer: {name}")
            header = json.loads(stream.read(length))
        if not isinstance(header, dict):
            raise ValueError(f"invalid tensor table: {name}")
        spans = []
        for key, entry in header.items():
            if key == "__metadata__":
                continue
            offsets = entry.get("data_offsets") if isinstance(entry, dict) else None
            if (not isinstance(offsets, list) or len(offsets) != 2
                    or any(type(n) is not int for n in offsets)):
                raise ValueError(f"invalid tensor offsets: {name}")
            spans.append(offsets)
        end = 0
        for start, stop in sorted(spans):
            if start != end or stop < start:
                raise ValueError(f"discontinuous tensor data: {name}")
            end = stop
        if end + 8 + length != size:
            raise ValueError(f"shard length mismatch: {name}")
        total += size
    return {"check": "layout_only", "expected_weights": WEIGHTS, "target_hf_revision": REVISION,
            "config_sha256": hashlib.sha256(raw).hexdigest(), "shards": len(SHARDS),
            "weight_bytes": total}


def complete(prompt, image=None, *, hosted=False, port=8001, model=WEIGHTS):
    """Only --hosted selects the official API. Local calls never inherit API keys."""
    if not prompt.strip() or len(prompt) > 32768 or not model.strip() or not 1 <= port <= 65535:
        raise ValueError("invalid prompt, served model name or port")
    content = [{"type": "text", "text": prompt}]
    if image:
        data = read_small(image, 8 << 20)
        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            mime = "image/png"
        elif data.startswith(b"\xff\xd8\xff"):
            mime = "image/jpeg"
        else:
            raise ValueError("expected one PNG or JPEG")
        url = f"data:{mime};base64," + base64.b64encode(data).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": url}})
    headers = {"Content-Type": "application/json"}
    if hosted:
        key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        if not key or not key.isascii() or not key.isprintable():
            raise ValueError("set DEEPSEEK_API_KEY for hosted inference")
        model = API_MODEL
        headers["Authorization"] = "Bearer " + key
        conn = http.client.HTTPSConnection("api.deepseek.com", timeout=120)
    else:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    body = {"model": model, "messages": [{"role": "user", "content": content}],
            "stream": False, "max_tokens": 2048}
    if hosted:
        body["thinking"] = {"type": "disabled"}
    started = time.perf_counter()
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body).encode(), headers)
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"chat completion failed: HTTP {response.status}")
        raw = response.read((2 << 20) + 1)
    finally:
        conn.close()
    elapsed = (time.perf_counter() - started) * 1000
    if len(raw) > 2 << 20:
        raise ValueError("response exceeds 2 MiB")
    try:
        reply = json.loads(raw)
        choice = reply["choices"][0]
        text = choice["message"]["content"]
    except (TypeError, KeyError, IndexError, ValueError) as exc:
        raise ValueError("invalid chat completion") from exc
    if not hosted and reply.get("model") != model:
        raise ValueError("local service did not report the requested model")
    if choice.get("finish_reason") != "stop" or not isinstance(text, str) or not text.strip():
        raise ValueError("incomplete response or no final text")
    return {"requested_model": model, "reported_model": reply.get("model"),
            "hosted": hosted, "latency_ms": round(elapsed, 3), "text": text}


def scores(path):
    """Read externally graded tasks, including failures and timeouts."""
    rows = json.loads(read_small(path, 8 << 20))
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a nonempty JSON array")
    tasks = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("expected a task object")
        task, ok, ms = (row.get(k) for k in ("id", "passed", "elapsed_ms"))
        if (not isinstance(task, str) or not task.strip() or task in tasks or type(ok) is not bool
                or type(ms) not in (int, float) or not 0 < ms <= 1e12 or not math.isfinite(ms)):
            raise ValueError("expected unique id, boolean passed and positive elapsed_ms")
        tasks[task] = (ok, ms)
    return tasks


def compare(before, after):
    """Compare accuracy and median end-to-end time on the same tasks."""
    a, b = scores(before), scores(after)
    if a.keys() != b.keys():
        raise ValueError("task IDs differ")
    def metrics(rows):
        return {"passed": sum(ok for ok, _ in rows.values()),
                "median_ms": statistics.median(ms for _, ms in rows.values())}
    x, y = metrics(a), metrics(b)
    better = y["passed"] >= x["passed"] and y["median_ms"] <= x["median_ms"] and x != y
    return {"tasks": len(a), "baseline": x, "candidate": y, "pareto_improvement": better,
            "regressed_ids": sorted(k for k in a if a[k][0] and not b[k][0])}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check").add_argument("directory", type=Path)
    infer = commands.add_parser("infer")
    infer.add_argument("--prompt", required=True)
    infer.add_argument("--image", type=Path)
    infer.add_argument("--hosted", action="store_true", help="send prompt and image to DeepSeek")
    infer.add_argument("--port", type=int)
    infer.add_argument("--served-model")
    pair = commands.add_parser("compare")
    pair.add_argument("baseline", type=Path)
    pair.add_argument("candidate", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            result = check_snapshot(args.directory)
        elif args.command == "compare":
            result = compare(args.baseline, args.candidate)
        else:
            if args.hosted and (args.port is not None or args.served_model is not None):
                parser.error("--hosted cannot take local service options")
            result = complete(args.prompt, args.image, hosted=args.hosted,
                              port=8001 if args.port is None else args.port,
                              model=WEIGHTS if args.served_model is None else args.served_model)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0
    except (OSError, ValueError, TypeError, http.client.HTTPException) as error:
        print(f"deepseek: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
