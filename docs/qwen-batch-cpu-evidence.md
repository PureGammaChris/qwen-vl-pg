# Durable batch CPU evidence

> **Maintained by PG.**

The batch CLI processed text and two synthetic Chinese invoice images through a real local model server. The server used the official Qwen3-VL-2B-Instruct Q4_K_M weights and Q8_0 vision projector on CPU. See the [pinned checkpoint, engine, and fixtures](qwen-cpu-reference.md).

## Interruption and recovery

The test used one worker and an attempt budget of two. A loopback test observer sent each request to the model server unchanged. After the server returned HTTP 200 for the first invoice, the observer held the response and the test sent `SIGKILL` to the batch process. The model server kept running. The batch state had one saved success, one in-flight row, and one queued row at that point.

| Step | Exit code | Durable state | Observed endpoint calls |
| --- | --- | --- | --- |
| Initial run interrupted | Killed by `SIGKILL` | One success, one in flight, one pending | Text and first invoice |
| Resume with the same flags | 1 | Two successes, one uncertain | Second invoice only |
| Resume with `--retry-uncertain` | 0 | Three successes | First invoice only |
| Export | 0 | Three successful results in manifest order | None |

| Export ID | Input | Raw model output | Recorded attempts |
| --- | --- | --- | --- |
| `text-1` | Capital of France, in English | `Paris` | 1 |
| `ocr-1` | Invoice city, first generated page | `长沙` | 2 |
| `ocr-2` | Invoice city, second generated page | `武汉` | 1 |

The attempt ledger recorded the first `ocr-1` attempt as `uncertain` and its second attempt as `succeeded`. The observer recorded four total completions. Completed rows were reused across restarts. A request whose response is lost may already have run upstream, so explicitly retrying it can repeat computation. A separate trial with a 12-token cap on an arithmetic prompt produced `truncated_output` and no successful record for that row.

The run's ordered manifest SHA-256 was `0c82496fe4fae682375bbf43f3945691b09eedc19d5a2f61e1efde0918795d90`.

The run validates single-worker recovery, strict handling of truncated responses, and ordered export with these synthetic inputs. Video, parallel throughput, service-side job deduplication, Ascend, and CUDA require their own tests.

## Repeat the test on a local CPU server

Follow the [public model CPU reference](qwen-cpu-reference.md) for the model server flags and fixture generation. Keep the generated `cjk-pair` folder in `REF`. In the following commands, `URL` is the OpenAI-compatible loopback endpoint and `STATE` is a fresh batch path. For the interruption check, use a test observer to hold the first invoice response after the upstream call finishes, then terminate only the first batch process. Use the same observer address for all three invocations. Directly using the model server exercises normal batch operation.

```bash
WORK=$(mktemp -d)
STATE="$WORK/state"
URL=http://127.0.0.1:18086/v1
python - "$REF" "$WORK" <<'PY'
import hashlib
import json
from pathlib import Path
import shutil
import sys

ref, work = map(Path, sys.argv[1:])
(work / "input").mkdir()
rows = [{"version": 1, "id": "text-1", "max_tokens": 48, "media": [],
         "prompt": "In English, what city is the capital of France? Answer briefly."}]
for i in range(2):
    name = f"dev-003-{i}.png"
    image = work / "input" / name
    shutil.copyfile(ref / "cjk-pair" / "images" / name, image)
    rows.append({"version": 1, "id": f"ocr-{i + 1}", "max_tokens": 16,
                 "prompt": "请读取发票上的开票城市。只输出城市名称。",
                 "media": [{"kind": "image", "path": image.relative_to(work).as_posix(),
                            "sha256": hashlib.sha256(image.read_bytes()).hexdigest()}]})
(work / "requests.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                                    encoding="utf-8")
PY

run=(python -m pg_vl_batch run --manifest "$WORK/requests.jsonl" --workdir "$STATE"
     --base-url "$URL" --model pg-qwen3-vl-2b-cpu --parallel 1 --max-attempts 2)
"${run[@]}"
python -m pg_vl_batch status --workdir "$STATE"
"${run[@]}"
"${run[@]}" --retry-uncertain
python -m pg_vl_batch export --workdir "$STATE" --output "$WORK/results.jsonl"
```

## Batch quality report using the same server

A separate run took four synthetic documents through `prepare`, `run`, `export`, and `score`. The verifier scored 4/4 correct and 4/4 parseable, with both siblings correct in 2/2 groups. All four requests succeeded on the first attempt. Raw answers were `长沙`, `武汉`, `818`, and `764`. The prepared manifest SHA-256 was `c0164dd61a6c997105ed9523fb1c3c968caf94bea70c8766fe5e7de753532c9f`.

```bash
QUALITY=$(mktemp -d)
python -m pg_vl_batch_quality prepare --data "$REF/cjk-pair" --split dev \
  --max-tokens 16 --output "$QUALITY/plan.jsonl"
python -m pg_vl_batch run --manifest "$QUALITY/plan.jsonl" --media-root "$REF/cjk-pair" \
  --workdir "$QUALITY/state" --base-url "$URL" --model pg-qwen3-vl-2b-cpu --parallel 1
python -m pg_vl_batch export --workdir "$QUALITY/state" --output "$QUALITY/results.jsonl"
python -m pg_vl_batch_quality score --data "$REF/cjk-pair" --split dev \
  --manifest "$QUALITY/plan.jsonl" --candidate "$QUALITY/results.jsonl" --output "$QUALITY/report.json"
```
