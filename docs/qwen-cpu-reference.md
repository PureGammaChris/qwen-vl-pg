# Public Qwen3-VL CPU reference

> **Maintained by PG.**

Qwen's public Qwen3-VL-2B-Instruct GGUF model answered four 256 × 256 synthetic Chinese document questions through this repository's OpenAI-compatible evaluation client. The x86-64 CPU run used llama.cpp and Qwen's matching vision projector. The two images in each pair shared the same prompt and layout. The invoice city or the requested table amount changed between images.

| Fixture | Requested field | Expected | Model output |
| --- | --- | --- | --- |
| `dev-003-0` | Invoice city | 长沙 | 长沙 |
| `dev-003-1` | Invoice city | 武汉 | 武汉 |
| `dev-004-0` | Amount for project C | 818 | 818 |
| `dev-004-1` | Amount for project C | 764 | 764 |

The verifier scored 4/4 correct, 4/4 parseable and 2/2 groups with both answers correct. No requests failed. This run covers easy generated documents on the public 2B checkpoint. Ascend and CUDA serving, the 4B and 8B models, W8A8, video, and production OCR quality require separate evidence.

See the [durable batch CPU evidence](qwen-batch-cpu-evidence.md) for a separate process-interruption and recovery run using this model server.

## Reproduce

Start in the repository root on x86-64 Linux. Use Python 3.10 or newer with Pillow 13.0.0, the regular Noto Sans CJK font collection with Simplified Chinese face index 2, and a new working directory. The run used an AMD EPYC 9V74 host with four llama.cpp threads and one inference slot.

```bash
REF=$(mktemp -d)
FONT=/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc
export REF FONT
(
set -e
revision=52d6c8ffea26cc873ac5ad116f8631268d7eb503
hub="https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/$revision"
release=https://github.com/ggml-org/llama.cpp/releases/download/b13093
curl --fail --location --output "$REF/qwen-q4.gguf" \
  "$hub/Qwen3VL-2B-Instruct-Q4_K_M.gguf?download=true"
curl --fail --location --output "$REF/qwen-mmproj.gguf" \
  "$hub/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf?download=true"
curl --fail --location --output "$REF/llama-b13093.tar.gz" \
  "$release/llama-b13093-bin-ubuntu-x64.tar.gz"
(
  cd "$REF" && sha256sum --check <<EOF
089d75c52f4b7ffc56ba998ffc50aae89fcafc755f9e7208aacca281dca6c2ae  qwen-q4.gguf
f9a68fabba69c3b81e153367b2c7521030b0fa8bb0de400c9599c8e6725f9c82  qwen-mmproj.gguf
3fd8d1d38eb8e02025edbd4a9e4ce2f68ed35ea8436c1608e68212058abf53ff  llama-b13093.tar.gz
b76b0433203017ca80401b2ee0dd69350349871c4b19d504c34dbdd80541690a  $FONT
EOF
)
tar -xzf "$REF/llama-b13093.tar.gz" -C "$REF"
)
```

The official [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b13093) reports build 13093 and commit `6e782a1e679bc9dcc1d9ea65b0f97baa97666008`. The [Qwen model card](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/tree/52d6c8ffea26cc873ac5ad116f8631268d7eb503) lists the source files. Generate five dev groups with seed 42 and retain the invoice and table pairs.

```bash
python - <<'PY'
import os
from pathlib import Path

from pg_eval.fixtures import make_fixtures, write_jsonl
from pg_eval.verify import load_gold, load_tasks

data = Path(os.environ["REF"]) / "cjk-pair"
make_fixtures(data, seed=42, split_sizes={"dev": 5},
              cjk_font=os.environ["FONT"], font_index=2)
tasks = load_tasks(data, ("dev",))
gold = load_gold(data, tasks, ("dev",))
selected = {key: task for key, task in tasks.items() if task["family"] in {"ocr", "table"}}
assert len(selected) == 4
write_jsonl(data / "tasks-dev.jsonl", selected.values())
write_jsonl(data / "gold-dev.jsonl", ({"id": key, "value": gold[key]} for key in selected))
PY
```

Start the server on loopback and keep it running while you score. The evaluation client reads the selected tasks and images. The scorer reads the reference answers separately.

```bash
(
set -e
"$REF/llama-b13093/llama-server" \
  --model "$REF/qwen-q4.gguf" --mmproj "$REF/qwen-mmproj.gguf" \
  --alias pg-qwen3-vl-2b-cpu --host 127.0.0.1 --port 18086 \
  --n-gpu-layers 0 --no-mmproj-offload --no-cache-prompt --no-webui \
  --ctx-size 1024 --parallel 1 --threads 4 --threads-batch 4 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true' EXIT

curl --fail --retry 20 --retry-connrefused --retry-delay 1 http://127.0.0.1:18086/health
env -u OPENAI_API_KEY python -m pg_eval run --backend qwen \
  --base-url http://127.0.0.1:18086/v1 --model pg-qwen3-vl-2b-cpu \
  --data "$REF/cjk-pair" --split dev --max-tokens 16 --timeout 120 \
  --output "$REF/predictions.jsonl" --timings "$REF/timings.jsonl"
python -m pg_eval score --data "$REF/cjk-pair" --split dev \
  --predictions "$REF/predictions.jsonl" > "$REF/score.json"
cat "$REF/score.json"
)
```
