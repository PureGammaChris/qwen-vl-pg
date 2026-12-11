# Qwen3-VL image and text fine-tuning

> **Maintained by PG.**

This module adapts a dense Qwen3-VL Instruct checkpoint to a local visual
question-answering task using supervised LoRA. The recommended starting point
is [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct).
Choose a separate environment for training. The engine uses stock Transformers
and PEFT, with one explicitly selected Ascend NPU or NVIDIA CUDA device.
The original Qwen-VL repository's `finetune.py` keeps its original contract.

The runner supervises the assistant response and its end-of-turn token. It
checks that the expanded image and chat prompt are an exact token prefix, masks
the user, image, role and trailing tokens, and compares the checkpoint's visual
patch layout with the processor. LoRA updates only the language decoder's
query, key, value and output projections. It keeps the visual encoder and
base language weights frozen. For causal cross-entropy, it projects only the
tail of the sequence containing the response rather than materializing
vocabulary logits for the entire image and prompt. Accumulated gradients are
normalized by the total number of supervised tokens for the optimizer update.

## Select the runtime

Use Python 3.11 or 3.12. Install PyTorch and the matching torchvision first,
then install the training packages from this repository root.

| Target | Device | Training runtime |
| --- | --- | --- |
| Huawei Ascend, Atlas A2 as the first bring-up target | `npu:0` | CANN, matching firmware and driver, `torch` and `torch_npu`, BF16 |
| NVIDIA | `cuda:0` | CUDA-enabled PyTorch with a matching NVIDIA driver, BF16 on supported GPUs |
| CPU functional check | `cpu` | CPU PyTorch wheels, FP32, tiny random model |

Ascend example package pairing listed in the
[Ascend compatibility matrix](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md)
is CANN 8.5.0 / PyTorch 2.8.0 / torch_npu 2.8.0.post2. Verify availability
for your distribution, architecture, driver and card. The examples below use
the vendor guide's package versions as a bring-up starting point. This
repository's CPU test does not validate that Ascend combination.

```bash
# Huawei example, in the NPU environment with driver and CANN installed
source /usr/local/Ascend/ascend-toolkit/set_env.sh
npu-smi info
python -m pip install torch==2.8.0 torchvision==0.23.0 torch-npu==2.8.0.post2
python -m pip install -r pg_vl_training/requirements.txt
python -m pg_vl_training doctor --device npu:0 --dtype bfloat16
```

```bash
# NVIDIA example, in a separate environment with the correct CUDA driver
nvidia-smi
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r pg_vl_training/requirements.txt
python -m pg_vl_training doctor --device cuda:0 --dtype bfloat16
```

A device probe runs a BF16 matrix multiplication on the selected accelerator.
If the backend, index, dtype or runtime is unavailable, the command exits
without a fallback. On CUDA, use the [PyTorch wheel matrix](https://pytorch.org/get-started/previous-versions/)
to select the appropriate build. The number after `npu:` or `cuda:` is a
logical index after device visibility filtering.

## Import a governed image dataset

Use `prepare` to convert tasks and verified labels from the existing
[dataset release](../pg_dataset/README.md) or [evaluation harness](../pg_eval/README.md)
into the portable image SFT format. Begin in the repository root. This
preparation step requires Pillow and runs on CPU.

```bash
# Default production path: training labels only, with a matching release receipt.
python -m pg_vl_training.prepare \
  --data /data/releases/v1/model_input --references /data/releases/v1/private \
  --families ocr table grounding --output /data/sft/train-v1

python -m pg_vl_training audit \
  --manifest /data/sft/train-v1/manifest.jsonl --image-root /data/sft/train-v1
```

For a `pg_eval fixtures` directory or an already assembled scoring root,
pass it as `--data` and omit `--references`. Add `--include-dev` only for a
diagnostic package whose optimizer still consumes training rows alone.
Without this flag the importer does not open either dev or test gold.
It never imports `test` or opens `gold-test.jsonl`. For a detached
release, it verifies the receipt and checks the selected label manifests
against their recorded SHA-256 digests. Keep the receipt in a trusted
reviewer environment. Its integrity checks do not authenticate its author.

The importer validates all task splits and media hashes, checks static PNG
pixel data for exact duplicates across groups or splits, and copies only the
selected images. It preserves the original prompt, source group, locale,
and encoded image. It makes no geometric modifications. Grounding PNGs
must have normalized EXIF orientation so coordinates still refer to the
verified 256×256 media. OCR keeps leading zeros and CJK characters, table
cells are plain integer text, and bounding boxes are four-coordinate JSON
arrays. Each rendered answer must pass its original task verifier. Video
tasks are excluded from this image-only trainer.

The output contains `manifest.jsonl`, `media/`, `lineage.jsonl`, and
`source_report.json`. The report records the release ID for detached inputs,
data and lineage fingerprints, and row counts by split and family. Store
the export as private training data. The checks establish schema, integrity,
source group isolation, and exact duplicates. Human review for rights,
privacy, and label quality and optional near-duplicate review belong in
the upstream dataset release process.

Use `manifest.jsonl` and the export directory as the `--manifest` and
`--image-root` parameters below. Adding dev enables local response NLL
and generation diagnostics. For final task-specific quality, run inference
using the protected held-out **task** manifest, then score with the
separately held gold. The `pg_eval` verifier measures exact OCR and table
answers and bounding box IoU. Those acceptance metrics complement the
training comparison's NLL and character error rate.

## Audit and train with local inputs

Use one UTF-8 JSON object per line. Each example has exactly one static JPEG,
PNG or WebP image beneath the image root. Set `group_id` to the document, source
or template family before splitting. In a dev or test split, use a group
outside the training set.

```json
{"id":"invoice-001","group_id":"supplier-layout-a","split":"train","images":["images/invoice-001.png"],"prompt":"识别这张单据中的应付金额，以 JSON 返回。","response":"{\"amount\":\"100.20\",\"currency\":\"CNY\"}"}
```

```bash
python -m pg_vl_training audit --manifest /data/sft.jsonl --image-root /data

hf download Qwen/Qwen3-VL-4B-Instruct \
  --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 \
  --local-dir /models/qwen3-vl-4b

python -m pg_vl_training train \
  --model /models/qwen3-vl-4b --manifest /data/sft.jsonl --image-root /data \
  --output /artifacts/qwen3-vl-ocr-lora --device npu:0 --dtype bfloat16 \
  --max-image-tokens 256 --max-tokens 1024 --rank 8 --alpha 16 \
  --accumulate 4 --epochs 1
```

For a hardware smoke run on licensed or synthetic data, add `--max-steps 1`.
For a CUDA run pass `--device cuda:0`. Training consumes local safetensors
and a local processor. The example model revision was resolved from the
official model repository. For a different source snapshot preserve its own
revision and training report. To label an 8B official base or a trusted local
snapshot use the appropriate `--base-id`. The label and the file digests are
independent.

`audit` checks exact decoded RGB duplicates, groups shared across splits,
duplicate task IDs, image paths and forbidden chat markers. It bounds the
manifest at 100,000 rows and 128 MiB and retains validated row data in memory.
It does not detect perceptual near duplicates or know which documents share a
template family. Group PDFs, crops and pages derived from the same source
before splitting and run a separate near-duplicate audit for private data.
The optimizer reads only `train` outputs and per-epoch NLL uses only `dev`.
`test` rows are checked for isolation and are reserved for downstream
quality evaluation. Measure OCR character error, field exact match, and
structured-response validity on a held-out set. A lower response NLL is
useful for diagnosis and needs a separate quality gate.

`training_report.json` records the dataset fingerprint, checkpoint file
SHA-256 digests, adapter digests, trainable parameter count, seed, hyperparameters,
package versions, optimizer steps, and token-weighted train/dev NLL. Input
texts and individual image paths are excluded from the report. It is an
integrity record and carries no signature attesting to artifact origin.

## Export and validate

```bash
python -m pg_vl_training merge \
  --model /models/qwen3-vl-4b --adapter /artifacts/qwen3-vl-ocr-lora \
  --output /artifacts/qwen3-vl-ocr-merged --device npu:0 --dtype bfloat16

# Run in the separate Ascend inference environment
python3 -m pg_qwenvl serve --backend ascend-a2 \
  --checkpoint-dir /artifacts/qwen3-vl-ocr-merged --offline
```

The merger verifies the base and adapter file hashes, checks merging for
non-finite adapter weights, then exports safetensors plus the stock
processor and `merge_receipt.json`. It never writes into the base model
directory. Before putting the merged checkpoint into use, run the same
held-out image set against the base, adapter and merged model. Compare
task success, image token settings, latency, peak device memory, and
long-context/corrupted-image failure behavior. BF16 merge may introduce
small rounding differences. Keep the original checkpoint and adapter for
rollback. Compare Ascend and CUDA with the same frozen set, decoding
parameters and image limits, since kernels and numerical results can vary.

## Compare a fixed held-out split

Include `dev` and optionally `test` records in the manifest before training.
Keep their group IDs and media outside the training groups. Use `dev` to
choose settings, then run `test` once the adapter and decoding policy are
fixed. The command requires the audited training manifest fingerprint and
rejects changed rows or decoded images. It verifies the base and adapter
hashes and, when `--merged` is supplied, its full checkpoint hash and lineage.

```bash
python -m pg_vl_training evaluate \
  --manifest /data/sft.jsonl --image-root /data --split dev \
  --model /models/qwen3-vl-4b --adapter /artifacts/qwen3-vl-ocr-lora \
  --merged /artifacts/qwen3-vl-ocr-merged \
  --device npu:0 --dtype bfloat16 --max-new-tokens 128 \
  --output /artifacts/qwen3-vl-ocr-dev-comparison
```

Each variant receives the same images, chat template, image token limits,
and ordered set of held-out rows. In addition to token-weighted response
NLL, the runner generates greedily from the user prompt and image with the
gold answer excluded from its inputs. It reports normalized exact match,
character error rate, and truncation counts. For rows labeled with a JSON
object it also reports JSON validity, whole-object exact match and
top-level field accuracy. Character metrics use Unicode NFC and strip
outer whitespace. JSON keys can be reordered and JSON value types are
preserved. Text and image paths are kept out of `evaluation_report.json`.

Lower NLL and CER are favorable. Positive changes in text exact match are
favorable. Group win counts and exact-match regressions describe the same
paired rows and should be interpreted with their sample counts. A generation
that hits the token cap is retained in scoring. Repeat with a documented
budget if that cap is a poor fit for the target output. For a quick training
diagnostic use `--nll-only`, which omits all generation metrics. This study
holds preprocessing constant to isolate checkpoint behavior. Run the
deployment smoke check and service benchmark separately to validate the
processor, runtime, resource use and accuracy in production.

## Reproducible CPU integration

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r pg_vl_training/requirements.txt
PG_VL_TINY_TRAIN=1 python -m unittest discover -s pg_vl_training/tests -v
```

The offline test constructs tiny random Qwen3-VL weights and a stock processor.
It checks the response-only loss against the upstream model's label loss,
runs a real optimizer update, merges and reloads safetensors, verifies that
logits change and vision weights remain unchanged, evaluates the same holdout
with all three artifacts, and rejects a modified dataset or adapter. A
second CPU integration test imports OCR, table, and grounding fixtures,
runs one optimizer update over its train rows, and scores its dev rows on
both exact weight artifacts. Ascend/CUDA FP32/BF16 operator coverage, full 4B/8B memory sizing,
application accuracy, distributed training, QLoRA, and video training need
separate validation or implementation. The pathways in this module make no
claim of accelerator hardware results, multi-card training, or production
OCR accuracy.
