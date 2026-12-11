# Build a reviewed multimodal benchmark

> **Maintained by PG.**

`pg_dataset` ingests local, reviewed media and annotations and emits the existing `pg_eval` format. It runs on CPU, does not fetch source URLs, and keeps prompts and media separate from reference labels and provenance.

## Source review

Prepare a JSONL manifest with one object per task. Give tasks and groups opaque IDs. Use one group for related prompts and media from the same evaluation contrast. Add a common lineage key for records derived from the same document family, capture session, template, or video source. The tool also links shared collection and record IDs automatically, including links between different task families.

Here is a synthetic schema example. Replace the example asset path and SHA-256 with the reviewed asset's actual values. Enter the license identifier or approved internal rights code recorded by your reviewer.

```json
{"schema":1,"id":"ocr-001","group":"ocr-g01","family":"ocr","difficulty":"hard","prompt":"读取扫描件标注的开票城市。只输出城市名称。","answer":"深圳","media":{"path":"prepared/page-001.png","sha256":"0000000000000000000000000000000000000000000000000000000000000000"},"source":{"collection":"invoice-corpus","record":"doc-001","license":"approved-internal-001","uri":"urn:corpus:invoice-corpus:doc-001","classification":"deidentified","distribution":"internal"},"review":{"review_id":"QA-001","rights_confirmed":true,"privacy_reviewed":true,"label_verified":true,"approved_for_model_use":true},"leakage_keys":["invoice-corpus:template-17"],"split":"dev"}
```

- `split` is optional. Valid values are `train`, `dev`, and `test`.
- The source URI is recorded privately. Supply a stable HTTPS URL without credentials, query strings, or fragments, or a URN for a locally governed source.
- Source classification must be `public` or `deidentified`. Distribution is `internal` or `redistributable`. A release inherits the narrower scope if either appears.
- The reviewer confirms that the source can be used for the intended evaluation model, the affected assets and prompts have been reviewed for privacy, and the annotation is correct. Curators must handle authorization, license preservation, redaction, and any regional restrictions upstream.
- Review that prompts omit reference answers except when a task explicitly provides balanced answer choices. Pick asset filenames and task IDs that carry no private identity or answer.

## Accepted task formats

| Family | Reviewed asset | Answer used by pg_eval |
| --- | --- | --- |
| `ocr` | Clean 256 × 256 PNG | Exactly five digits as a string or two to six CJK characters |
| `table` | Clean 256 × 256 PNG | Integer from 0 to 999 |
| `grounding` | Clean 256 × 256 PNG | Four integers in image-pixel coordinates, with a valid half-open box and coordinates from 0 to 256 |
| `count` | Clean 256 × 256 PNG | Integer from 0 to 16 |
| `spatial` | Clean 256 × 256 PNG | `left` or `right` |
| `temporal` | Reviewed short MP4 | A `color then color` order using two distinct supported colors; two clips in a group use the same prompt and reversed orders |

Prepare normalized assets before ingestion. In particular, annotate grounding coordinates after cropping and resizing. Normalize video to a short, silent MP4 using a codec supported by the deployment runtime, and review container metadata, embedded audio/captions, and frames for sensitive material. The tool checks PNG chunks and rejects ancillary text, EXIF, animation, and trailing data. It performs structural and digest checks on MP4s. It does not edit pixels, redact text, strip video metadata, or broaden the existing verifier to arbitrary OCR, table, or video questions. The optional decode pass verifies the media can be decoded locally. Decoder success does not confirm compatibility with a specific model or device.

## Compile and score

Use Python 3.10 or newer from either fork's checkout. Install Pillow for image decoding or perceptual matching. Install a local FFmpeg executable for optional MP4 decode checks. The baseline structural workflow uses the Python standard library.

```bash
python -m pg_dataset build \
  --manifest /data/reviewed/curated.jsonl --media-root /data/reviewed/assets \
  --output /data/releases/v1 --seed v1-stable --weights 70 15 15 \
  --allow-license approved-internal-001 --near-duplicate-distance 4 --verify-decode

python -m pg_eval validate --data /data/releases/v1/model_input --tasks-only

python -m pg_dataset assemble-scoring \
  --model-input /data/releases/v1/model_input --references /data/releases/v1/private \
  --output /data/private-scoring/v1

python -m pg_eval validate --data /data/private-scoring/v1
python -m pg_eval score --data /data/private-scoring/v1 --split test --predictions /data/predictions.jsonl
```

Pass only `model_input/` to inference workers when sharing is authorized for those workers. Keep `private/`, the curated input manifest, and the reconstructed scoring directory in the reviewer environment. The private directory contains the reference labels, rights and privacy attestations, split component audit, and a receipt linking the task manifest digests to the gold and provenance. The receipt detects mismatched or changed content and is not a digital signature. Preserve it in trusted storage or sign it separately if you need tamper evidence against someone who can rewrite the package.

A local training integration can call `pg_dataset.release.verify_release_inputs(model_input, references, gold_splits=("train",))`. It verifies the receipt and all public task manifest digests, then checks only the requested gold files. Limit the training worker's filesystem view to the receipt and authorized split labels. Validate the selected media with `pg_eval` before training.

## Leakage and reproducibility

Exact byte duplicates fail the build. Optional perceptual matching clusters images using a 64-bit grayscale difference hash and a configurable Hamming radius. This method can merge visually similar pages and miss cropped, re-rendered, or visually altered duplicates. It does not inspect video similarity. Use explicit video lineage keys and audit the cluster report before release.

Explicit splits are honored at the connected-component level. If reviewed records linked by lineage or similarity are assigned to different splits, fix the assignment upstream. Unassigned components are allocated deterministically against both overall and family/difficulty target weights. Ratios are targets because components remain intact and pre-existing assignments take precedence. Tiny collections may leave some splits or strata empty, so check the split counts before using any holdout. Reordered input rows preserve splits and task manifests with the same seed and settings. The receipt records the source manifest digest, so the release ID can change when the input file changes.

```bash
python -m unittest discover -s pg_dataset/tests -v
```
