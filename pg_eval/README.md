# Vision–language acceptance tests

> **Maintained by PG.**

This package provides reproducible smoke fixtures, strict scoring, paired model comparison, and reviewer calibration for the PureGamma LLaVA and Qwen-VL forks. The generated media contain shapes, synthetic invoice or table fields, and optional short color-order clips. Report results on these examples as synthetic smoke scores.

## Run the workflow

Start in the repository root with Python 3.10 or newer. Image generation, asset validation, and scoring use the standard library. Optional video generation invokes a local FFmpeg with libx264. Inference requires the corresponding repository adapter.

```bash
python -m pg_eval fixtures --output /tmp/pg-eval --seed 42
python -m pg_eval validate --data /tmp/pg-eval
python -m unittest discover -s pg_eval/tests -v
```

For documents labeled in Simplified Chinese, install Pillow in the evaluation environment and supply a local CJK font that you have permission to use. Below, index 2 selects the Simplified Chinese face of a commonly packaged Noto Sans CJK collection. Verify the face index on your host. The manifest records the font digest and index. Keep the font and Pillow versions fixed for repeatability across runs.

```bash
python -m pg_eval fixtures --output /tmp/pg-eval-zh --seed 42 \
  --cjk-font /usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc --font-index 2
python -m pg_eval validate --data /tmp/pg-eval-zh
```

With the LLaVA adapter installed, run a local checkpoint on Ascend.

```bash
python -m pg_eval run --backend llava --device npu:0 \
  --model /models/llava-onevision-qwen2-0.5b-ov-hf --offline \
  --data /tmp/pg-eval --split test --output /tmp/llava.jsonl --timings /tmp/llava-time.jsonl
```

From the Qwen-VL fork, start its Ascend service and use the model name that the service exposes.

```bash
python -m pg_eval run --backend qwen --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3-VL-4B-Instruct --data /tmp/pg-eval --split test \
  --output /tmp/qwen.jsonl --timings /tmp/qwen-time.jsonl
```

The runner reads task manifests and media files. Keep gold manifests in a separate scoring context for a real held-out run. If mounted separately, the runner's directory needs only the selected task manifest and the relative media paths it names.

For Qwen, each response must report the requested model ID and `finish_reason="stop"`. Truncated answers and replies with missing or mismatched metadata count as runtime errors. Per-item runtime errors remain in the predictions and cause an exit status of 1. The optional timings file reports end-to-end milliseconds per successful request, including preprocessing and any HTTP transport. It excludes model initialization. Record warm-up, model revision, precision, adapter commit, device, driver, and serving stack when comparing latency across environments.

```bash
python -m pg_eval score --data /tmp/pg-eval --predictions /tmp/qwen.jsonl
python -m pg_eval compare --data /tmp/pg-eval --baseline /tmp/llava.jsonl --candidate /tmp/qwen.jsonl
python -m pg_eval panel --data /tmp/pg-eval \
  --predictions /tmp/llava.jsonl --predictions /tmp/qwen.jsonl
```

All commands except `fixtures` and `validate` select `test` by default. Use `--split dev` for iteration and spend the protected test split only after versioning the experiment.

## Temporal video check

Use H.264 MP4 files, 96 × 96 pixels, 6 frames per second, and a two-second timeline. The paired clips share the same opening and closing frames. Only the order of the two central color events changes. Hard clips add irrelevant gray motion. The generator records the FFmpeg version, and exact asset hashes are repeatable with the same encoder build. Scoring and asset validation do not need FFmpeg.

```bash
python -m pg_eval fixtures --output /tmp/pg-eval-video --seed 42 --include-video
python -m pg_eval validate --data /tmp/pg-eval-video
python -m pg_eval run --backend llava --device npu:0 --offline \
  --model /models/llava-onevision-qwen2-0.5b-ov-hf \
  --data /tmp/pg-eval-video --family temporal --video-frames 8 --max-tokens 16 \
  --output /tmp/llava-video.jsonl --timings /tmp/llava-video-time.jsonl

python -m pg_eval run --backend qwen --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3-VL-4B-Instruct --data /tmp/pg-eval-video \
  --family temporal --max-tokens 16 --output /tmp/qwen-video.jsonl
python -m pg_eval score --data /tmp/pg-eval-video --family temporal --predictions /tmp/llava-video.jsonl
python -m pg_eval compare --data /tmp/pg-eval-video --family temporal \
  --baseline /tmp/llava-video.jsonl --candidate /tmp/qwen-video.jsonl
```

Install the LLaVA adapter with its optional video dependencies and use a video-capable checkpoint. Use a video-enabled Qwen service. The runner sends the clip through the backend's video input and records a failure if the backend rejects it. Generating with `--video-groups-per-split 2` limits the smoke test to four clips per split. The default is 4 train, 4 dev, and 8 test groups. The image fixture bytes stay unchanged when video is added.

## Task definition

| Family | Input and answer | Verifier | Hard variant |
| --- | --- | --- | --- |
| Counting | Image, color and shape, integer | Exact integer | More competing colors and shapes |
| Spatial relation | Image, two objects, left or right | Case-insensitive exact label | More visual distractors |
| Grounding | Image, target, four pixel coordinates | Valid 256×256 half-open box and IoU ≥ 0.5 | More visually similar objects |
| OCR | Invoice field, five digits or CJK city name | Exact field text | Scanner-like grayscale speckle and reordered fields |
| Table lookup | Row ID and amount column, integer | Exact cell value | More rows and scanner-like speckle, with column order varied independently |
| Temporal order | Two color events in video | Exact ordered pair, such as `red then blue` | Irrelevant gray motion |

Each group contains two media assets that share a prompt and differ in the answer. The train/dev/test split assigns whole groups to prevent paired leakage. Generated assets are checked for SHA-256 integrity and exact duplication. Group IDs catch known lineage overlap across splits. Protect real evaluation with document-family or source-level splitting, a separately controlled answer store, near-duplicate and template checks, and a contamination review for public sources. Public generator seeds and prompts are available for reproducibility, so this suite alone cannot demonstrate a frontier-model gap or production OCR and video quality.

Missing outputs, errors, and invalid output formats remain in the accuracy denominator. Verifier coverage measures the share of outputs that parse against the answer contract. The all-siblings-correct rate catches models that repeat an answer on a contrast pair. Paired comparisons report a group bootstrap interval and a two-sided group sign-permutation test. The latter assumes exchangeable sign under the null. Treat per-slice statistics as exploratory and account for multiple comparisons before making a release claim. With four or more runs, the item panel reports point-biserial correlation against the total score from other groups. It leaves a value blank when too few runs are present or correlation is undefined. Avoid treating near-identical model variants as independent evidence.

Extend release evaluation with authorized samples of Chinese scanned forms, page rotations and blur, dense/merged-cell tables, and time-grounded video questions. Record separate acceptance thresholds and representative task weights before scoring. Use gated datasets and de-identification for sensitive material.

## Reviewer calibration

A review record has an item ID, an anonymized rater ID, rater kind (`human` or `judge`), five criterion decisions, and a reason. Acceptance requires passing every criterion. A failed criterion requires a reason suitable for adjudication.

```json
{"id":"test-000-0","rater":"reviewer-1","kind":"human","criteria":{"correctness":true,"verifiable":true,"leakage_free":true,"difficulty":true,"clarity":true},"reason":""}
```

- **Correctness** requires the answer to agree with the media.
- **Verifiable** requires a reproducible score and documented answer format.
- **Leakage free** requires evidence that restricted splits and reference answers stayed outside the model input and authoring sources.
- **Difficulty** requires an appropriate target tier, accounting for visual distractors and constraints.
- **Clarity** requires an unambiguous prompt and legible target media.

Collect a second independent review for the same items. Compare two humans to calibrate the rubric or compare a pinned judge against an independent human. Give both raters the same instructions and authorized evaluation materials, and blind each rater to the other's decisions. Keep the judge prompt and model revision with the experiment record. The harness imports these independent ratings. It does not call a judge automatically.

```bash
python -m pg_eval review --data /tmp/pg-eval --reviews /tmp/reviews.jsonl \
  --rater-a reviewer-1 --rater-b judge-v1
```

Use `--family ocr` to review one task family from a whole split's review file. The command validates every row against the selected split before filtering. Coverage uses the number of tasks in that family. Both named raters must have reviewed at least one item in the family.

Review acceptance rates by submission batch and report review coverage. Inspect per-criterion confusion counts and Cohen's kappa with observed agreement. All-pass or all-fail criteria can leave kappa undefined. Wilson intervals assume independent reviewed items and are descriptive here because reviewed siblings may correlate. Adjudicate discordant cases before changing the rubric, then evaluate the revised version on fresh tasks.

For an Ascend and CUDA comparison at the same model revision, see [paired accelerator acceptance](../pg_acceptance/README.md).
