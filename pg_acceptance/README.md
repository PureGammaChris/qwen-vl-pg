# Paired Ascend and CUDA acceptance

Run the same checkpoint and evaluation on each target. Keep the source commit, weight identity, task order, asset bytes, gold, precision, decoding and frame count fixed. This compares a single engine across accelerators. Run LLaVA and Qwen separately.

## Prepare the evaluation

Follow [the evaluation guide](../pg_eval/README.md) to author a reviewed holdout and separate the model-facing files from gold. Holdouts should be grouped by source, keep near duplicates across splits out, and include independently reviewed Chinese scans, tables and temporal tasks. Set the approval thresholds on the development split before opening test labels.

For a synthetic protocol smoke, install FFmpeg and run:

```bash
python -m pg_eval fixtures --output ./data-synthetic --seed 42 --include-video
python -m pg_eval validate --data ./data-synthetic
```

Copy the model-facing task manifest and original assets for each host. Keep gold on the scoring host. Seal and compare on that scoring host after collecting both bundles. Each bundle has `predictions.jsonl`, `timings.jsonl` and `hardware.json`. Keep raw answers and hardware records private when they describe nonpublic evaluation data or infrastructure.

## Collect LLaVA observations

Use the device environment in the repository deployment guide. Work from the same clean source commit. Set `MODEL` to the supported Hugging Face ID and `REVISION` to its full 40-character commit. Run once per host with `DEVICE=npu:0` or `DEVICE=cuda:0` and a fresh `BUNDLE` directory.

```bash
mkdir -m 700 "$BUNDLE"
python -m pg_eval run --backend llava --model "$MODEL" --revision "$REVISION" \
  --device "$DEVICE" --precision float16 --max-tokens 64 --video-frames 8 \
  --data "$DATA_MODEL_VIEW" --split test --output "$BUNDLE/predictions.jsonl" \
  --timings "$BUNDLE/timings.jsonl" --runtime-report "$BUNDLE/hardware.json"
```

The optional runtime record comes from the process that loaded the named model and checked tensor placement. This path needs a Hub snapshot with a resolved revision. Use the cached Hub layout with `--offline` for disconnected deployments. A standalone device matmul probe cannot replace this runtime record. With `--mode cpu-reference`, use `--device cpu --precision float32` throughout.

## Collect Qwen observations

Follow the accelerator serving guide to run `pg_qwenvl qualify` on each host with the same smoke fixtures and the intended launch settings, including `--video-frames 8` for this example. Keep its successful `evidence.json` as `hardware.json`. Keep the quantization, device count, context, sequence and media limits, and graph setting identical. Use each platform's recorded image digest and record the host driver versions.

Qualification runs labeled smoke checks in a managed container, then removes it. Start an evaluation service with the same checkout, image identity, weights and serving profile. Confirm the evaluation service is on the intended host. The two records are adjacent observations. The paired report checks the qualification record and relies on the operator to confirm the evaluation service settings and identity.

```bash
mkdir -m 700 "$BUNDLE"
cp "$QUALIFICATION/evidence.json" "$BUNDLE/hardware.json"
python -m pg_eval run --backend qwen --model "$MODEL" --base-url http://127.0.0.1:8000/v1 \
  --data "$DATA_MODEL_VIEW" --split test --max-tokens 64 \
  --output "$BUNDLE/predictions.jsonl" --timings "$BUNDLE/timings.jsonl"
```

For Qwen, use BF16 as the engine dtype and take the frame count from the server profile. If the same local weights are used on both hosts, pass the 64-character `model_identity.sha256_or_revision` from the qualification record as `--checkpoint-sha256` when sealing. Keep the verified local checkpoints read-only. The paired gate does not cover INT8 versus BF16 quality comparisons. Use the optimization package's quantization acceptance procedure for that comparison.

## Seal and compare

Repeat `seal` for each completed bundle. Set `SOURCE_COMMIT` to the exact code commit used by both runs. Set `ENGINE` and `PRECISION` to `llava` and `float16`, or `qwen` and `bfloat16` in the examples above. Label the public fixtures `synthetic`. Use `heldout` for a separately reviewed evaluation corpus. The cohort label is an operator declaration.

```bash
python -m pg_acceptance seal --bundle "$BUNDLE" --data "$DATA_WITH_GOLD" --split test \
  --engine "$ENGINE" --model "$MODEL" --hf-revision "$REVISION" --source-commit "$SOURCE_COMMIT" \
  --device "$DEVICE" --mode accelerator --cohort synthetic --precision "$PRECISION" \
  --max-tokens 64 --video-frames 8 --warmup-requests 0
```

Use `--purpose portability` with one Ascend bundle and one CUDA bundle. The example treats CUDA as the baseline and sets provisional thresholds for illustration. Choose deployment thresholds on a development split and document the required group count and task coverage before the final test. A small synthetic result covers only those fixtures.

```bash
python -m pg_acceptance compare --data "$DATA_WITH_GOLD" --split test --purpose portability \
  --baseline "$CUDA_BUNDLE" --candidate "$ASCEND_BUNDLE" \
  --min-accuracy 0.8 --min-coverage 0.95 --max-accuracy-drop 0.05 --max-slice-drop 0.1 \
  --min-groups 15 --max-p95-ratio 2 > paired-report.json
```

The report includes strict accuracy, verifier coverage, paired differences with group-bootstrap intervals and per-family changes. Verifier coverage is the share of items whose responses the verifier could score as correct or incorrect. Inference errors and missing cases cannot pass. P95 is shown only when all requests were timed on both sides. Timings cover serial, non-streaming requests after model load. The runner performs no warmup and does not measure TTFT, concurrent throughput or peak memory. Exit status 1 means a threshold failed. Exit status 2 indicates invalid evidence or a mismatched protocol.

For a dry exercise use `{"kind":"offline-replay"}` as `hardware.json`, `--device cpu --mode replay` to seal and `--purpose replay` to compare. Replay and CPU references are ineligible for the portability gate. Hash checks detect changes to captured files and scoring inputs. The reports are not signed hardware attestations.
