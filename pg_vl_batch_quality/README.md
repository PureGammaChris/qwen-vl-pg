# Score Qwen image and video batches

> **Maintained by PG.**

The [batch runner](../pg_vl_batch/) executes a manifest and exports durable request states. This companion tool uses the separate references in [pg_eval](../pg_eval/) to report verified quality, operational failures and successful request latency. Preparation and scoring run offline with the standard library. The model may run on a separate host.

## Prepare an inference manifest

From the repository root, set `DATA_MODEL_VIEW` to the folder containing the selected task manifest and its original media paths. Keep only the task manifest and media on the serving host. Use the development split to set thresholds before scoring a locked test split.

```bash
mkdir -m 700 batch-eval
python -m pg_vl_batch_quality prepare --data "$DATA_MODEL_VIEW" --split dev \
  --max-tokens 64 --output batch-eval/dev-requests.jsonl
```

Use `--family ocr`, `--family table` or `--family temporal` to test a single task family. Use the same filter again when scoring. The manifest preserves each item ID, its prompt, and its media kind, relative path and digest. It contains no verifier answers, task groups or metadata about the scoring split. `prepare` verifies the selected media and uses the runner's parser to check the manifest before publishing it.

## Collect and export observations

Set `MODEL` to the exact ID advertised by an approved OpenAI-compatible server. Use the same manifest, media bytes, decode budgets and concurrency for baseline and candidate runs. Record the exact checkpoint, serving configuration and request policy separately.

```bash
python -m pg_vl_batch run --manifest batch-eval/dev-requests.jsonl \
  --media-root "$DATA_MODEL_VIEW" --model "$MODEL" --base-url http://127.0.0.1:8000/v1 \
  --parallel 2 --workdir batch-eval/candidate-job
python -m pg_vl_batch export --workdir batch-eval/candidate-job --output batch-eval/candidate.jsonl
```

Export is useful even when the run reports failed or unfinished requests. To compare two runs, run the identical manifest against the baseline under a different work directory, then export it as `batch-eval/baseline.jsonl`.

## Score on the reference host

Use `DATA_WITH_GOLD` for the folder that contains the same selected task manifest and media, plus its gold labels.

```bash
python -m pg_vl_batch_quality score --data "$DATA_WITH_GOLD" --split dev \
  --manifest batch-eval/dev-requests.jsonl --candidate batch-eval/candidate.jsonl \
  --baseline batch-eval/baseline.jsonl --min-accuracy 0.8 --min-stop-rate 1 \
  --max-accuracy-drop 0.05 --max-p95-ratio 1.25 --output batch-eval/report.json
```

Omit `--baseline`, `--max-accuracy-drop` and `--max-p95-ratio` for a single run. These example thresholds are illustrative. No thresholds are selected by default. Exit 0 means the report was written with no threshold violations, or was diagnostic only. Exit 1 means invalid inputs or an I/O error. Exit 2 means a configured threshold failed and the report is available. Outputs are owner-only files on POSIX and creation never replaces an existing path.

The scorer checks that the selected sample IDs, prompts and media match the batch manifest exactly. Every output row must match the manifest digest and its own request digest, ordinal and modality. It rejects duplicate or unknown IDs. Missing, pending and failed requests count against the total when computing strict quality, and a response that ended without `stop` cannot earn correctness. The report includes overall and sliced verifier coverage, strict accuracy, grounding IoU where applicable, response states, attempts, and the latest redacted error code or HTTP status. Report files do not contain raw replies, prompts or gold labels. Raw exports do contain model replies and should stay in the approved data environment.

Latency is nearest-rank p50, p95 and p99 from final successful `stop` responses. The clock includes HTTP, service queue time, generation and reading the response. It excludes input preparation, local dispatch wait, earlier attempts and backoff. The report includes image and video coverage separately and retains the latency sample count beside each percentile. Comparing partial runs uses only IDs that completed on both sides, with matched coverage shown. A p95 threshold requires complete matched coverage and a finite ratio. Throughput, TTFT and device memory are outside this report.

Paired quality compares all selected task IDs and preserves groups when calculating the bootstrap interval and sign-permutation statistic. Synthetic tests establish the workflow's behavior. External corpus quality, hardware placement and runtime compatibility need independent evidence. Use the [hardware acceptance workflow](../pg_acceptance/) for a paired accelerator comparison.

## Compare Qwen and Flash on the same OCR tasks

Prepare once with `--family ocr` and reuse that manifest for both runs. Keep the Qwen job on port 8000. For the second job use a new work directory and `--profile deepseek-1214` on a separate local server at `http://127.0.0.1:8001/v1`. This profile accepts text and single images. The runner rejects multi-image or video manifests before dispatch, never sends credentials and checks the dated model ID in the model listing and every reply. Keep the server's checkpoint receipt alongside the run summary. The target revision in SQLite protects resume identity but cannot attest the loaded tensors.

Add `--expect-baseline-model Qwen/Qwen3-VL-4B-Instruct --expect-candidate-model deepseek-ai/DeepSeek-V4.1-Flash-1214` to `score` with the same `--family ocr` filter. These optional checks reject swapped exports and empty files even when their task IDs match the plan. Set the expected baseline to your actual Qwen ID. See the [paired CLI example](../docs/DEEPSEEK_1214.md#同一批票据分开运行再配对评分).

## Compare accuracy and end-to-end time

Add `--record-timing` to **both** initial `run` commands and repeat it when resuming. Use the same concurrency, timeout and attempt budget. The runner locks all three for each timed job. Export selects version 2 automatically. Existing jobs continue exporting version 1, which supports the original quality and HTTP analysis. Never mix versions in a single export.

The scorer computes elapsed milliseconds from the first reservation to final success or failure on the host UTC clock. This includes media preparation, retries, backoff and any downtime in that interval. Initial queueing and startup checks are excluded. Keep clocks stable, match hardware and warm-up conditions and measure whole-job throughput separately.

| Report field | Interpretation |
| --- | --- |
| `operation.end_to_end` under either run | Sample count, coverage, nearest-rank p50, p95, p99 and number of tasks with interrupted attempts. Terminal failures contribute time. Unfinished and unresolved tasks have no observed duration. |
| `paired.end_to_end` | Matches terminal records by task ID, including failed requests. Check `matched_fraction` before comparing the two distributions or the candidate-to-baseline `p95_ratio`. Image and video slices appear under `paired.by_modality`. |
| `paired.end_to_end.paired_delta` | Percentiles of per-task candidate minus baseline milliseconds. Negative values mean faster responses. `slower_tasks` counts positive differences. |
| `paired.end_to_end.quality_regression_ordinals` | Zero-based manifest positions where the baseline was correct and the candidate was wrong, missing or failed. Review these in the original controlled environment. |

`paired.end_to_end.pareto_improvement` is true when strict accuracy holds or improves, p50 and p95 both hold or fall, and at least one metric improves. Ties and trade-offs yield false. A null result comes with `inconclusive_reasons` when timing coverage or resolution is insufficient, run policies differ, either job had an interrupted attempt, a request failed or ended without `stop`, fewer than two independent task groups are available, or neither model answered any task correctly. This describes the measured cohort only. The existing `--max-p95-ratio` gate still applies to the final successful HTTP metric alone.

## Offline checks

```bash
python -m unittest discover -s pg_vl_batch_quality/tests -v
```

FFmpeg enables the real image and MP4 fixture tests. The loopback test serves synthetic oracle responses to exercise media hashing, concurrent dispatch, export and offline scoring without a loaded model or accelerator.
