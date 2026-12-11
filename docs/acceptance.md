# Multimodal deployment acceptance

> **Maintained by PG.**

Run the portable software tests first, then qualify the actual target card. Save the repository commit, runtime image digest, host OS and architecture, card and driver, CANN and TorchNPU or CUDA and Torch versions, and the checkpoint revision or artifact hashes. Repeat acceptance when one of those inputs changes. A passing matrix multiply shows the selected backend can execute an operator. Model qualification also requires image and video inference with reviewed outputs.

| Change being evaluated | Baseline and candidate | Controls |
| --- | --- | --- |
| CUDA to Ascend | Same BF16 weights on each backend | Freeze prompts, media, preprocessing and generation limits. Report task-level differences and engine/config differences. |
| Base to LoRA | Same base and merged adapter on one backend | Hold out complete document source/template groups. Use identical prompts and decoding. Track changed fields and prior capability regressions. |
| BF16 to W8A8 | Same checkpoint lineage on the same Ascend SKU | Record quantizer release, recipe, calibration manifest, exact candidate hashes and first successful generation. Gate quality and latency jointly. |
| Teacher to student | Verified teacher outputs in train only, student evaluated on held-out groups | Record teacher model and revision, which rows passed filtering, and examples of rejection. Compare the student with the same student baseline. |

For OCR, record exact field match, character error rate, missing and extraneous values, wrong table rows or columns, and malformed output. Keep separate slices for small text, skewed or rotated scans, multilingual pages, and documents with multiple tables. For video, use independently labelled event order and count cases that require intermediate frames. Report performance across matched media sizes and generation limits. The smoke clips and synthetic documents are useful for regression detection. Use approved representative documents and clips for an acceptance claim.

For serving performance, warm each model, use the same request order or a declared randomized schedule, and record per-request results. Keep load time, end-to-end p50/p95, failures/timeouts, token counts, and peak accelerator memory. The portable eval runner measures complete requests. TTFT requires separate streaming instrumentation, and service throughput requires a separate concurrency run with a fixed workload. Inspect A3 physical device mapping and fabric on the host before tensor parallelism testing.

Version the run evidence, including model output, exact dataset fingerprint, paired delta with uncertainty, any support exclusions, and the failure category per case. Never mix fixture-generated predictions with hardware measurements. Publish aggregate metrics only after checking the cohort and data retention policy.

Roll out the new model under a separate served alias, route a limited, approved traffic slice, and retain the last accepted alias and digest. Watch invalid JSON, latency, errors, OOM and accelerator health. If a threshold is crossed, route traffic back to the accepted alias and keep the failed run evidence for review. Choose thresholds with the owner of the workload based on its validation set and service objective.
