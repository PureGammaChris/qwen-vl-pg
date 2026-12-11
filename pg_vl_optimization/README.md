# Qwen3-VL quantization and response distillation

This workflow takes **Qwen3-VL-4B-Instruct BF16 → ModelSlim W8A8 → paired validation**, and separately **teacher answers → verified training examples → [Qwen3-VL LoRA](../pg_vl_training/)**. The repository includes CPU tests for data isolation, recipe provenance, output checks and regressions. Actual PTQ, memory savings, NPU latency and student quality require fresh runs on the intended hardware and checkpoints.

## Ascend W8A8 scope

| Component | Use |
| --- | --- |
| Floating-point comparison baseline | The same local Qwen3-VL-4B-Instruct BF16 snapshot used for PTQ |
| Calibration | Distinct training groups, image hashes verified, image/prompt pairs without reference answers |
| Recipe | [Huawei msModelSlim 26.1.0](https://gitcode.com/Ascend/msmodelslim/tree/26.1.0/example/multimodal_vlm/Qwen3-VL). Static INT8 activations per tensor and INT8 weights per channel, with Iterative Smooth and mixed-precision exclusions retained from the upstream recipe |
| Format | AscendV1 SafeTensors with tensor-level quantization descriptor and verified shard/index coverage |
| Serving | Huawei documents vLLM Ascend support from v0.13.0. The [v0.30.0 model matrix](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/support_matrix/supported_models.html) leaves dense Qwen3-VL W8A8 on A2/A3 unspecified. Treat the generated artifact as a release candidate and require a launch and image smoke test on the actual card and runtime |
| Exclusions | The 8B W8A8SC recipe is a separate sparse format. CUDA can run the BF16 baseline and train LoRA using a separate environment. This AscendV1 package is scoped to Ascend and does not claim CUDA compatibility or KV-cache quantization |

Use Python 3.11 or 3.12 and a [matched Ascend firmware, driver, CANN, PyTorch and TorchNPU environment](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.md) for the precise device. Keep the quantization environment independent from the serving environment. Install the vendor wheel and model-specific Transformers release into that environment.

```bash
npu-smi info
python -m pip install 'msmodelslim==26.1.0' 'transformers==4.57.1' 'PyYAML>=6,<7'
msmodelslim quant --help
```

The wrapper uses the recipe packaged in the [pinned ModelSlim PyPI release](https://pypi.org/project/msmodelslim/26.1.0/) by default. It verifies the recipe bytes before changing the calibration path. If preparing the plan without ModelSlim installed, use PyYAML and pass the exact recipe extracted from the verified wheel with `--recipe`. Extraction of one source file does not install or execute the wheel.

```bash
python -m pip download --no-deps --dest /tmp/modelslim-wheel 'msmodelslim==26.1.0'
printf '%s  %s\n' 2fbcfe268f15c3ec8b58d0b3f1eb721cff9e29ab692acd5878b542895ed3304e /tmp/modelslim-wheel/msmodelslim-26.1.0-py3-none-any.whl | sha256sum --check
python - <<'PYTHON'
from pathlib import Path
from zipfile import ZipFile
with ZipFile("/tmp/modelslim-wheel/msmodelslim-26.1.0-py3-none-any.whl") as release:
    source = "msmodelslim/lab_practice/qwen3_vl/qwen3_vl_4b_w8a8.yaml"
    Path("/tmp/qwen3_vl_4b_w8a8.yaml").write_bytes(release.read(source))
PYTHON
```

## Calibrate and build

Download the [publisher's base checkpoint](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) by immutable revision into a local path. The example uses the publisher revision observed during implementation. Save the model revision and its acquisition record. The wrapper records actual hashes of the base artifacts as well as the supplied revision. Keep both input trees read-only while the converter runs.

```bash
export BASE_REVISION=ebb281ec70b05090aa6165b016eac8ec08e71b17
hf download Qwen/Qwen3-VL-4B-Instruct --revision "$BASE_REVISION" --local-dir /models/qwen3vl4bf16

python -m pg_eval fixtures --output work/fixtures
python -m pg_vl_optimization calibration --tasks-root work/fixtures --limit 30 --output work/calib

# Dry run. It validates and hashes inputs, writes the derived recipe and records the invocation.
python -m pg_vl_optimization ptq --model /models/qwen3vl4bf16 --model-revision "$BASE_REVISION" \
  --calibration work/calib --workdir work/ptq-plan

# Fresh output directory for the actual Ascend job.
ASCEND_RT_VISIBLE_DEVICES=0 python -m pg_vl_optimization ptq \
  --model /models/qwen3vl4bf16 --model-revision "$BASE_REVISION" \
  --calibration work/calib --workdir work/ptq-run --execute
```

The calibration exporter checks task manifests across all splits for group and image-hash overlap and copies only training images with their prompts. The synthetic fixture covers basic OCR, documents, tables and visual reasoning. The emitted calibration set is useful for exercising the workflow. Assemble a permitted, deduplicated, representative production calibration set with layout, image size and OCR distribution covering the target workload before making accuracy or performance claims. Freeze the data prior to final testing. Use the ModelSlim dataset format to introduce production data where the fixture harness does not cover the required dimensions or formats.

The wrapper uses local weights with custom model code disabled and runs a real NPU arithmetic probe before starting ModelSlim. `work/ptq-run/ptq.json`, `recipe.yaml` and `modelslim.log` preserve inputs and status. `artifacts_checked` means the expected output format passed local checks. A service smoke test is a separate required check.

## Compare BF16 and W8A8

On the target Ascend runtime start each variant sequentially on the same device, or on dedicated hardware with identical settings and no concurrent inference. The vLLM Ascend [quantization guide](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/feature_guide/quantization.html) uses the `ascend` plugin for ModelSlim artifacts. Begin eager to isolate kernel support from graph compilation. Compare with the same software build, TP, image count, context length, decode settings and concurrency, after warm-up. Retain the driver and container versions, NPU SKU, prompt/output lengths, memory peak, OOMs and completed requests per second alongside the outcome. This tool's latency includes image preparation, HTTP and generation. It does not measure TTFT, throughput at load, or peak memory.

```bash
# First launch BF16, run the baseline evaluator, then stop it before using the same device for W8A8.
vllm serve /models/qwen3vl4bf16 --served-model-name qwen-base --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --max-model-len 8192 --enforce-eager --limit-mm-per-prompt '{"image":1,"video":0}'
# Second launch uses the same flags with the AscendV1 artifact and the correct quantization plug-in.
vllm serve work/ptq-run/weights --served-model-name qwen-w8a8 --host 127.0.0.1 --port 8001 \
  --dtype bfloat16 --max-model-len 8192 --enforce-eager --limit-mm-per-prompt '{"image":1,"video":0}' --quantization ascend
```

Check each service with a real local image before measuring its version. Run the corresponding line while it is active.

```bash
python -m pg_eval run --data work/fixtures --split dev --backend qwen --model qwen-base \
  --base-url http://127.0.0.1:8000/v1 --output work/base.jsonl --timings work/base-times.jsonl
python -m pg_eval run --data work/fixtures --split dev --backend qwen --model qwen-w8a8 \
  --base-url http://127.0.0.1:8001/v1 --output work/quant.jsonl --timings work/quant-times.jsonl
python -m pg_vl_optimization gate --tasks-root work/fixtures --split dev \
  --baseline work/base.jsonl --candidate work/quant.jsonl \
  --baseline-timings work/base-times.jsonl --candidate-timings work/quant-times.jsonl \
  --max-p95-ratio 1.05 --output work/w8a8-gate.json
```

The gate pairs results by task identity and checks accuracy, parseable verifier coverage, drops across task families and difficulty, and optionally a p95 latency ratio. Missing predictions and transport errors fail the gate. Exit 2 records a failed comparison; exit 1 indicates invalid inputs or execution failure. Default thresholds are initial engineering choices and should be calibrated against labeled data and a workload SLO. Review the grouped bootstrap interval and slice denominators. Use the locked `test` split only for the final evaluation after the recipe and thresholds are fixed. If the candidate fails, continue serving BF16 and debug a representative failure slice on dev.

## Curate teacher responses for student LoRA

Use a strong, approved local or internal OpenAI-compatible Qwen service as a teacher. Its run consumes prompts and images from train. The verifier executes separately against train references, validates exact OCR, counts, table values and relations, and requires higher IoU by default for grounding responses. Curation rejects prediction IDs outside train, records filtered-row counts, and exports exactly the [training schema](../pg_vl_training/) with the teacher identity and immutable revision in a separate provenance record.

```bash
# Set these to the teacher service's model name and checkpoint revision.
: "${TEACHER_MODEL:?Set TEACHER_MODEL}"
: "${TEACHER_REVISION:?Set TEACHER_REVISION}"
python -m pg_eval run --data work/fixtures --split train --backend qwen --model "$TEACHER_MODEL" \
  --base-url http://127.0.0.1:8002/v1 --output work/teacher.jsonl
python -m pg_vl_optimization distill --tasks-root work/fixtures --predictions work/teacher.jsonl \
  --teacher-model "$TEACHER_MODEL" --teacher-revision "$TEACHER_REVISION" --output work/student-data
python -m pg_vl_training audit --manifest work/student-data/train.jsonl --image-root work/fixtures
```

This is sequence-level response distillation via supervised tuning. There is no teacher-logit/KL implementation. Compare the trained student against the same unmodified student, keep teacher and student holdout exposure equivalent, and consider a human quality audit before using teacher outputs beyond deterministically verifiable fields. Keep run artifacts and original document images in the approved data environment.

## CPU validation

```bash
python -m pip install 'PyYAML>=6,<7'
python -m unittest discover -s pg_vl_optimization/tests -v
```

The test checkpoints and teacher outputs are simulated. No weights or accelerator performance claims are bundled.
