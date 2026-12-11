# Changelog

Maintained by PG.

## 0.1.0

- First Qwen-VL PG Python distribution with six CLI entry points for serving, inference, batch jobs, quality reports, evaluation, dataset preparation and acceptance evidence.
- Includes the resumable request ledger, explicit retry policy, multimodal corpus validation and paired comparison tooling.
- The base installation uses the Python standard library. Qwen model weights, Docker images, optional media utilities, training and quantization environments are installed separately.
- CPU inference and interrupted batch recovery are documented in the repository. Accelerator serving profiles require the documented host stack and on-device qualification.
