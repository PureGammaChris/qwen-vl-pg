# Release PG packages

**Maintained by PG.** Each GitHub Release includes a Python wheel, a source distribution, and a SHA-256 manifest. GitHub also provides repository-wide source archives from the tagged commit.

## Install a published package

Download the wheel and run `python -m pip install ./pg_qwen_vl-0.1.0-py3-none-any.whl`. Run `pg-qwenvl --version` to check the installation. To verify all three attached files, download them into one directory and run `sha256sum --check --strict SHA256SUMS`. For the wheel alone, run `sha256sum pg_qwen_vl-0.1.0-py3-none-any.whl` and compare the result with the wheel entry in `SHA256SUMS`.

See the [Python package guide](python-package.md) for the included tools. LoRA training and quantization use the full source tree. The qualification command requires a Git checkout of the release tag because it reads the committed sources.

## Build a candidate

Run from the repository root using Python 3.11.

```bash
python -m pip install build==1.2.2.post1
python -m build --outdir dist .
python scripts/verify-pg-release.py dist pg-qwen-vl 0.1.0
(cd dist && sha256sum -- *.whl *.tar.gz > SHA256SUMS)
```

Keep each version's build outputs in a clean directory. The package index is used for build tools and declared runtime dependencies. Model weights and accelerator runtimes are supplied separately.

## Publish a GitHub Release

1. Update the PG version in `pg_qwenvl/__init__.py` and add `docs/releases/vVERSION.md`. Push the reviewed change to `master` and confirm that **PG multimodal CPU verification** passed on that commit.
2. In GitHub Actions, select **Publish PG release** on `master` and enter the version without the `v`. Leave **Publish a GitHub Release after validation** unchecked to build and validate the artifacts only. Enable it to also publish the checked artifacts.
3. Check the published tag and download the attached files. The publishing job rechecks their checksums and verifies that the tag points to the commit used for the build.

A CPU CI pass enables software packaging. Record accelerator model, CANN and framework versions, and results in a separate hardware qualification run.
