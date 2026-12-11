#!/usr/bin/env bash
# Run from the repository root, using the dependencies in the PG deployment guide.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s tests -p 'test_qwenvl*.py' -v
python -m unittest discover -s pg_vl_training/tests -v
python -m unittest discover -s pg_vl_optimization/tests -v
python -m unittest discover -s pg_eval/tests -v
python -m unittest discover -s pg_acceptance/tests -v
python -m unittest discover -s pg_dataset/tests -v
python -m unittest discover -s pg_vl_batch/tests -v
python -m unittest discover -s pg_vl_batch_quality/tests -v
