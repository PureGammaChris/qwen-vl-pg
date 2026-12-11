import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pg_eval.fixtures import make_fixtures
from pg_eval.verify import read_jsonl

from pg_vl_optimization.__main__ import main
from pg_vl_optimization.data import curate_teacher, file_sha, prepare_calibration, write_json, write_jsonl
from pg_vl_optimization.gate import release_gate
from pg_vl_optimization.ptq import prepare_ptq, quantized_inventory, validate_calibration

REVISION = "1" * 40
RECIPE = """
apiversion: multimodal_vlm_modelslim_v1
metadata:
  config_id: qwen3_vl_4b_w8a8
  verified_model_types: [Qwen3-VL-4B-Instruct]
  label: {w_bit: 8, a_bit: 8, is_sparse: false, kv_cache: false}
spec:
  process:
    - type: iter_smooth
    - type: linear_quant
      qconfig:
        act: {scope: per_tensor, dtype: int8}
        weight: {scope: per_channel, dtype: int8}
  save:
    - {type: ascendv1_saver, part_file_size: 4}
  dataset: calibImages
  default_text: Describe this image.
"""


def _model_files(path, *, quantized=False):
    path.mkdir()
    write_json(path / "config.json", {
        "model_type": "qwen3_vl",
        "architectures": ["Qwen3VLForConditionalGeneration"],
        "text_config": {"hidden_size": 2560, "num_hidden_layers": 36, "dtype": "bfloat16"},
    })
    for filename in ("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json"):
        write_json(path / filename, {})
    if quantized:
        write_json(path / "quant_model_description.json", {"language_layer.weight": "W8A8"})
        shard = "quant_model_weights-00001-of-00001.safetensors"
        key = "language_layer.weight"
        header = json.dumps({key: {"dtype": "I8", "shape": [1], "data_offsets": [0, 1]}}).encode()
        (path / shard).write_bytes(len(header).to_bytes(8, "little") + header + bytes(1))
        write_json(path / "quant_model_weights.safetensors.index.json", {"weight_map": {key: shard}})
    else:
        (path / "model.safetensors").write_bytes(b"simulated float fixture")


class OptimizationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.shared.cleanup)
        cls.fixtures = Path(cls.shared.name) / "fixtures"
        make_fixtures(cls.fixtures, seed=7)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def _predictions(self, split, name=None):
        rows = read_jsonl(self.fixtures / f"gold-{split}.jsonl")
        outputs = [
            {"id": row["id"], "text": row["value"] if isinstance(row["value"], str) else json.dumps(row["value"])}
            for row in rows
        ]
        if name:
            write_jsonl(self.root / name, outputs)
        return outputs

    def _plan_arguments(self):
        calibration = self.root / "calibration"
        prepare_calibration(self.fixtures, calibration, limit=3)
        model = self.root / "baseline"
        _model_files(model)
        recipe = self.root / "source.yaml"
        recipe.write_text(RECIPE, encoding="utf-8")
        self.enterContext(patch("pg_vl_optimization.ptq.RECIPE_SHA256", file_sha(recipe)))
        return dict(model=model, model_revision=REVISION, recipe=recipe, calibration=calibration,
                    workdir=self.root / "ptq")

    def test_calibration_is_reproducible_and_train_only(self):
        dest_one, dest_two = self.root / "ca", self.root / "cb"
        report = prepare_calibration(self.fixtures, dest_one, limit=5)
        self.assertEqual(report, prepare_calibration(self.fixtures, dest_two, limit=5))
        self.assertEqual(report, validate_calibration(dest_one))
        self.assertEqual(5, len({row["group"] for row in report["samples"]}))
        self.assertTrue(all(row["id"].startswith("train-") for row in report["samples"]))
        self.assertTrue(all(set(row) == {"image", "text"} for row in read_jsonl(dest_one / "calib_data.jsonl")))
        with self.assertRaises(FileExistsError):
            prepare_calibration(self.fixtures, dest_one)

    def test_require_image_and_index_integrity(self):
        output = self.root / "calibration"
        report = prepare_calibration(self.fixtures, output)
        file = output / report["samples"][0]["file"]
        file.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "image bytes"):
            validate_calibration(output)

    def test_teacher_outputs_filter_then_export_training_schema(self):
        rows = self._predictions("train")
        dropped_id = rows[0]["id"]
        rows[0]["text"] = "malformed answer"
        teacher = self.root / "teacher.jsonl"
        write_jsonl(teacher, rows)
        dest = self.root / "lora"
        report = curate_teacher(self.fixtures, teacher, dest, teacher_model="teachers/large",
                                teacher_revision=REVISION)
        output = read_jsonl(dest / "train.jsonl")
        self.assertEqual(len(rows) - 1, len(output))
        self.assertNotIn(dropped_id, {row["id"] for row in output})
        self.assertEqual({"id", "split", "group_id", "images", "prompt", "response"}, set(output[0]))
        self.assertTrue(all(row["split"] == "train" for row in output))
        self.assertEqual(1, report["counts"]["invalid"])
        self.assertEqual(REVISION, report["teacher_revision"])

    def test_teacher_rejects_holdout_prediction(self):
        self._predictions("dev", "dev.jsonl")
        output = self.root / "distill"
        with self.assertRaisesRegex(ValueError, "no corresponding task"):
            curate_teacher(self.fixtures, self.root / "dev.jsonl", output,
                           teacher_model="teachers/large", teacher_revision=REVISION)
        self.assertFalse(output.exists())

    def test_teacher_rejects_partial_run_below_threshold_without_output(self):
        teacher, target = self.root / "train.jsonl", self.root / "distill"
        write_jsonl(teacher, self._predictions("train")[:1])
        with self.assertRaisesRegex(ValueError, "below acceptance gate"):
            curate_teacher(self.fixtures, teacher, target, teacher_model="teachers/large",
                           teacher_revision=REVISION, min_accept_rate=1)
        self.assertFalse(target.exists())

    def test_gate_checks_accuracy_coverage_and_timing(self):
        baseline = self.root / "baseline.jsonl"
        candidate = self.root / "candidate.jsonl"
        outputs = self._predictions("dev", baseline.name)
        write_jsonl(candidate, outputs)
        ref_lat, new_lat = self.root / "ref-lat.jsonl", self.root / "new-lat.jsonl"
        write_jsonl(ref_lat, [{"id": row["id"], "latency_ms": 10} for row in outputs])
        write_jsonl(new_lat, [{"id": row["id"], "latency_ms": 12} for row in outputs])
        result = release_gate(self.fixtures, baseline, candidate, baseline_timings=ref_lat,
                              candidate_timings=new_lat, max_p95_ratio=1.3)
        self.assertTrue(result["passed"])
        self.assertAlmostEqual(1.2, result["latency"]["candidate_to_baseline_p95"])
        result = release_gate(self.fixtures, baseline, candidate, baseline_timings=ref_lat,
                              candidate_timings=new_lat, max_p95_ratio=1.1)
        self.assertFalse(result["passed"])
        self.assertIn("p95 latency ratio", result["reasons"][0])

        outputs[0] = {"id": outputs[0]["id"], "error": "model server unavailable"}
        write_jsonl(candidate, outputs)
        result = release_gate(self.fixtures, baseline, candidate)
        self.assertFalse(result["passed"])
        self.assertTrue(any("missing predictions or transport errors" in clue for clue in result["reasons"]))

    def test_gate_cli_reports_failure_and_keeps_evidence(self):
        self._predictions("dev", "baseline.jsonl")
        candidate = self.root / "candidate.jsonl"
        write_jsonl(candidate, [])
        out = self.root / "gate.json"
        code = main(["gate", "--tasks-root", str(self.fixtures), "--baseline", str(self.root / "baseline.jsonl"),
                     "--candidate", str(candidate), "--output", str(out)])
        self.assertEqual(2, code)
        self.assertFalse(json.loads(out.read_text())["passed"])

    def test_gate_forbids_train_and_unpaired_timing(self):
        self._predictions("dev", "outputs.jsonl")
        output = self.root / "outputs.jsonl"
        with self.assertRaisesRegex(ValueError, "Only dev and test"):
            release_gate(self.fixtures, output, output, split="train")
        with self.assertRaisesRegex(ValueError, "requires both"):
            release_gate(self.fixtures, output, output, max_p95_ratio=1)

    def test_ptq_plan_locks_recipe_revision_and_train_calibration(self):
        args = self._plan_arguments()
        with patch("pg_vl_optimization.ptq._run_modelslim") as launch:
            report = prepare_ptq(**args)
        launch.assert_not_called()
        self.assertEqual("planned", report["status"])
        self.assertEqual(REVISION, report["model_source_revision"])
        self.assertEqual("train", report["calibration"]["split"])
        self.assertIn("--config_path", report["argv"])
        self.assertEqual(["--trust_remote_code", "False"], report["argv"][-2:])
        self.assertIn(str(args["calibration"]), (args["workdir"] / "recipe.yaml").read_text())
        self.assertFalse((args["workdir"] / "weights").exists())

    def test_ptq_can_record_a_simulated_backend_artifact(self):
        args = self._plan_arguments()

        def simulate(argv, workdir):
            self.assertIn("npu", argv)
            _model_files(workdir / "weights", quantized=True)

        with patch("pg_vl_optimization.ptq._run_modelslim", side_effect=simulate):
            report = prepare_ptq(**args, execute=True)
        self.assertEqual("artifacts_checked", report["status"])
        self.assertIn("quant_model_description.json", report["quantized_files"])

    def test_ptq_records_process_failure(self):
        args = self._plan_arguments()
        with patch("pg_vl_optimization.ptq._run_modelslim",
                   side_effect=subprocess.CalledProcessError(1, ["msmodelslim"])):
            with self.assertRaises(subprocess.CalledProcessError):
                prepare_ptq(**args, execute=True)
        report = json.loads((args["workdir"] / "ptq.json").read_text())
        self.assertEqual("failed", report["status"])

    def test_quantized_inventory_fails_missing_shards(self):
        weights = self.root / "weights"
        _model_files(weights, quantized=True)
        (weights / "quant_model_weights-00001-of-00001.safetensors").rename(
            weights / "quant_model_weights-00001-of-00002.safetensors")
        with self.assertRaisesRegex(ValueError, "shard sequence is incomplete"):
            quantized_inventory(weights)

    def test_quantized_inventory_fails_wrong_weight_map(self):
        weights = self.root / "weights"
        _model_files(weights, quantized=True)
        write_json(weights / "quant_model_weights.safetensors.index.json",
                   {"weight_map": {"language_layer.weight": "wrong.safetensors"}})
        with self.assertRaisesRegex(ValueError, "does not map"):
            quantized_inventory(weights)

    def test_ptq_rejects_tampered_recipe_before_writing(self):
        args = self._plan_arguments()
        with args["recipe"].open("a") as recipe:
            recipe.write("# wrong upstream bytes\n")
        with self.assertRaisesRegex(ValueError, "digest differs"):
            prepare_ptq(**args)
        self.assertFalse(args["workdir"].exists())


if __name__ == "__main__":
    unittest.main()
