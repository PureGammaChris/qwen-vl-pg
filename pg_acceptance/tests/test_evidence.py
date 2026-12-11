import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pg_acceptance.evidence import compare, seal, validate_hardware
from pg_eval.fixtures import make_fixtures
from pg_eval.verify import load_gold, load_tasks

COMMIT = "a" * 40
WEIGHTS = {"kind": "hf_revision", "sha256_or_revision": "b" * 40}
PROTOCOL = {"precision": "bfloat16", "max_new_tokens": 64, "video_frames": 8,
            "decoding": "greedy", "warmup_requests": 0, "concurrency": 1}


def write_lines(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


class BundleTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "data"
        make_fixtures(self.data, split_sizes={"train": 2, "dev": 2, "test": 5})
        tasks = load_tasks(self.data, ("test",))
        gold = load_gold(self.data, tasks, ("test",))
        self.predictions = [(item_id, str(value) if isinstance(value, (str, int)) else json.dumps(value))
                            for item_id, value in gold.items()]

    def bundle(self, name, *, device="cpu", mode="replay", mutation=None, latency=15, revision=WEIGHTS,
               precision="bfloat16", not_probe_device=None):
        directory = self.root / name
        directory.mkdir()
        predictions = [{"id": item_id, "text": value} for item_id, value in self.predictions]
        if mutation == "wrong":
            predictions[0]["text"] = "A verbose unparseable answer"
        if mutation == "error":
            predictions[0] = {"id": predictions[0]["id"], "error": "ProbeError"}
        write_lines(directory / "predictions.jsonl", predictions)
        write_lines(directory / "timings.jsonl", [{"id": row["id"], "latency_ms": latency}
                                                  for row in predictions if "text" in row])
        if mode == "replay":
            report = {"kind": "offline-replay"}
        else:
            # Synthetic API-contract fixture only. No device operations occur in this test.
            report = {"device": not_probe_device or device, "dtype": precision, "matmul_ok": True,
                      "torch": "test-fixture", "torch_npu": "test-fixture", "device_name": "test-fixture",
                      "kind": "llava-eval-runtime", "model": "fixture/model",
                      "hf_revision": revision["sha256_or_revision"], "max_new_tokens": 64,
                      "video_frames": 8, "warmup_requests": 0}
        (directory / "hardware.json").write_text(json.dumps(report), encoding="utf-8")
        seal(directory, self.data, split="test", engine="llava", model="fixture/model", model_identity=revision,
             source_commit=COMMIT, device=device, mode=mode, protocol={**PROTOCOL, "precision": precision},
             cohort="synthetic")
        return directory

    def gate(self, base, cand, purpose="replay", **overrides):
        thresholds = {"min_accuracy": 0.5, "min_coverage": 0.9, "max_accuracy_drop": 0.02,
                      "max_slice_drop": 0.1, "min_groups": 2, "max_p95_ratio": 1.5}
        return compare(self.data, base, cand, split="test", purpose=purpose, **(thresholds | overrides))

    def test_replay_reports_exact_fingerprint_and_p95(self):
        a = self.bundle("base")
        b = self.bundle("candidate", latency=18)
        report = self.gate(a, b)
        self.assertTrue(report["passed"])
        self.assertEqual(report["cohort"], "synthetic")
        self.assertEqual(report["comparison"]["overall"]["accuracy_delta"], 0)
        self.assertEqual(report["latency"]["candidate_to_baseline"], 1.2)
        self.assertEqual(report["task_identity"]["groups"], 5)
        self.assertEqual(len(report["baseline_record_sha256"]), 64)

    def test_tampered_artifact_and_different_checkpoint_are_rejected(self):
        a = self.bundle("base")
        b = self.bundle("candidate", revision={"kind": "hf_revision", "sha256_or_revision": "f" * 40})
        with self.assertRaisesRegex(ValueError, "model_identity"):
            self.gate(a, b)
        b = self.bundle("clean-copy")
        path = b / "timings.jsonl"
        path.write_text(path.read_text().replace("15", "16"))
        with self.assertRaisesRegex(ValueError, "changed during validation"):
            self.gate(a, b)

    def test_matched_ascend_cuda_records_and_no_replay_promotion(self):
        a = self.bundle("ascend", device="npu:0", mode="accelerator")
        b = self.bundle("cuda", device="cuda:0", mode="accelerator")
        report = self.gate(a, b, "portability")
        self.assertEqual(report["device_pair"], ["npu:0", "cuda:0"])
        self.assertTrue(report["passed"])
        c = self.bundle("cpu")
        with self.assertRaisesRegex(ValueError, "requires distinct Ascend and CUDA"):
            self.gate(a, c, "portability")
        with self.assertRaisesRegex(ValueError, "probe device"):
            self.bundle("wrong-probe", device="npu:0", mode="accelerator", not_probe_device="cpu")

    def test_truncated_run_cannot_pass_or_get_success_only_latency(self):
        a = self.bundle("base")
        b = self.bundle("candidate", mutation="error")
        report = self.gate(a, b)
        self.assertFalse(report["passed"])
        self.assertIsNone(report["latency"])
        self.assertIn("candidate has incomplete inference results", report["reasons"])

    def test_quality_and_latency_thresholds(self):
        a = self.bundle("base", latency=10)
        b = self.bundle("candidate", mutation="wrong", latency=25)
        report = self.gate(a, b)
        self.assertFalse(report["passed"])
        self.assertIn("candidate accuracy regression exceeds the configured limit", report["reasons"])
        self.assertIn("candidate p95 ratio exceeds the configured limit", report["reasons"])

    def test_gold_fingerprint_change_is_rejected(self):
        a = self.bundle("base")
        b = self.bundle("candidate")
        path = self.data / "gold-test.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["value"] += 1
        write_lines(path, rows)
        with self.assertRaisesRegex(ValueError, "gold identity"):
            self.gate(a, b)


class QwenHardwareSchemaTests(unittest.TestCase):
    def test_supervised_engine_evidence_matches_code_weights_and_media(self):
        report = {"kind": "qwen-hardware", "schema_version": 1, "ok": True, "backend": "ascend-a2",
                  "model": "Qwen/Qwen3-VL-4B-Instruct", "source_commit": COMMIT, "model_identity": WEIGHTS,
                  "fixtures_sha256": "0" * 64,
                  "profile": {"dtype": "bfloat16", "quantization": None, "device_count": 1, "context": 8192,
                              "max_seqs": 4, "images": 4, "videos": 1, "video_frames": 8, "graphs": False},
                  "image": {"id": "sha256:" + "1" * 64},
                  "cleanup": {"ok": True}, "preflight": {"backend": "ascend-a2",
                  "devices": [{"device": "npu:0", "name": "synthetic-device"}]},
                  "checks": [{"ok": True, "modalities": [kind]} for kind in ("text", "image", "video")],
                  "evaluation": {"split": "test", "max_new_tokens": 64, "warmup_requests": 0,
                                 "ordered_tasks_sha256": "5" * 64, "predictions_sha256": "6" * 64,
                                 "timings_sha256": "7" * 64, "outputs": 12, "runtime_errors": 0,
                                 "prior_smoke_requests": 3}}
        args = {"engine": "qwen", "mode": "accelerator", "device": "npu:0",
                "model": report["model"], "model_identity": WEIGHTS, "source_commit": COMMIT, "protocol": PROTOCOL,
                "files": {"predictions.jsonl": "6" * 64, "timings.jsonl": "7" * 64}, "split": "test",
                "task_identity": {"ordered_tasks_sha256": "5" * 64, "items": 12}}
        validate_hardware(report, **args)
        with self.assertRaisesRegex(ValueError, "managed container"):
            validate_hardware({**report, "evaluation": None}, **args)
        with self.assertRaisesRegex(ValueError, "managed container"):
            validate_hardware(report, **(args | {"files": {**args["files"], "timings.jsonl": "8" * 64}}))
        with self.assertRaisesRegex(ValueError, "dtype or video frames"):
            validate_hardware(report, **(args | {"protocol": {**PROTOCOL, "video_frames": 9}}))
        local = {"kind": "local_checkpoint", "sha256_or_revision": "4" * 64}
        validate_hardware(report | {"model_identity": {**local, "files": 8}}, **(args | {"model_identity": local}))
        with self.assertRaisesRegex(ValueError, "inventory count"):
            validate_hardware(report | {"model_identity": local}, **(args | {"model_identity": local}))
        with self.assertRaisesRegex(ValueError, "code or weights"):
            validate_hardware(report, **(args | {"source_commit": "2" * 40}))
        report["checks"].pop()
        with self.assertRaisesRegex(ValueError, "video evidence"):
            validate_hardware(report, **args)
        report["cleanup"]["ok"] = False
        with self.assertRaisesRegex(ValueError, "cleanup"):
            validate_hardware(report, **args)


if __name__ == "__main__":
    unittest.main()
