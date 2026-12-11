import hashlib
import json
import shutil
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from pg_acceptance.evidence import seal
from pg_eval.fixtures import make_fixtures
from pg_eval.verify import load_tasks
from pg_qwenvl import DEFAULT_MODEL
from pg_qwenvl.deploy import BASE_VLLM, Profile
from pg_qwenvl.qualification import LABEL, _cleanup, _port_binding, _preflight, load_cases, qualify, _source_commit
from pg_qwenvl.smoke import _png


CID = "c" * 64
IMAGE_ID = "sha256:" + "d" * 64
REVISION = "e" * 40
SOURCE = "f" * 40
PROOF = {
    "backend": "cuda", "vllm": BASE_VLLM, "torch": "cpu-test-harness-placeholder",
    "devices": [{"device": "cuda:0", "name": "simulated hardware"}],
}


def _manifest(path):
    path.mkdir()
    (path / "image.png").write_bytes(_png((0, 0, 255)))
    # The HTTP transport fixture only needs an MP4 signature. It never decodes it.
    (path / "motion.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
    obj = {"version": 1, "cases": [
        {"id": "text", "prompt": "Add three and five", "expected": "8", "media": []},
        {"id": "image", "prompt": "What is the color?", "expected": "blue",
         "media": [{"kind": "image", "path": "image.png"}]},
        {"id": "video", "prompt": "What comes first?", "expected": "red then green",
         "media": [{"kind": "video", "path": "motion.mp4"}]},
    ]}
    manifest = path / "cases.json"
    manifest.write_text(json.dumps(obj), encoding="utf-8")
    return manifest, obj


class QualificationAPI(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, status, doc):
        raw = json.dumps(doc).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def authorized(self):
        return self.headers.get("Authorization") == "Bearer " + self.server.token

    def do_GET(self):
        if not self.authorized() and self.server.auth_required:
            self.reply(401, {"error": "unauthorized"})
            return
        self.reply(200, {"data": [{"id": self.server.served_model}]})

    def do_POST(self):
        if not self.authorized():
            self.reply(401, {"error": "unauthorized"})
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        content = body["messages"][0]["content"]
        kinds = [item["type"] for item in content[1:]]
        self.server.modalities_seen.extend(kinds or ["text"])
        answer = {"text": "8", "image_url": "blue", "video_url": "red then green"}[(kinds or ["text"])[0]]
        self.reply(200, {
            "model": self.server.response_model,
            "choices": [{"message": {"content": answer}, "finish_reason": self.server.finish_reason}],
        })


class FixtureTests(unittest.TestCase):
    def test_source_check_covers_host_evaluator(self):
        with patch("pg_qwenvl.qualification._checked", side_effect=[SOURCE, " M pg_eval/runner.py"]) as git:
            with self.assertRaisesRegex(RuntimeError, "evaluation code"):
                _source_commit(Path("/checkout"))
            self.assertEqual(git.call_args.args[0][-2:], ["pg_qwenvl", "pg_eval"])

    def test_snapshots_and_hashes_are_stable_and_content_sensitive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            one, obj = _manifest(root / "one")
            two, _ = _manifest(root / "two")
            hashes = []
            for number, manifest in enumerate((one, two)):
                snap = root / f"snapshot-{number}"
                snap.mkdir()
                cases, sha, records = load_cases(manifest, snap)
                hashes.append(sha)
                self.assertEqual(cases[-1].modalities, ["video"])
                self.assertEqual(cases[-1].media[0].path.read_bytes(), (manifest.parent / "motion.mp4").read_bytes())
                self.assertEqual(len(records[-1]["media"][0]["sha256"]), 64)
            self.assertEqual(*hashes)
            obj["cases"][2]["media"][0]["path"] = "../one/motion.mp4"
            two.write_text(json.dumps(obj), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "inside the manifest"):
                with tempfile.TemporaryDirectory() as new:
                    load_cases(two, Path(new))

            obj["cases"][2]["media"][0]["path"] = "motion.mp4"
            two.write_text(json.dumps(obj), encoding="utf-8")
            (two.parent / "motion.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42changed")
            with tempfile.TemporaryDirectory() as new:
                self.assertNotEqual(load_cases(two, Path(new))[1], hashes[0])

    def test_mixed_case_cannot_replace_standalone_modalities(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest, obj = _manifest(Path(tmp) / "inputs")
            obj["cases"][2]["media"].extend(obj["cases"][1]["media"])
            obj["cases"][1]["media"] = []
            manifest.write_text(json.dumps(obj), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "covering real image and video"):
                with tempfile.TemporaryDirectory() as new:
                    load_cases(manifest, Path(new))

    def test_port_or_preflight_mismatch_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "loopback"):
            _port_binding({"NetworkSettings": {"Ports": {"8000/tcp": [{"HostIp": "0.0.0.0", "HostPort": "7881"}]}}})
        with self.assertRaisesRegex(RuntimeError, "requested accelerator"):
            _preflight(json.dumps({"preflight": PROOF}), Profile("ascend-a2"))


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest, _ = _manifest(self.root / "input")
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), QualificationAPI)
        self.server.token = "unset"
        self.server.auth_required = True
        self.server.served_model = DEFAULT_MODEL
        self.server.response_model = DEFAULT_MODEL
        self.server.finish_reason = "stop"
        self.server.modalities_seen = []
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.thread.join, 4)
        self.addCleanup(self.server.shutdown)
        self.commands = []
        self.nonce = None
        self.running = False

    def fake_docker(self, argv, *, timeout, env=None, stderr=False):
        self.commands.append(argv)
        args = argv[:2]
        if args == ["docker", "create"]:
            self.nonce = argv[argv.index("--label") + 1].split("=")[1]
            self.server.token = env["VLLM_API_KEY"]
            self.assertIn("127.0.0.1::8000", argv)
            self.assertNotIn(self.server.token, argv)
            return CID
        if argv[:3] == ["docker", "container", "inspect"]:
            self.assertEqual(argv[-1], CID)
            return json.dumps([{
                "Id": CID, "Image": IMAGE_ID, "Config": {"Labels": {LABEL: self.nonce}},
                "State": {"Running": self.running, "Status": "running" if self.running else "created"},
                "NetworkSettings": {"Ports": {
                    "8000/tcp": [{"HostIp": "127.0.0.1", "HostPort": str(self.server.server_port)}],
                }},
            }])
        if argv[:3] == ["docker", "image", "inspect"]:
            self.assertEqual(argv[-1], IMAGE_ID)
            return json.dumps([{"Id": IMAGE_ID, "RepoDigests": ["registry/model@" + IMAGE_ID]}])
        self.assertEqual(argv[-1], CID)
        if args == ["docker", "start"]:
            self.running = True
            return CID
        if args == ["docker", "logs"]:
            self.assertTrue(stderr)
            return "engine message\n" + json.dumps({"preflight": PROOF}) + "\n"
        if args == ["docker", "stop"]:
            self.running = False
            return CID
        if args == ["docker", "rm"]:
            return CID + "\n"
        raise AssertionError(f"unexpected fake Docker command: {argv}")

    def run_gate(self, **options):
        output = self.root / "evidence"
        with patch("pg_qwenvl.qualification.verify_host"), \
             patch("pg_qwenvl.qualification._source_commit", return_value=SOURCE), \
             patch("pg_qwenvl.qualification._runtime_snapshot"), \
             patch("pg_qwenvl.qualification._checked", side_effect=self.fake_docker):
            report = qualify(
                Profile("cuda", revision=REVISION),
                checkout=self.root, fixtures=self.manifest, evidence_dir=output, cache=self.root / "cache",
                startup_timeout=15, request_timeout=1, **options,
            )
        raw = (output / "evidence.json").read_text()
        self.assertNotIn(self.server.token, raw)
        self.assertEqual(json.loads(raw), report)
        return report

    def test_owned_lifecycle_and_minimal_record(self):
        report = self.run_gate()
        self.assertTrue(report["ok"])
        self.assertEqual(report["source_commit"], SOURCE)
        self.assertEqual(report["profile"], {
            "dtype": "bfloat16", "quantization": None, "device_count": 1,
            "context": 8192, "max_seqs": 4, "images": 4, "videos": 1, "video_frames": 12,
            "memory_fraction": 0.82, "graphs": False,
        })
        self.assertEqual(report["model_identity"]["sha256_or_revision"], REVISION)
        self.assertEqual(report["image"]["id"], IMAGE_ID)
        self.assertEqual(report["preflight"]["devices"][0]["device"], "cuda:0")
        self.assertTrue(all(c["ok"] for c in report["checks"]))
        self.assertNotIn("expected", report["checks"][0])
        self.assertNotIn("prompt", report["fixture_inventory"][0])
        self.assertNotIn("path", report["fixture_inventory"][1]["media"][0])
        self.assertEqual(self.server.modalities_seen, ["text", "image_url", "video_url"])
        self.assertEqual(self.commands[-1], ["docker", "rm", "-f", CID])

    def test_rejects_smoke_assets_reused_for_evaluation(self):
        data = self.root / "eval"
        make_fixtures(data, split_sizes={"train": 1, "dev": 1, "test": 1})
        task = next(iter(load_tasks(data, ("test",)).values()))
        shutil.copyfile(data / task["image"], self.manifest.parent / "image.png")
        report = self.run_gate(eval_data=data)
        self.assertFalse(report["ok"])
        self.assertEqual(report["failure"]["stage"], "eval_data")
        self.assertIn("share media", report["failure"]["message"])
        self.assertFalse(self.commands)

    def test_same_container_holds_private_predictions_before_cleanup(self):
        data = self.root / "eval"
        make_fixtures(data, split_sizes={"train": 1, "dev": 1, "test": 1},
                      include_video=shutil.which("ffmpeg") is not None, video_groups_per_split=1)
        reference = (data / "gold-test.jsonl").read_bytes()
        for answer in data.glob("gold-*.jsonl"):
            answer.unlink()
        tasks = load_tasks(data, ("test",))
        report = self.run_gate(eval_data=data, eval_max_tokens=32)
        self.assertTrue(report["ok"], report.get("failure"))
        block = report["evaluation"]
        self.assertEqual(block["outputs"], len(tasks))
        self.assertEqual(block["max_new_tokens"], 32)
        self.assertEqual(block["prior_smoke_requests"], 3)
        self.assertEqual(block["split"], "test")
        for file, key in (("predictions.jsonl", "predictions_sha256"), ("timings.jsonl", "timings_sha256")):
            raw = (self.root / "evidence" / file).read_bytes()
            self.assertEqual(block[key], hashlib.sha256(raw).hexdigest())
            self.assertEqual(len(raw.splitlines()), len(tasks))
        modalities = ["video_url" if "video" in task else "image_url" for task in tasks.values()]
        self.assertEqual(self.server.modalities_seen, ["text", "image_url", "video_url"] + modalities)
        self.assertEqual(self.commands[-1], ["docker", "rm", "-f", CID])
        (data / "gold-test.jsonl").write_bytes(reference)
        directory = self.root / "evidence"
        shutil.copyfile(directory / "evidence.json", directory / "hardware.json")
        receipt = seal(directory, data, split="test", engine="qwen", model=DEFAULT_MODEL,
                       model_identity=report["model_identity"], source_commit=SOURCE, device="cuda:0",
                       mode="accelerator", cohort="synthetic", protocol={
                           "precision": "bfloat16", "max_new_tokens": 32, "video_frames": 12,
                           "warmup_requests": 0, "decoding": "greedy", "concurrency": 1,
                       })
        self.assertEqual(receipt["items"], len(tasks))

    def test_unprotected_service_cannot_qualify(self):
        self.server.auth_required = False
        report = self.run_gate()
        self.assertFalse(report["ok"])
        self.assertEqual(report["failure"]["stage"], "startup")
        self.assertIn("credential", report["failure"]["message"])
        self.assertEqual(self.server.modalities_seen, [])
        self.assertTrue(report["cleanup"]["ok"])

    def test_case_requires_model_identity_on_each_response(self):
        self.server.response_model = "different-model"
        report = self.run_gate(retain_text=True)
        self.assertFalse(report["ok"])
        self.assertEqual(report["failure"]["stage"], "inference")
        self.assertIn("requested model ID", report["failure"]["message"])
        self.assertTrue(report["cleanup"]["ok"])

    def test_truncated_answer_is_recorded_as_failure(self):
        self.server.finish_reason = "length"
        report = self.run_gate(retain_text=True)
        self.assertFalse(report["ok"])
        self.assertEqual(report["failure"]["stage"], "verifiers")
        self.assertEqual(report["checks"][0]["output"], "8")
        self.assertTrue(report["cleanup"]["ok"])

    def test_cleanup_does_not_stop_or_remove_other_containers(self):
        with patch("pg_qwenvl.qualification._inspect", return_value={"Id": CID, "Config": {"Labels": {}}}), \
             patch("pg_qwenvl.qualification._checked") as invoke:
            self.assertFalse(_cleanup(CID, "managed-name", "our-nonce", True)["ok"])
        invoke.assert_not_called()


if __name__ == "__main__":
    unittest.main()
