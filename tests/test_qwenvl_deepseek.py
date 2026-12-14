import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pg_qwenvl import deepseek as ds


class FlashTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def snapshot(self):
        (self.root / "config.json").write_text('{"model_type":"deepseek_v41"}')
        (self.root / "chat_template.jinja").write_text("test")
        header = b'{"x":{"data_offsets":[0,1],"dtype":"U8","shape":[1]}}'
        for name in ds.SHARDS:
            (self.root / name).write_bytes(len(header).to_bytes(8, "little") + header + b"x")

    def test_original_layout(self):
        self.snapshot()
        report = ds.check_snapshot(self.root)
        self.assertEqual(report["shards"], 48)
        self.assertEqual(report["check"], "layout_only")

    def test_incomplete(self):
        self.snapshot()
        shard = self.root / ds.SHARDS[-1]
        shard.write_bytes(shard.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            ds.check_snapshot(self.root)
        shard.write_bytes(b"version https://git-lfs.github.com/spec/v1")
        with self.assertRaises(ValueError):
            ds.check_snapshot(self.root)
        shard.unlink()
        with self.assertRaisesRegex(ValueError, "missing shard"):
            ds.check_snapshot(self.root)

    def test_foreign_index_or_model(self):
        self.snapshot()
        (self.root / "model.safetensors.index.json").write_text('{"weight_map":{"a":"bad"}}')
        with self.assertRaisesRegex(ValueError, "weight_map"):
            ds.check_snapshot(self.root)
        (self.root / "config.json").write_text('{"model_type":"llava"}')
        with self.assertRaisesRegex(ValueError, "deepseek_v41"):
            ds.check_snapshot(self.root)

    def respond(self, connection, model, reason="stop"):
        response = connection.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = json.dumps({
            "model": model, "choices": [{"finish_reason": reason, "message": {"content": "ok"}}]
        }).encode()

    @patch.dict("os.environ", {"DEEPSEEK_API_KEY": "example"})
    @patch.object(ds.http.client, "HTTPConnection")
    def test_local_image_no_credentials(self, connection):
        image = self.root / "page.png"
        image.write_bytes(b"\x89PNG\r\n\x1a\nfixture")
        self.respond(connection, ds.WEIGHTS)
        self.assertEqual(ds.complete("read", image)["text"], "ok")
        connection.assert_called_once_with("127.0.0.1", 8001, timeout=120)
        method, route, data, headers = connection.return_value.request.call_args.args
        self.assertEqual((method, route), ("POST", "/v1/chat/completions"))
        self.assertNotIn("Authorization", headers)
        payload = json.loads(data)
        self.assertEqual(payload["model"], "deepseek-ai/DeepSeek-V4.1-Flash-1214")
        self.assertEqual(payload["messages"][0]["content"][1]["type"], "image_url")

    @patch.dict("os.environ", {"DEEPSEEK_API_KEY": "example"})
    @patch.object(ds.http.client, "HTTPSConnection")
    def test_hosted(self, connection):
        self.respond(connection, "deepseek-flash")
        ds.complete("read", hosted=True)
        connection.assert_called_once_with("api.deepseek.com", timeout=120)
        data, headers = connection.return_value.request.call_args.args[2:]
        self.assertEqual(json.loads(data)["model"], "deepseek-flash")
        self.assertEqual(headers["Authorization"], "Bearer example")

    @patch.dict("os.environ", {}, clear=True)
    def test_explicit_hosted_key_required(self):
        with self.assertRaisesRegex(ValueError, "DEEPSEEK_API_KEY"):
            ds.complete("read", hosted=True)

    @patch.object(ds.http.client, "HTTPConnection")
    def test_wrong_model_or_incomplete(self, connection):
        for model, reason in [("other", "stop"), (ds.WEIGHTS, "length")]:
            self.respond(connection, model, reason)
            with self.assertRaises(ValueError):
                ds.complete("read")
        connection.return_value.getresponse.return_value.status = 302
        with self.assertRaisesRegex(ValueError, "302"):
            ds.complete("read")

    def test_paired_metrics_and_regressions(self):
        a, b = self.root / "a", self.root / "b"
        rows = [{"id": "1", "passed": True, "elapsed_ms": 10},
                {"id": "2", "passed": False, "elapsed_ms": 20}]
        a.write_text(json.dumps(rows))
        self.assertFalse(ds.compare(a, a)["pareto_improvement"])
        rows[1].update(passed=True, elapsed_ms=10)
        b.write_text(json.dumps(rows[::-1]))
        self.assertTrue(ds.compare(a, b)["pareto_improvement"])
        self.assertEqual(ds.compare(b, a)["regressed_ids"], ["2"])
        rows[1]["elapsed_ms"] = 30
        b.write_text(json.dumps(rows))
        self.assertFalse(ds.compare(a, b)["pareto_improvement"])
        for bad in [rows[:1], rows * 2, [dict(rows[0], elapsed_ms=float("nan"))]]:
            b.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                ds.compare(a, b)
