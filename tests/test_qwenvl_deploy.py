import json
import shlex
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from pg_qwenvl import DEFAULT_MODEL, deploy
from pg_qwenvl.__main__ import main
from pg_qwenvl.deploy import ASCEND_VLLM, BASE_VLLM, IMAGES, MODELS, Profile, probe, verify_checkpoint


class DeployTests(unittest.TestCase):
    def command(self, **kwargs):
        return Profile(**kwargs).docker_argv(
            checkout=Path("/project"), cache=Path("/cache"), name="vl"
        )

    def test_ascend_a2_and_a3_have_distinct_images(self):
        for backend in ("ascend-a2", "ascend-a3"):
            with self.subTest(backend=backend):
                nodes = (2, 3) if backend == "ascend-a3" else None
                cmd = self.command(backend=backend, devices=(2, 3), a3_device_nodes=nodes)
                self.assertIn(IMAGES[backend], cmd)
                self.assertIn("/dev/davinci2", cmd)
                self.assertIn("/dev/davinci3", cmd)
                self.assertIn("ASCEND_RT_VISIBLE_DEVICES=2,3", cmd)
                self.assertIn("/dev/davinci_manager", cmd)
                self.assertIn("127.0.0.1:8000:8000", cmd)
                self.assertNotIn("--gpus", cmd)
                self.assertNotIn("--privileged", cmd)
                self.assertNotIn("--trust-remote-code", cmd)
                shell = cmd[cmd.index("-c") + 1]
                self.assertIn('exec python3 "$@"', shell)
                self.assertIn("ascend-toolkit/set_env.sh", shell)
                self.assertIn("nnal/atb/set_env.sh", shell)
                self.assertEqual(cmd[cmd.index("--tensor-parallel-size") + 1], "2")

    def test_a3_single_worker_still_mounts_dual_die(self):
        cmd = self.command(backend="ascend-a3")
        self.assertIn("/dev/davinci0", cmd)
        self.assertIn("/dev/davinci1", cmd)
        self.assertIn("ASCEND_RT_VISIBLE_DEVICES=0", cmd)
        self.assertEqual(cmd[cmd.index("--tensor-parallel-size") + 1], "1")
        with self.assertRaisesRegex(ValueError, "A3 requires"):
            Profile("ascend-a3", devices=(4,))
        with self.assertRaisesRegex(ValueError, "only available"):
            Profile("cuda", a3_device_nodes=(0, 1))

    def test_cuda_does_not_mount_or_select_ascend_devices(self):
        cmd = self.command(backend="cuda", devices=(7, 1))
        self.assertIn(IMAGES["cuda"], cmd)
        self.assertEqual(cmd[cmd.index("--gpus") + 1], '"device=7,1"')
        self.assertNotIn("--device", cmd)
        self.assertTrue(all("/Ascend/" not in arg for arg in cmd))

    def test_engine_bounds_and_media(self):
        profile = Profile(backend="ascend-a2", images=2, videos=1, video_frames=8)
        cmd = profile.engine_argv()
        limits = json.loads(cmd[cmd.index("--limit-mm-per-prompt") + 1])
        self.assertEqual(limits["image"]["count"], 2)
        self.assertEqual(limits["video"]["num_frames"], 8)
        self.assertEqual(limits["audio"], 0)
        kwargs = json.loads(cmd[cmd.index("--media-io-kwargs") + 1])
        self.assertEqual(kwargs["video"]["num_frames"], 8)
        self.assertIn("--enforce-eager", cmd)
        self.assertNotIn("--enforce-eager", Profile("cuda", graphs=True).engine_argv())

    def test_profile_refuses_invalid_options(self):
        for kwargs in (
            {"devices": (0, 0)},
            {"devices": (0, 1, 2)},
            {"devices": (-1,)},
            {"context": 100_000},
            {"memory_fraction": float("nan")},
            {"images": 5},
            {"videos": 2},
            {"video_frames": 18},
            {"revision": "main"},
            {"checkpoint": Path("/ckpt"), "revision": "a" * 40},
            {"quantization": "ascend"},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    Profile("ascend-a2", **kwargs)
        with self.assertRaises(ValueError):
            Profile("cuda", checkpoint=Path("/ckpt"), quantization="ascend")

    def test_checkpoint_is_readonly_and_keeps_served_name(self):
        cmd = self.command(backend="ascend-a2", checkpoint=Path("/ckpt"), quantization="ascend")
        self.assertIn("/ckpt:/opt/pg/checkpoint:ro", cmd)
        self.assertEqual(cmd[cmd.index("--served-model-name") + 1], DEFAULT_MODEL)
        self.assertEqual(cmd[cmd.index("--quantization") + 1], "ascend")

    def test_dry_run_builds_without_probing(self):
        with patch("pg_qwenvl.__main__.verify_host") as verify:
            with redirect_stdout(StringIO()) as buf:
                self.assertEqual(main(["serve", "--backend", "cuda", "--dry-run"]), 0)
        verify.assert_not_called()
        self.assertEqual(shlex.split(buf.getvalue())[:2], ["docker", "run"])

    def test_preflight_plan_has_no_port_or_model_server(self):
        cmd = Profile("cuda").docker_argv(
            checkout=Path("/project"), cache=Path("/cache"), name="vl", offline=True, preflight_only=True
        )
        self.assertNotIn("-p", cmd)
        self.assertNotIn("serve", cmd)
        self.assertIn("HF_HUB_OFFLINE=1", cmd)
        self.assertNotIn("HF_TOKEN", cmd)

    def test_model_revision_applies_to_tokenizer(self):
        cmd = Profile("cuda", revision="a" * 40).engine_argv()
        for switch in ("--revision", "--tokenizer-revision"):
            self.assertEqual(cmd[cmd.index(switch) + 1], "a" * 40)

    def test_checkpoint_checks_architecture_size_and_weights(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            (path / "config.json").write_text(
                '{"model_type":"qwen3_vl","text_config":{"hidden_size":2560}}', encoding="utf-8"
            )
            with self.assertRaisesRegex(RuntimeError, "preprocessor"):
                verify_checkpoint(path)
            (path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "tokenizer"):
                verify_checkpoint(path)
            (path / "tokenizer.json").write_text("{}", encoding="utf-8")
            (path / "adapter_model.safetensors").write_bytes(b"adapter")
            with self.assertRaisesRegex(RuntimeError, "safetensors"):
                verify_checkpoint(path)
            (path / "model.safetensors").write_bytes(b"weight")
            verify_checkpoint(path)
            with self.assertRaisesRegex(RuntimeError, "hidden size"):
                verify_checkpoint(path, MODELS[1])
            (path / "config.json").write_text('{"model_type":"qwen-vl"}', encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "model_type"):
                verify_checkpoint(path)

    def test_checkpoint_rejects_escaping_links_and_missing_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model"
            path.mkdir()
            (path / "config.json").write_text(
                '{"model_type":"qwen3_vl","text_config":{"hidden_size":2560}}', encoding="utf-8"
            )
            (path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
            (path / "tokenizer.json").write_text("{}", encoding="utf-8")
            target = Path(tmp) / "weights.safetensors"
            target.write_bytes(b"weight")
            shard = path / "weights.safetensors"
            shard.symlink_to(target)
            with self.assertRaisesRegex(RuntimeError, "materialize"):
                verify_checkpoint(path)
            shard.unlink()
            (path / "model.safetensors.index.json").write_text(
                '{"weight_map":{"model.w":"weights.safetensors"}}', encoding="utf-8"
            )
            with self.assertRaisesRegex(RuntimeError, "missing shard"):
                verify_checkpoint(path)
            shard.write_bytes(b"weight")
            verify_checkpoint(path)


class ProbeTests(unittest.TestCase):
    def fake_modules(self, device_type="npu", available=True):
        target = SimpleNamespace(
            is_available=Mock(return_value=available),
            device_count=Mock(return_value=2),
            get_device_name=Mock(return_value="Test accelerator"),
            synchronize=Mock(),
        )
        result = MagicMock()
        result.device.type = device_type
        result.__getitem__ = lambda self, key: SimpleNamespace(item=lambda: 2)
        values = MagicMock()
        values.__matmul__ = lambda self, rhs: result
        torch = SimpleNamespace(
            cuda=target,
            npu=target,
            bfloat16="bf16",
            ones=Mock(return_value=values),
            __version__="2.test",
            version=SimpleNamespace(cuda="13.test"),
        )
        return torch, {
            "torch": torch, "torch_npu": object(),
            "vllm.platforms": SimpleNamespace(current_platform=SimpleNamespace(device_type=device_type)),
        }

    def test_probes_selected_accelerator_bf16(self):
        for backend, kind in (("ascend-a3", "npu"), ("cuda", "cuda")):
            torch, modules = self.fake_modules(kind)
            versions = {"vllm": BASE_VLLM, "vllm-ascend": ASCEND_VLLM, "torch-npu": "2.test"}
            with patch.object(deploy.importlib, "import_module", side_effect=modules.__getitem__):
                with patch.object(deploy.importlib.metadata, "version", side_effect=versions.__getitem__):
                    details = probe(backend, 2)
            self.assertEqual(details["devices"][1]["device"], f"{kind}:1")
            self.assertEqual([call.kwargs["device"] for call in torch.ones.call_args_list],
                             [f"{kind}:0", f"{kind}:1"])

    def test_refuses_wrong_engine_platform(self):
        _, modules = self.fake_modules("cpu")
        with patch.object(deploy.importlib, "import_module", side_effect=modules.__getitem__):
            with patch.object(deploy.importlib.metadata, "version", return_value=BASE_VLLM):
                with self.assertRaisesRegex(RuntimeError, "expected cuda"):
                    probe("cuda", 1)

    def test_refuses_missing_device_and_bad_versions(self):
        _, modules = self.fake_modules("cuda", available=False)
        with patch.object(deploy.importlib, "import_module", side_effect=modules.__getitem__):
            with patch.object(deploy.importlib.metadata, "version", return_value=BASE_VLLM):
                with self.assertRaisesRegex(RuntimeError, "available cuda"):
                    probe("cuda", 1)
            with patch.object(deploy.importlib.metadata, "version", return_value="0.18.0"):
                with self.assertRaisesRegex(RuntimeError, "expected vLLM"):
                    probe("cuda", 1)


if __name__ == "__main__":
    unittest.main()
