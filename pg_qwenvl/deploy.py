"""Build and validate vLLM launcher plans for two independent accelerator stacks."""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from . import DEFAULT_MODEL
from .client import MAX_IMAGES, MAX_VIDEOS

IMAGES = {
    "ascend-a2": "quay.io/ascend/vllm-ascend:v0.30.0.post2",
    "ascend-a3": "quay.io/ascend/vllm-ascend:v0.30.0.post2-a3",
    "cuda": "vllm/vllm-openai:v0.30.0",
}
MODELS = (DEFAULT_MODEL, "Qwen/Qwen3-VL-8B-Instruct")
HIDDEN_SIZES = dict(zip(MODELS, (2560, 4096)))
BASE_VLLM = "0.30.0"
ASCEND_VLLM = "0.30.0.post2"
ASCEND_DEVICES = ("/dev/davinci_manager", "/dev/devmm_svm", "/dev/hisi_hdc")
ASCEND_MOUNTS = (
    "/usr/local/dcmi",
    "/usr/local/bin/npu-smi",
    "/usr/local/Ascend/driver/lib64",
    "/usr/local/Ascend/driver/version.info",
    "/etc/ascend_install.info",
)
CONTAINER_CODE = "/opt/pg/qwen-vl-pg"
CONTAINER_CHECKPOINT = "/opt/pg/checkpoint"
MAX_VIDEO_FRAMES = 16


@dataclass(frozen=True)
class Profile:
    backend: str
    model: str = DEFAULT_MODEL
    revision: str | None = None
    checkpoint: Path | None = None
    quantization: str | None = None
    devices: tuple[int, ...] = (0,)
    a3_device_nodes: tuple[int, ...] | None = None
    context: int = 8192
    max_seqs: int = 4
    images: int = 4
    videos: int = 1
    video_frames: int = 12
    memory_fraction: float = 0.82
    graphs: bool = False

    def __post_init__(self):
        if self.backend not in IMAGES:
            raise ValueError("unknown hardware backend")
        if self.model not in MODELS:
            raise ValueError(f"choose one of: {', '.join(MODELS)}")
        if self.revision is not None and not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError("revision must be an immutable 40-character Git SHA")
        if self.checkpoint is not None and self.revision:
            raise ValueError("a local checkpoint and a remote revision are mutually exclusive")
        if self.quantization is not None and not (
            self.quantization == "ascend" and self.backend.startswith("ascend-")
            and self.checkpoint is not None and self.model == DEFAULT_MODEL
        ):
            raise ValueError("Ascend quantization requires a local 4B checkpoint on Ascend")
        if (
            len(self.devices) not in {1, 2, 4}
            or len(set(self.devices)) != len(self.devices)
            or any(type(device) is not int or device < 0 for device in self.devices)
        ):
            raise ValueError("select 1, 2 or 4 distinct nonnegative device IDs")
        if self.backend == "ascend-a3":
            nodes = self.mounted_devices
            if (
                len(nodes) not in {2, 4} or len(set(nodes)) != len(nodes)
                or any(type(node) is not int or node < 0 for node in nodes)
                or not set(self.devices).issubset(nodes)
            ):
                raise ValueError("A3 requires 2 or 4 mount nodes including every selected device")
        elif self.a3_device_nodes is not None:
            raise ValueError("A3 device nodes are only available on the Ascend A3 profile")
        if not 1024 <= self.context <= 32_768 or not 1 <= self.max_seqs <= 32:
            raise ValueError("context must be 1024–32768 and max-seqs must be 1–32")
        if not 0 <= self.images <= MAX_IMAGES or not 0 <= self.videos <= MAX_VIDEOS:
            raise ValueError("media count exceeds supported bounds")
        if not 2 <= self.video_frames <= MAX_VIDEO_FRAMES:
            raise ValueError(f"video-frames must be 2–{MAX_VIDEO_FRAMES}")
        if not 0.25 <= self.memory_fraction <= 0.95:
            raise ValueError("memory-fraction must be 0.25–0.95")

    @property
    def is_ascend(self) -> bool:
        return self.backend.startswith("ascend-")

    @property
    def mounted_devices(self) -> tuple[int, ...]:
        if self.backend == "ascend-a3":
            return (0, 1) if self.a3_device_nodes is None else self.a3_device_nodes
        return self.devices

    def engine_argv(self, *, container: bool = False) -> list[str]:
        model_source = self.model
        if self.checkpoint is not None:
            model_source = CONTAINER_CHECKPOINT if container else str(self.checkpoint.resolve())
        options = {
            "image": {"count": self.images, "width": 448, "height": 448},
            "video": {"count": self.videos, "num_frames": self.video_frames, "width": 336, "height": 336},
            "audio": 0,
        }
        command = [
            "vllm", "serve", model_source,
            "--served-model-name", self.model,
            "--host", "0.0.0.0" if container else "127.0.0.1",
            "--port", "8000",
            "--dtype", "bfloat16",
            "--load-format", "safetensors",
            "--tensor-parallel-size", str(len(self.devices)),
            "--max-model-len", str(self.context),
            "--max-num-seqs", str(self.max_seqs),
            "--gpu-memory-utilization", str(self.memory_fraction),
            "--limit-mm-per-prompt", json.dumps(options, separators=(",", ":")),
            "--media-io-kwargs",
            json.dumps({"video": {"num_frames": self.video_frames}}, separators=(",", ":")),
            # Reserved DNS TLD. Inline data URLs still work; the client never supplies remote URLs.
            "--allowed-media-domains", "offline.invalid",
        ]
        if not self.graphs:
            command.append("--enforce-eager")
        if self.revision:
            command += ["--revision", self.revision, "--tokenizer-revision", self.revision]
        if self.quantization:
            command += ["--quantization", self.quantization]
        return command

    def docker_argv(
        self,
        *,
        checkout: Path,
        cache: Path,
        name: str,
        port: int = 8000,
        image: str | None = None,
        offline: bool = False,
        preflight_only: bool = False,
        qualification_id: str | None = None,
    ) -> list[str]:
        if not 1 <= port <= 65535:
            raise ValueError("port must be between 1 and 65535")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", name):
            raise ValueError("invalid container name")
        if image is not None and (not image or image.startswith("-") or any(c.isspace() for c in image)):
            raise ValueError("invalid container image")
        if qualification_id is not None:
            if preflight_only or not re.fullmatch(r"[a-f0-9]{32}", qualification_id):
                raise ValueError("invalid managed qualification container")
            argv = [
                "docker", "create", "--label", f"org.puregammachris.qwenvl.qualification={qualification_id}",
            ]
        else:
            argv = ["docker", "run", "--rm"]
        argv += ["--init", "--name", name, "--shm-size", "2g"]
        if not preflight_only:
            binding = "127.0.0.1::8000" if qualification_id else f"127.0.0.1:{port}:8000"
            argv += ["-p", binding]
        argv += [
            "-v", _mount(checkout / "pg_qwenvl", CONTAINER_CODE + "/pg_qwenvl", readonly=True),
            "-v", _mount(cache, "/root/.cache"),
            "--workdir", CONTAINER_CODE, "--entrypoint", "bash" if self.is_ascend else "python3",
            "-e", "VLLM_API_KEY",
            "-e", "VLLM_MEDIA_URL_ALLOW_REDIRECTS=0",
            "-e", "VLLM_WORKER_MULTIPROC_METHOD=spawn",
            "-e", "PYTHONDONTWRITEBYTECODE=1",
        ]
        if offline:
            argv += ["-e", "HF_HUB_OFFLINE=1"]
        else:
            argv += ["-e", "HF_TOKEN"]
        if self.checkpoint is not None:
            argv += ["-v", _mount(self.checkpoint, CONTAINER_CHECKPOINT, readonly=True)]
        ids = ",".join(map(str, self.devices))
        if self.is_ascend:
            for path in (*[f"/dev/davinci{index}" for index in self.mounted_devices], *ASCEND_DEVICES):
                argv += ["--device", path]
            for path in ASCEND_MOUNTS:
                argv += ["-v", _mount(Path(path), path, readonly=True)]
            argv += ["-e", f"ASCEND_RT_VISIBLE_DEVICES={ids}"]
        else:
            argv += ["--gpus", f'"device={ids}"']
        # Permit pass-through of the image entrypoint only through our own process.
        argv.append(image or IMAGES[self.backend])
        if self.is_ascend:
            argv += [
                "-c",
                'source /usr/local/Ascend/ascend-toolkit/set_env.sh && '
                'source /usr/local/Ascend/nnal/atb/set_env.sh && exec python3 "$@"',
                "pg-qwenvl-entrypoint",
            ]
        argv += ["-m", "pg_qwenvl", "_inside", "--backend", self.backend]
        argv += ["--device-count", str(len(self.devices))]
        if self.checkpoint is not None:
            argv += ["--checkpoint", CONTAINER_CHECKPOINT, "--model", self.model]
        if not preflight_only:
            argv += ["--", *self.engine_argv(container=True)]
        return argv


def _mount(source: Path, destination: str, *, readonly: bool = False) -> str:
    resolved = str(source.resolve())
    if ":" in resolved or "\n" in resolved:
        raise ValueError("mount paths must not contain colons or line breaks")
    return f"{resolved}:{destination}" + (":ro" if readonly else "")


def verify_host(profile: Profile) -> None:
    if sys.platform != "linux":
        raise RuntimeError("the accelerator container launcher requires a Linux host")
    if shutil.which("docker") is None:
        raise RuntimeError("Docker CLI was not found")
    if profile.is_ascend:
        paths = (*[f"/dev/davinci{index}" for index in profile.mounted_devices], *ASCEND_DEVICES, *ASCEND_MOUNTS)
        missing = [path for path in paths if not Path(path).exists()]
        if missing:
            raise RuntimeError("Ascend host driver files/devices missing: " + ", ".join(missing))
    if profile.checkpoint is not None:
        verify_checkpoint(profile.checkpoint, profile.model)


def _load_checkpoint_json(path: Path) -> dict:
    maximum = 8 * 1024 * 1024
    try:
        with path.open("rb") as stream:
            raw = stream.read(maximum + 1)
        if len(raw) > maximum:
            raise ValueError("oversized JSON")
        parsed = json.loads(raw)
    except (OSError, ValueError) as error:
        raise RuntimeError(f"local checkpoint lacks a readable {path.name}") from error
    if not isinstance(parsed, dict):
        raise RuntimeError(f"local checkpoint {path.name} must contain an object")
    return parsed


def verify_checkpoint(path: Path, model: str = DEFAULT_MODEL) -> None:
    root = path.resolve()
    if not root.is_dir():
        raise RuntimeError("local checkpoint directory is missing")
    for entry in root.rglob("*"):
        if entry.is_symlink():
            try:
                valid = not entry.readlink().is_absolute() and entry.resolve(strict=True).is_relative_to(root)
            except (OSError, RuntimeError):
                valid = False
            if not valid:
                raise RuntimeError(f"materialize local checkpoint before mounting it: {entry.relative_to(root)}")
    config = _load_checkpoint_json(root / "config.json")
    if config.get("model_type") != "qwen3_vl":
        raise RuntimeError("local checkpoint must use dense model_type=qwen3_vl")
    text = config.get("text_config")
    if not isinstance(text, dict) or text.get("hidden_size") != HIDDEN_SIZES.get(model):
        raise RuntimeError(f"local checkpoint hidden size does not match {model}")
    _load_checkpoint_json(root / "preprocessor_config.json")

    def file_present(filename: str) -> bool:
        candidate = root / filename
        return candidate.is_file() and candidate.stat().st_size > 0

    if not (file_present("tokenizer.json") or (file_present("vocab.json") and file_present("merges.txt"))):
        raise RuntimeError("local checkpoint lacks tokenizer files")

    index = root / "model.safetensors.index.json"
    weights = [p for p in root.glob("*.safetensors") if p.name != "adapter_model.safetensors"]
    if index.is_file():
        mapping = _load_checkpoint_json(index).get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise RuntimeError("local safetensors index lacks a populated weight_map")
        for shard in mapping.values():
            if (
                not isinstance(shard, str) or Path(shard).name != shard
                or not shard.endswith(".safetensors") or shard == "adapter_model.safetensors"
                or not file_present(shard)
            ):
                raise RuntimeError("local checkpoint safetensors index references an invalid or missing shard")
    elif not any(file_present(weight.name) for weight in weights):
        raise RuntimeError("local checkpoint needs merged .safetensors weights")


def probe(
    backend: str, device_count: int, checkpoint: Path | None = None, model: str = DEFAULT_MODEL
) -> dict:
    if backend not in IMAGES or not 1 <= device_count <= 4:
        raise ValueError("invalid preflight backend or device count")
    is_ascend = backend.startswith("ascend-")
    expected = "npu" if is_ascend else "cuda"
    try:
        torch = importlib.import_module("torch")
        if is_ascend:
            importlib.import_module("torch_npu")
            version = importlib.metadata.version("vllm-ascend")
            if version.split("+", 1)[0] != ASCEND_VLLM:
                raise RuntimeError(f"expected vllm-ascend {ASCEND_VLLM}, found {version}")
        vllm_version = importlib.metadata.version("vllm")
        # Upstream builds can carry local suffixes such as +cu129.
        if vllm_version.split("+", 1)[0] != BASE_VLLM:
            raise RuntimeError(f"expected vLLM {BASE_VLLM}, found {vllm_version}")
        # This checks the platform selected by vLLM as well as raw PyTorch visibility.
        platform = importlib.import_module("vllm.platforms").current_platform
        if getattr(platform, "device_type", None) != expected:
            raise RuntimeError(f"vLLM selected {getattr(platform, 'device_type', None)!r}, expected {expected}")
        ns = getattr(torch, expected)
        if not ns.is_available() or ns.device_count() < device_count:
            raise RuntimeError(f"fewer than {device_count} available {expected} devices")
        devices = []
        for index in range(device_count):
            device = f"{expected}:{index}"
            values = torch.ones((2, 2), dtype=torch.bfloat16, device=device)
            result = values @ values
            ns.synchronize(index)
            # Running a BF16 matmul detects missing device kernels and mismatched libraries.
            if result.device.type != expected or result[0, 0].item() != 2:
                raise RuntimeError(f"invalid accelerator probe result on {device}")
            devices.append({"device": device, "name": ns.get_device_name(index)})
    except (ImportError, AttributeError, OSError) as error:
        raise RuntimeError(f"{backend} runtime is unavailable or misconfigured: {error}") from error
    if checkpoint is not None:
        verify_checkpoint(checkpoint, model)
    metrics = {"backend": backend, "vllm": vllm_version, "torch": str(torch.__version__), "devices": devices}
    if is_ascend:
        metrics.update({"vllm_ascend": version, "torch_npu": importlib.metadata.version("torch-npu")})
    else:
        metrics["cuda"] = torch.version.cuda
    return metrics


def run_container(command: list[str]) -> int:
    return subprocess.call(command, env=os.environ.copy())
