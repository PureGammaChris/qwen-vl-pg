"""Backend checks and token-level response supervision."""

import importlib
import re

IGNORE = -100
NPU = re.compile(r"npu:(0|[1-9][0-9]{0,3})\Z")
CUDA = re.compile(r"cuda:(0|[1-9][0-9]{0,3})\Z")
TARGET = re.compile(r"model\.language_model\.layers\.[0-9]+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\Z")


def prepare_device(request, dtype, *, torch_module=None, importer=importlib.import_module):
    torch = torch_module if torch_module is not None else importer("torch")
    if request == "cpu":
        if dtype != "float32":
            raise ValueError("CPU contract requires float32")
        return torch, torch.device("cpu"), torch.float32

    match = NPU.fullmatch(request) or CUDA.fullmatch(request)
    if not match:
        raise ValueError("--device must be cpu, npu:N, or cuda:N")
    index = int(match.group(1))
    backend = "npu" if request.startswith("npu:") else "cuda"
    if backend == "npu":
        try:
            importer("torch_npu")
        except (ImportError, OSError, RuntimeError) as error:
            raise RuntimeError("torch_npu initialization failed. Check CANN, driver, and PyTorch pairing.") from error
    ops = getattr(torch, backend)
    if not ops.is_available() or index >= ops.device_count():
        raise RuntimeError(f"{request} unavailable. No automatic CPU or accelerator fallback.")
    ops.set_device(index)
    device = torch.device(request)
    scalar_type = getattr(torch, dtype)
    # Availability alone does not verify ACL initialization or dtype execution.
    probe = torch.ones((2, 2), device=device, dtype=scalar_type)
    result = (probe @ probe).sum().item()
    if probe.device != device or result != 8.0:
        raise RuntimeError(f"{request} failed the {dtype} matrix multiplication probe")
    return torch, device, scalar_type


def supervised_labels(full_ids, prefix_ids, eos_id, special_ids):
    if len(prefix_ids) < 1 or full_ids[:len(prefix_ids)] != prefix_ids:
        raise ValueError("encoded prompt is not an exact prefix of the full conversation")
    suffix = full_ids[len(prefix_ids):]
    if eos_id not in suffix:
        raise ValueError("assistant response has no expected end-of-turn token")
    end = suffix.index(eos_id)
    if end == 0:
        raise ValueError("assistant response has zero tokens")
    if any(token in special_ids for token in suffix[:end]) or any(
        token in special_ids for token in suffix[end + 1:]
    ):
        raise ValueError("assistant span contains an unexpected template control token")
    return [IGNORE] * len(prefix_ids) + suffix[:end + 1] + [IGNORE] * (len(suffix) - end - 1)


def encode(processor, row, image, max_tokens, max_image_tokens):
    user = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": row.prompt}]}]
    assistant = {"role": "assistant", "content": [{"type": "text", "text": row.response}]}
    prefix = processor.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
    full = processor.apply_chat_template([*user, assistant], tokenize=False, add_generation_prompt=False)
    image_marker = processor.image_token
    if prefix.count(image_marker) != 1 or full != prefix + row.response + "<|im_end|>\n":
        raise ValueError("unexpected Qwen3-VL chat template or vision placeholder layout")
    # Qwen3VLProcessor v4.57.6 repeats image_token by grid/(merge_size²). Rebuild
    # the prefix this way and compare token IDs, avoiding a second image encode.
    encoded = processor(text=[full], images=[image], add_special_tokens=False, return_tensors="pt")
    if encoded["image_grid_thw"].shape != (1, 3) or "pixel_values" not in encoded:
        raise ValueError("expected one image tensor and one image grid")
    image_count = int(encoded["image_grid_thw"][0].prod().item()) // (processor.image_processor.merge_size ** 2)
    if not 1 <= image_count <= max_image_tokens:
        raise ValueError("expanded image-token count exceeds --max-image-tokens")
    full_ids = encoded["input_ids"][0].tolist()
    if len(full_ids) > max_tokens:
        raise ValueError("expanded sequence exceeds --max-tokens; no silent truncation")
    prefix_ids = processor.tokenizer(prefix.replace(image_marker, image_marker * image_count),
                                     add_special_tokens=False)["input_ids"]
    if full_ids.count(processor.image_token_id) != image_count:
        raise ValueError("image grid does not match the expanded visual token count")
    eos = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    if eos != processor.tokenizer.eos_token_id:
        raise ValueError("unexpected Qwen3-VL end-of-turn token")
    labels = supervised_labels(full_ids, prefix_ids, eos, set(processor.tokenizer.all_special_ids))
    return encoded, encoded["input_ids"].new_tensor([labels]), len(prefix_ids)


def loss_sum(torch, model, encoded, labels, prefix_length):
    """Score only response logits with the exact one-token causal shift."""
    keep = labels.shape[1] - prefix_length + 1
    scored = model(**encoded, use_cache=False, logits_to_keep=keep).logits
    if scored.shape[:2] != (1, keep):
        raise RuntimeError("model did not honor its tail-logit contract")
    return torch.nn.functional.cross_entropy(
        scored[:, :-1, :].float().flatten(0, 1),
        labels[:, prefix_length:].flatten(),
        ignore_index=IGNORE,
        reduction="sum",
    )


def attach_adapter(model, peft, torch, rank, alpha):
    layers = model.config.text_config.num_hidden_layers
    targets = [name for name, module in model.named_modules()
               if TARGET.fullmatch(name) and isinstance(module, torch.nn.Linear)]
    if len(targets) != layers * 4 or not targets:
        raise ValueError("Qwen3-VL text-attention module layout does not match the adapter contract")
    wrapped = peft.get_peft_model(model, peft.LoraConfig(
        r=rank, lora_alpha=alpha, lora_dropout=0.0, bias="none",
        task_type="CAUSAL_LM", target_modules=targets,
    ))
    parameters = []
    for name, parameter in wrapped.named_parameters():
        if parameter.requires_grad:
            if ".model.language_model.layers." not in name or ".self_attn." not in name or ".lora_" not in name:
                raise RuntimeError(f"unexpected trainable parameter {name}")
            parameters.append(parameter)
    if len(parameters) != layers * 4 * 2:
        raise RuntimeError("LoRA did not attach exactly two tensors per target projection")
    return wrapped, parameters, targets


def runtime_versions():
    from importlib.metadata import PackageNotFoundError, version

    result = {}
    for package in ("torch", "torchvision", "torch-npu", "transformers", "peft", "accelerate", "pillow"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            continue
    return result
