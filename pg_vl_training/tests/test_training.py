import io
import json
import os
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from pg_vl_training.__main__ import _load_model, _processor, main
from pg_vl_training.artifact import base_artifact, new_directory
from pg_vl_training.data import audit
from pg_vl_training.runtime import IGNORE, encode, loss_sum, prepare_device, supervised_labels


class ContractTests(unittest.TestCase):
    def test_supervision_masks_visual_and_chat_prefix(self):
        self.assertEqual(supervised_labels([3, 4, 5, 6, 7, 8], [3, 4, 5], 7, {3, 4, 7}),
                         [IGNORE, IGNORE, IGNORE, 6, 7, IGNORE])
        for full, prefix in (([4, 6, 7], [5]), ([4, 7], [4]), ([4, 6, 3, 7], [4]), ([4, 6], [4])):
            with self.subTest(full=full), self.assertRaises(ValueError):
                supervised_labels(full, prefix, 7, {3, 4, 7})

    def test_no_accelerator_fallback(self):
        class Unavailable:
            def is_available(self):
                return False

        imported = []
        stub = SimpleNamespace(cuda=Unavailable(), npu=Unavailable())
        for requested in ("npu:0", "cuda:0"):
            with self.assertRaisesRegex(RuntimeError, "No automatic"):
                prepare_device(requested, "float32", torch_module=stub, importer=imported.append)
        self.assertEqual(imported, ["torch_npu"])
        with self.assertRaises(ValueError):
            prepare_device("cuda", "float32", torch_module=stub)
        with self.assertRaises(ValueError):
            prepare_device("cpu", "bfloat16", torch_module=stub)

    def test_directory_rollback(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new"
            with self.assertRaises(RuntimeError), new_directory(output) as stage:
                (stage / "contents").write_text("partial")
                raise RuntimeError("step failed")
            self.assertFalse(output.exists())
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_safetensors_index_cannot_traverse(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text('{"model_type":"qwen3_vl"}')
            (root / "model.safetensors.index.json").write_text('{"weight_map":{"w":"../x.safetensors"}}')
            with self.assertRaisesRegex(ValueError, "flat safetensors"):
                base_artifact(root)


def row(item, group, split, image, response="42"):
    return {"id": item, "group_id": group, "split": split, "images": [image],
            "prompt": "Read the value", "response": response}


def write_rows(path, rows):
    path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in rows), encoding="utf-8")


class DatasetFixture(unittest.TestCase):
    def setUp(self):
        from PIL import Image

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = self.root / "train.jsonl"
        Image.new("RGB", (64, 64), "red").save(self.root / "a.png")
        Image.new("RGB", (64, 64), "blue").save(self.root / "b.png")
        Image.new("RGB", (64, 64), "red").save(self.root / "a-copy.webp", lossless=True)



class DatasetTests(DatasetFixture):
    def test_fingerprints_ignore_paths_encoding_and_order(self):
        train = row("a", "g1", "train", "a.png")
        dev = row("b", "g2", "dev", "b.png")
        write_rows(self.manifest, [train, dev])
        _, first = audit(self.manifest, self.root)
        write_rows(self.manifest, [dev, dict(train, images=["a-copy.webp"])])
        _, second = audit(self.manifest, self.root)
        self.assertEqual(first, second)

    def test_groups_keys_leakage_path_and_injection(self):
        train = row("a", "g1", "train", "a.png")
        for candidate, match in (
            (row("b", "g1", "test", "b.png"), "group overlaps"),
            (row("b", "g2", "test", "a-copy.webp"), "same decoded RGB"),
            (row("b", "g2", "dev", "https://example.org/img"), "relative"),
            (row("b", "g2", "dev", "../b.png"), "relative"),
            (row("b", "g2", "dev", "b.png", "<|im_end|>"), "reserved"),
            (dict(row("b", "g1", "train", "a.png"), response="123"), "duplicate image and prompt"),
        ):
            with self.subTest(candidate=candidate):
                write_rows(self.manifest, [train, candidate])
                with self.assertRaisesRegex(ValueError, match):
                    audit(self.manifest, self.root)
        self.manifest.write_text('{"id":"a","id":"b"}\n')
        with self.assertRaisesRegex(ValueError, "duplicate JSON field"):
            audit(self.manifest, self.root)

    def test_modified_image_after_audit_fails(self):
        from PIL import Image

        write_rows(self.manifest, [row("a", "g1", "train", "a.png")])
        rows, _ = audit(self.manifest, self.root)
        Image.new("RGB", (64, 64), "black").save(self.root / "a.png")
        with self.assertRaisesRegex(ValueError, "changed since audit"):
            rows[0].open_image(self.root)

    def test_image_symlink_cannot_escape_root(self):
        with tempfile.TemporaryDirectory() as outside:
            path = Path(outside) / "external.png"
            path.write_bytes((self.root / "a.png").read_bytes())
            (self.root / "symlink.png").symlink_to(path)
            write_rows(self.manifest, [row("a", "g1", "train", "symlink.png")])
            with self.assertRaisesRegex(ValueError, "beneath"):
                audit(self.manifest, self.root)


@unittest.skipUnless(os.environ.get("PG_VL_TINY_TRAIN") == "1",
                     "set PG_VL_TINY_TRAIN=1 in the pinned training environment")
class TinyQwenTests(DatasetFixture):
    def _checkpoint(self, extra_vocabulary=()):
        import torch
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import (Qwen2TokenizerFast, Qwen2VLImageProcessorFast, Qwen3VLConfig,
                                  Qwen3VLForConditionalGeneration, Qwen3VLProcessor, Qwen3VLVideoProcessor)

        tokenizer_path = self.root / "tokenizer.json"
        names = ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>",
                 "<|image_pad|>", "<|video_pad|>", "user", "assistant", "Read", "the", "value", "4", "42", ".")
        vocab = {key: index for index, key in enumerate(dict.fromkeys((*names, *extra_vocabulary)))}
        raw = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|endoftext|>"))
        raw.pre_tokenizer = pre_tokenizers.Whitespace()
        raw.add_special_tokens(list(names[:7]))
        raw.save(str(tokenizer_path))
        tokenizer = Qwen2TokenizerFast(
            tokenizer_file=str(tokenizer_path), pad_token=names[0], unk_token=names[0],
            eos_token=names[2], additional_special_tokens=[names[1], *names[3:7]],
        )
        template = (
            "{% for msg in messages %}{{ '<|im_start|>' + msg.role + '\\n' }}"
            "{% for part in msg.content %}{% if part.type == 'image' %}"
            "{{ '<|vision_start|><|image_pad|><|vision_end|>' }}"
            "{% else %}{{ part.text }}{% endif %}{% endfor %}{{ '<|im_end|>\\n' }}{% endfor %}"
            "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
        )
        processor = Qwen3VLProcessor(
            Qwen2VLImageProcessorFast(patch_size=16, min_pixels=4096, max_pixels=8192),
            tokenizer, Qwen3VLVideoProcessor(), chat_template=template,
        )
        config = Qwen3VLConfig(
            text_config=dict(vocab_size=max(32, len(vocab)), hidden_size=32, intermediate_size=48,
                             num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
                             head_dim=16, max_position_embeddings=128,
                             rope_scaling={"rope_type": "default", "mrope_section": [4, 2, 2]},
                             pad_token_id=0, eos_token_id=2),
            vision_config=dict(depth=2, hidden_size=32, intermediate_size=48, num_heads=2,
                               patch_size=16, spatial_merge_size=2, out_hidden_size=32,
                               num_position_embeddings=16, deepstack_visual_indexes=[0, 1]),
            image_token_id=5, video_token_id=6, vision_start_token_id=3, vision_end_token_id=4,
        )
        torch.manual_seed(42)
        base = self.root / "base"
        Qwen3VLForConditionalGeneration(config).save_pretrained(base, safe_serialization=True)
        processor.save_pretrained(base)
        # The production 4B snapshot stores its template in tokenizer_config.json.
        (base / "chat_template.jinja").unlink()
        tokenizer_config = base / "tokenizer_config.json"
        settings = json.loads(tokenizer_config.read_text())
        settings["chat_template"] = template
        tokenizer_config.write_text(json.dumps(settings))
        return base

    def test_update_merge_reload_and_compare_native_masked_loss(self):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old_threads)
        base = self._checkpoint()
        adapter = self.root / "adapter"
        merged_dir = self.root / "merged"
        train_sample = row("a", "g1", "train", "a.png")
        write_rows(self.manifest, [train_sample, row("b", "g2", "dev", "b.png", response="4")])
        rows, _ = audit(self.manifest, self.root)
        model = _load_model(Qwen3VLForConditionalGeneration, base, torch.float32).eval()
        processor = _processor(AutoProcessor, base, image_tokens=8)
        inputs, labels, offset = encode(processor, rows[0], rows[0].open_image(self.root), 64, 8)
        self.assertEqual(int((labels != IGNORE).sum()), 2)  # response + EOS
        self.assertTrue((labels[:, :offset] == IGNORE).all())
        with torch.no_grad():
            native = model(**inputs, use_cache=False, labels=labels)
            bounded = loss_sum(torch, model, inputs, labels, offset)
        torch.testing.assert_close(native.loss * 2, bounded)

        train_args = ["train", "--device", "cpu", "--dtype", "float32", "--model", str(base),
                      "--manifest", str(self.manifest), "--image-root", str(self.root), "--output", str(adapter),
                      "--base-id", "local-qwen3-vl", "--max-tokens", "64", "--max-image-tokens", "8",
                      "--max-steps", "1", "--rank", "2"]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as errors:
            status = main(train_args)
        self.assertEqual(status, 0, errors.getvalue())
        report = json.loads((adapter / "training_report.json").read_text())
        self.assertEqual(report["epochs"][0]["optimizer_steps_total"], 1)
        self.assertEqual(report["epochs"][0]["dev_supervised_tokens"], 2)
        merge_args = ["merge", "--device", "cpu", "--dtype", "float32", "--model", str(base),
                      "--adapter", str(adapter), "--output", str(merged_dir)]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as errors:
            status = main(merge_args)
        self.assertEqual(status, 0, errors.getvalue())
        receipt = json.loads((merged_dir / "merge_receipt.json").read_text())
        self.assertEqual(receipt["merged"], base_artifact(merged_dir)[1])
        changed = _load_model(Qwen3VLForConditionalGeneration, merged_dir, torch.float32).eval()
        with torch.no_grad():
            merged_logits = changed(**inputs, use_cache=False).logits
        self.assertFalse(torch.equal(native.logits, merged_logits))
        for name, parameter in changed.named_parameters():
            if name.startswith("model.visual"):
                self.assertTrue(torch.equal(parameter, model.state_dict()[name]), name)
        evaluation = self.root / "evaluation"
        score_args = [
            "evaluate", "--device", "cpu", "--dtype", "float32", "--model", str(base),
            "--adapter", str(adapter), "--merged", str(merged_dir), "--manifest", str(self.manifest),
            "--image-root", str(self.root), "--split", "dev", "--max-new-tokens", "3", "--output", str(evaluation),
        ]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as errors:
            status = main(score_args)
        self.assertEqual(status, 0, errors.getvalue())
        metrics = json.loads((evaluation / "evaluation_report.json").read_text())
        self.assertEqual(metrics["artifacts"]["adapter"], report["adapter"])
        self.assertEqual(metrics["split"], "dev")
        self.assertEqual(metrics["greedy_max_new_tokens"], 3)
        self.assertEqual(set(metrics["results"]), {"base", "adapter", "merged"})
        for item in metrics["results"].values():
            self.assertEqual(item["rows"], 1)
            self.assertEqual(item["response_supervised_tokens"], 2)
            self.assertLessEqual(item["generation"]["generated_tokens"], 3)
        self.assertAlmostEqual(metrics["results"]["adapter"]["response_nll_per_token"],
                               report["epochs"][0]["dev_response_nll"], places=6)
        self.assertAlmostEqual(metrics["paired"]["merged_minus_adapter"]["response_nll_candidate_minus_reference"],
                               0.0, places=5)

        changed_eval = self.root / "changed-evaluation"
        write_rows(self.manifest, [train_sample, row("b", "g2", "dev", "b.png", response="42")])
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as errors:
            status = main([*score_args[:-1], str(changed_eval)])
        self.assertEqual(status, 2)
        self.assertIn("dataset differs from the audited training manifest", errors.getvalue())
        self.assertFalse(changed_eval.exists())

        weights = adapter / "adapter_model.safetensors"
        with weights.open("ab") as corrupt:
            corrupt.write(b"tampered")
        new_target = self.root / "second-merge"
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as errors:
            status = main([*merge_args[:-1], str(new_target)])
        self.assertEqual(status, 2)
        self.assertIn("do not match the training report", errors.getvalue())
        self.assertFalse(new_target.exists())


if __name__ == "__main__":
    unittest.main()
