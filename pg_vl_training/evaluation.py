"""Paired metrics for a fixed held-out Qwen3-VL SFT split."""

from dataclasses import dataclass
import hashlib
import json
import math
import unicodedata

from .data import _parse
from .runtime import loss_sum


def _nfc(text):
    return unicodedata.normalize("NFC", text).strip()


def edit_distance(source, target):
    """Exact Unicode-code-point Levenshtein distance via a bit-vector DP."""
    if not source or not target:
        return max(len(source), len(target))
    if len(target) > len(source):
        source, target = target, source
    code_masks = {}
    for position, char in enumerate(target):
        code_masks[char] = code_masks.get(char, 0) | (1 << position)
    highest = 1 << (len(target) - 1)
    positive, negative = ~0, 0
    distance = len(target)
    for char in source:
        equal = code_masks.get(char, 0)
        vertical = equal | negative
        horizontal = (((equal & positive) + positive) ^ positive) | equal
        positive_horizontal = negative | ~(horizontal | positive)
        negative_horizontal = positive & horizontal
        distance += int(bool(positive_horizontal & highest))
        distance -= int(bool(negative_horizontal & highest))
        positive_horizontal = (positive_horizontal << 1) | 1
        negative_horizontal <<= 1
        positive = negative_horizontal | ~(vertical | positive_horizontal)
        negative = positive_horizontal & vertical
    return distance


def _json_object(text):
    try:
        value = _parse(text)
        if not isinstance(value, dict):
            return None
        # Reject Python's lenient parsing of NaN/Infinity, including nested values.
        _canonical(value)
        return value
    except (ValueError, RecursionError):
        return None


def _canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


@dataclass(frozen=True)
class OutputMetrics:
    exact: bool
    char_errors: int
    ref_chars: int
    json_row: bool
    json_valid: bool
    json_exact: bool
    json_ref_fields: int
    json_correct_fields: int
    json_unexpected_fields: int
    generated_tokens: int
    hit_token_limit: bool


def score_output(reference, output, generated_tokens, hit_token_limit):
    reference, output = _nfc(reference), _nfc(output)
    gold, prediction = _json_object(reference), _json_object(output)
    correct = unexpected = 0
    if gold is not None and prediction is not None:
        correct = sum(_canonical(gold[key]) == _canonical(prediction[key]) for key in gold.keys() & prediction.keys())
        unexpected = len(prediction.keys() - gold.keys())
    return OutputMetrics(
        output == reference, edit_distance(output, reference), len(reference),
        gold is not None, gold is not None and prediction is not None,
        gold is not None and prediction is not None and _canonical(gold) == _canonical(prediction),
        len(gold) if gold is not None else 0, correct, unexpected, generated_tokens, hit_token_limit,
    )


@dataclass(frozen=True)
class Observation:
    id: str
    group_id: str
    supervised_tokens: int
    loss: float
    output: OutputMetrics | None


def score_model(torch, model, rows, sample, processor, max_new_tokens, max_tokens):
    model.eval()
    observations = []
    with torch.no_grad():
        for row in rows:
            inputs, labels, offset, count = sample(row)
            result = float(loss_sum(torch, model, inputs, labels, offset).item())
            if not math.isfinite(result):
                raise ValueError(f"nonfinite held-out loss for row {row.id}")
            prediction = None
            if max_new_tokens is not None:
                prediction = _generate(model, inputs, offset, processor, row.response,
                                       min(max_new_tokens, max_tokens - offset))
            observations.append(Observation(row.id, row.group_id, count, result, prediction))
    return observations


def _generate(model, inputs, offset, processor, reference, budget):
    from transformers import GenerationConfig

    # input_ids and mask are cut before the first supervised token. Media
    # tensors are the same as when rendering the user-only prompt.
    generated = model.generate(
        input_ids=inputs["input_ids"][:, :offset],
        attention_mask=inputs["attention_mask"][:, :offset],
        pixel_values=inputs["pixel_values"],
        image_grid_thw=inputs["image_grid_thw"],
        generation_config=GenerationConfig(
            do_sample=False, num_beams=1, max_new_tokens=budget, use_cache=True,
            eos_token_id=processor.tokenizer.eos_token_id,
            pad_token_id=processor.tokenizer.pad_token_id,
        ),
    )
    tokens = generated[0, offset:].tolist()
    output = processor.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    hit_limit = len(tokens) >= budget and tokens[-1] != processor.tokenizer.eos_token_id
    return score_output(reference, output, len(tokens), hit_limit)


def subset_digest(rows):
    digest = hashlib.sha256(b"pg-vl-fixed-holdout-v1\n")
    for row in sorted(rows, key=lambda item: item.id):
        digest.update(row.fingerprint_bytes() + b"\n")
    return digest.hexdigest()


def summarize(observations):
    supervised = sum(item.supervised_tokens for item in observations)
    outputs = [item.output for item in observations if item.output is not None]
    result = {
        "rows": len(observations),
        "groups": len({item.group_id for item in observations}),
        "response_supervised_tokens": supervised,
        "response_nll_per_token": math.fsum(item.loss for item in observations) / supervised,
        "generation": None,
    }
    if outputs:
        exact = sum(item.exact for item in outputs)
        errors = sum(item.char_errors for item in outputs)
        reference_chars = sum(item.ref_chars for item in outputs)
        json_rows = sum(item.json_row for item in outputs)
        fields = sum(item.json_ref_fields for item in outputs)
        correct = sum(item.json_correct_fields for item in outputs)
        result["generation"] = {
            "text_exact_rows": exact,
            "text_exact_rate": exact / len(outputs),
            "character_errors": errors,
            "reference_characters": reference_chars,
            "character_error_rate": errors / reference_chars,
            "stopped_by_token_budget_rows": sum(item.hit_token_limit for item in outputs),
            "generated_tokens": sum(item.generated_tokens for item in outputs),
            "json_reference_rows": json_rows,
            "json_valid_object_rows": sum(item.json_valid for item in outputs),
            "json_exact_object_rows": sum(item.json_exact for item in outputs),
            "json_reference_top_level_fields": fields,
            "json_correct_top_level_fields": correct,
            "json_unexpected_top_level_fields": sum(item.json_unexpected_fields for item in outputs),
            "json_top_level_field_accuracy": correct / fields if fields else None,
        }
    return result


def compare(reference, candidate):
    if not reference or len(reference) != len(candidate):
        raise ValueError("comparison requires the same nonempty split")
    before = summarize(reference)
    after = summarize(candidate)
    group_deltas = {}
    improved, regressed = 0, 0
    for left, right in zip(reference, candidate, strict=True):
        if (left.id, left.group_id, left.supervised_tokens) != (right.id, right.group_id, right.supervised_tokens):
            raise ValueError("comparison requires aligned row and token counts")
        group_deltas.setdefault(left.group_id, []).append(right.loss - left.loss)
        if (left.output is None) != (right.output is None):
            raise ValueError("comparison requires aligned generation mode")
        if left.output is not None:
            improved += int(right.output.exact and not left.output.exact)
            regressed += int(left.output.exact and not right.output.exact)
    deltas = [math.fsum(diffs) for diffs in group_deltas.values()]
    # Win counts are descriptive; use an independent held-out benchmark for statistical claims.
    result = {
        "response_nll_candidate_minus_reference": math.fsum(deltas) / after["response_supervised_tokens"],
        "lower_nll_groups": sum(delta < -1e-8 for delta in deltas),
        "equal_nll_groups": sum(abs(delta) <= 1e-8 for delta in deltas),
        "higher_nll_groups": sum(delta > 1e-8 for delta in deltas),
        "generation": None,
    }
    if before["generation"] is not None:
        left, right = before["generation"], after["generation"]
        result["generation"] = {
            "text_exact_improvements": improved,
            "text_exact_regressions": regressed,
            "text_exact_rate_candidate_minus_reference": right["text_exact_rate"] - left["text_exact_rate"],
            "character_error_rate_candidate_minus_reference": right["character_error_rate"] - left["character_error_rate"],
        }
    return result
