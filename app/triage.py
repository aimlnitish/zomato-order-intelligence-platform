"""Prompt-engineered support-ticket classification with a local causal model."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
ALLOWED_CATEGORIES = (
    "account",
    "delivery_delay",
    "food_quality",
    "payment_failure",
    "refund",
    "wrong_item",
)


@lru_cache(maxsize=1)
def _load_model() -> tuple[Any, Any]:
    """Load the tokenizer and model once, on first classification call."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Transformers is required for local triage classification."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    model.eval()
    return tokenizer, model


def _parse_model_output(raw_output: str) -> dict[str, Any]:
    """Parse and validate the model's strict one-field JSON response."""
    candidate = raw_output.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", candidate, re.DOTALL)
    if fenced:
        candidate = fenced.group(1)
    else:
        start, end = candidate.find("{"), candidate.rfind("}")
        if start >= 0 and end > start:
            candidate = candidate[start : end + 1]

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return {"category": None, "error": f"malformed_json: {exc.msg}"}

    if not isinstance(parsed, dict):
        return {"category": None, "error": "invalid_output: expected JSON object"}
    if set(parsed) != {"category"}:
        return {"category": None, "error": "invalid_output: keys must be exactly ['category']"}
    if parsed["category"] not in ALLOWED_CATEGORIES:
        return {"category": None, "error": "invalid_category: value is not permitted"}
    return {"category": parsed["category"]}


def classify_ticket(text: str, prompt: str) -> dict[str, Any]:
    """Classify one ticket and return either a valid category or a clear error."""
    if not isinstance(text, str) or not text.strip():
        return {"category": None, "error": "invalid_input: ticket text must be non-empty"}

    tokenizer, model = _load_model()
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": text},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    device = next(model.parameters()).device
    inputs = {key: value.to(device) for key, value in inputs.items()}
    input_length = inputs["input_ids"].shape[-1]
    generated = model.generate(
        **inputs,
        max_new_tokens=64,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    new_tokens = generated[0][input_length:]
    raw_output = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return _parse_model_output(raw_output)
