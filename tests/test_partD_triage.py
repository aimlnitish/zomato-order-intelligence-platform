"""Unit tests for Part D Task 1 without loading or downloading the LLM."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from app import triage
from scripts import partD_triage_evaluation as evaluation


ROOT = Path(__file__).resolve().parents[1]
LABELS = list(triage.ALLOWED_CATEGORIES)


def _prompt(path: str) -> str:
    return (ROOT / "prompts" / path).read_text()


def _examples(prompt: str) -> dict[str, str]:
    rows = re.findall(
        r"EXAMPLE_CATEGORY:\s*([^\n]+)\s*\nEXAMPLE_TEXT:\s*(\".*\")\s*\nEXAMPLE_OUTPUT:",
        prompt,
    )
    return {category.strip(): json.loads(text) for category, text in rows}


def test_both_prompts_exist_and_contain_exact_labels():
    for filename in ("triage_zero_shot.txt", "triage_few_shot.txt"):
        path = ROOT / "prompts" / filename
        assert path.is_file()
        content = path.read_text()
        for label in LABELS:
            assert label in content
        assert "exactly one" in content.lower()
        assert '"category"' in content


def test_few_shot_has_exactly_one_unique_example_per_category():
    examples = _examples(_prompt("triage_few_shot.txt"))
    assert set(examples) == set(LABELS)
    assert len(examples) == 6
    assert len(set(examples.values())) == 6


def test_few_shot_examples_are_disjoint_and_have_unused_candidates():
    tickets = pd.read_csv(ROOT / "data" / "tickets.csv")
    evaluation_sample = tickets.sample(100, random_state=42)
    examples = _examples(_prompt("triage_few_shot.txt"))
    assert set(examples.values()).isdisjoint(set(evaluation_sample["text"]))

    unused = tickets.loc[~tickets["text"].isin(set(evaluation_sample["text"]))]
    counts = unused.groupby("category")["text"].nunique()
    assert (counts.reindex(LABELS, fill_value=0) >= 11).all()


class _FakeTokenizer:
    eos_token_id = 0

    def __init__(self, generated_tokens: list[int]):
        self.generated_tokens = generated_tokens
        self.template_calls = []
        self.decoded_tokens = None

    def apply_chat_template(self, messages, **kwargs):
        self.template_calls.append((messages, kwargs))
        return {
            "input_ids": torch.tensor([[10, 11, 12]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }

    def decode(self, tokens, **kwargs):
        self.decoded_tokens = tokens.tolist()
        assert kwargs == {"skip_special_tokens": True}
        return '{"category": "refund"}'


class _FakeModel:
    def __init__(self, tokenizer: _FakeTokenizer):
        self.tokenizer = tokenizer
        self.calls = []

    def parameters(self):
        yield torch.nn.Parameter(torch.zeros(1))

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        assert kwargs["input_ids"].tolist() == [[10, 11, 12]]
        assert kwargs["attention_mask"].tolist() == [[1, 1, 1]]
        assert kwargs["do_sample"] is False
        assert "temperature" not in kwargs
        return torch.tensor([[10, 11, 12, *self.tokenizer.generated_tokens]])


def test_valid_classification_uses_greedy_generation_and_new_tokens_only(monkeypatch):
    tokenizer = _FakeTokenizer([91, 92])
    model = _FakeModel(tokenizer)
    monkeypatch.setattr(triage, "_load_model", lambda: (tokenizer, model))

    result = triage.classify_ticket("please refund this order", "classify")

    assert result == {"category": "refund"}
    assert tokenizer.template_calls[0][1] == {
        "tokenize": True,
        "add_generation_prompt": True,
        "return_tensors": "pt",
        "return_dict": True,
    }
    assert tokenizer.decoded_tokens == [91, 92]
    assert model.calls[0]["max_new_tokens"] == 64


@pytest.mark.parametrize(
    ("raw", "error_prefix"),
    [
        ("not json", "malformed_json"),
        ('{"category": "refund", "extra": true}', "invalid_output"),
        ('{"wrong_key": "refund"}', "invalid_output"),
        ('{"category": "not_a_label"}', "invalid_category"),
    ],
)
def test_invalid_json_schema_and_labels_are_errors(raw, error_prefix):
    result = triage._parse_model_output(raw)
    assert result["category"] is None
    assert result["error"].startswith(error_prefix)


def test_both_prompts_are_evaluated_on_the_identical_sample(monkeypatch):
    tickets = pd.read_csv(ROOT / "data" / "tickets.csv").sample(100, random_state=42)
    seen = []

    def fake_classify(text, prompt):
        seen.append((text, prompt))
        return {"category": "account"}

    monkeypatch.setattr(evaluation, "classify_ticket", fake_classify)
    evaluation._evaluate(tickets, "zero")
    first = [text for text, _ in seen]
    seen.clear()
    evaluation._evaluate(tickets, "few")
    second = [text for text, _ in seen]
    assert first == second == tickets["text"].tolist()


def test_accuracy_invalid_rate_and_confusion_matrix_are_exact(monkeypatch):
    tickets = pd.DataFrame(
        {
            "text": ["a", "b", "c", "d"],
            "category": ["account", "refund", "refund", "wrong_item"],
        }
    )
    outputs = iter(
        [
            {"category": "account"},
            {"category": "food_quality"},
            {"category": None, "error": "malformed_json"},
            {"category": "wrong_item"},
        ]
    )
    monkeypatch.setattr(evaluation, "classify_ticket", lambda text, prompt: next(outputs))

    result = evaluation._evaluate(tickets, "prompt")

    assert result["accuracy"] == pytest.approx(2 / 4)
    assert result["invalid_rate"] == pytest.approx(1 / 4)
    assert len(result["confusion_matrix"]) == 6
    assert all(len(row) == 6 for row in result["confusion_matrix"])
    expected = [[0] * 6 for _ in range(6)]
    expected[LABELS.index("account")][LABELS.index("account")] = 1
    expected[LABELS.index("refund")][LABELS.index("food_quality")] = 1
    expected[LABELS.index("wrong_item")][LABELS.index("wrong_item")] = 1
    assert result["confusion_matrix"] == expected
    assert list(result["precision"]) == LABELS
    assert list(result["recall"]) == LABELS
