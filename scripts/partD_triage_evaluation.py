"""Task 1 evaluation for prompt-engineered ticket triage."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.triage import ALLOWED_CATEGORIES, classify_ticket  # noqa: E402

LABELS = list(ALLOWED_CATEGORIES)
EVAL_SIZE = 100


def _few_shot_texts(prompt: str) -> dict[str, str]:
    rows = re.findall(
        r"EXAMPLE_CATEGORY:\s*([^\n]+)\s*\nEXAMPLE_TEXT:\s*(\".*\")\s*\nEXAMPLE_OUTPUT:",
        prompt,
    )
    examples = {category.strip(): json.loads(text) for category, text in rows}
    assert set(examples) == set(LABELS), "few-shot examples must cover each category once"
    assert len(rows) == len(LABELS) == len(set(examples.values())), "examples must be unique"
    return examples


def validate_few_shot_examples(tickets: pd.DataFrame, prompt: str) -> None:
    evaluation = tickets.sample(EVAL_SIZE, random_state=42)
    examples = _few_shot_texts(prompt)
    unused = tickets.loc[~tickets["text"].isin(set(evaluation["text"]))]
    counts = unused.groupby("category")["text"].nunique()
    assert (counts.reindex(LABELS, fill_value=0) >= 11).all(), (
        "each category must retain at least 11 distinct non-evaluation texts"
    )
    assert set(examples.values()).isdisjoint(set(evaluation["text"])), (
        "few-shot example text overlaps the evaluation sample"
    )
    assert all(tickets.loc[tickets["text"] == text, "category"].eq(category).all()
               for category, text in examples.items())


def _evaluate(tickets: pd.DataFrame, prompt: str) -> dict:
    y_true, predictions, errors = [], [], []
    for row in tickets.itertuples(index=False):
        result = classify_ticket(row.text, prompt)
        prediction = result.get("category")
        y_true.append(row.category)
        predictions.append(prediction if prediction in LABELS else None)
        if prediction not in LABELS:
            errors.append(result.get("error", "invalid_output"))

    valid = [p if p is not None else "__invalid__" for p in predictions]
    precision, recall, _, _ = precision_recall_fscore_support(
        y_true, valid, labels=LABELS, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, valid)),
        "invalid_rate": len(errors) / len(y_true),
        "precision": dict(zip(LABELS, precision)),
        "recall": dict(zip(LABELS, recall)),
        "confusion_matrix": confusion_matrix(y_true, valid, labels=LABELS).tolist(),
        "invalid_count": len(errors),
    }


def _markdown_metrics(name: str, metrics: dict) -> str:
    lines = [f"### {name}", "", f"- Accuracy: `{metrics['accuracy']:.6f}`",
             f"- Invalid-output rate: `{metrics['invalid_rate']:.6f}` ({metrics['invalid_count']}/100)",
             "", "| Category | Precision | Recall |", "|---|---:|---:|"]
    lines += [f"| {label} | {metrics['precision'][label]:.6f} | {metrics['recall'][label]:.6f} |" for label in LABELS]
    lines += ["", "Confusion matrix (rows = actual, columns = predicted; label order is " + ", ".join(LABELS) + "):", "",
              "| Actual \\ Predicted | " + " | ".join(LABELS) + " |", "|---|" + "---:|" * len(LABELS)]
    lines += ["| " + LABELS[i] + " | " + " | ".join(str(x) for x in row) + " |" for i, row in enumerate(metrics["confusion_matrix"])]
    return "\n".join(lines)


def main() -> None:
    tickets = pd.read_csv(ROOT / "data" / "tickets.csv")
    required = {"ticket_id", "text", "category"}
    missing = required - set(tickets.columns)
    if missing:
        raise ValueError(f"tickets.csv is missing columns: {sorted(missing)}")
    assert sorted(tickets["category"].unique()) == sorted(LABELS)
    evaluation = tickets.sample(EVAL_SIZE, random_state=42)
    zero_prompt = (ROOT / "prompts" / "triage_zero_shot.txt").read_text()
    few_prompt = (ROOT / "prompts" / "triage_few_shot.txt").read_text()
    validate_few_shot_examples(tickets, few_prompt)

    results = {"zero-shot": _evaluate(evaluation, zero_prompt),
               "few-shot": _evaluate(evaluation, few_prompt)}
    zero, few = results["zero-shot"], results["few-shot"]
    if few["accuracy"] > zero["accuracy"]:
        effect = "Few-shot prompting improved accuracy on this fixed sample."
    elif few["accuracy"] < zero["accuracy"]:
        effect = "Few-shot prompting reduced accuracy on this fixed sample."
    else:
        effect = "Few-shot prompting produced the same accuracy on this fixed sample."
    report = [
        "# Part D — Support Assistant (Task 1: Ticket Triage)", "",
        "## Evaluation setup", "",
        "The evaluation uses exactly `tickets.sample(100, random_state=42)` for both prompts.",
        "The six labels and their order are: " + ", ".join(LABELS) + ".",
        "Few-shot examples were selected from non-evaluation text and validated for text disjointness.", "",
        _markdown_metrics("Zero-shot prompt", zero), "", _markdown_metrics("Few-shot prompt", few), "",
        "## Few-shot effect", "", effect + " This is an observational comparison on the fixed 100-ticket sample; it does not establish a causal improvement.", "",
        "## Scope", "", "This report covers Part D Task 1 only. Retrieval, RAG, guardrails, and serving remain pending.", "",
    ]
    (ROOT / "reports" / "partD_support_assistant.md").write_text("\n".join(report))
    print("Evaluated 100 tickets with both prompts.")
    print(f"Zero-shot accuracy={zero['accuracy']:.6f}, invalid_rate={zero['invalid_rate']:.6f}")
    print(f"Few-shot accuracy={few['accuracy']:.6f}, invalid_rate={few['invalid_rate']:.6f}")


if __name__ == "__main__":
    main()
