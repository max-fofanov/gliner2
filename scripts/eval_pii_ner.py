#!/usr/bin/env python3
"""Evaluate a GLiNER2 NER model on a GLiNER2 JSONL validation file.

Expected JSONL format:
{"input": "Email john@example.com.", "output": {"entities": {"email": ["john@example.com"]}}}
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from gliner2 import GLiNER2

try:
    from data import load_jsonl
    from pii_schema import PII_LABELS
except ImportError:
    from scripts.data import load_jsonl
    from scripts.pii_schema import PII_LABELS


Span = tuple[str, int, int, str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate GLiNER2 span extraction on validation data.")
    parser.add_argument("--model", required=True, help="Path to a model directory or trained checkpoint.")
    parser.add_argument("--val-data", default="data/russian_fio_val.jsonl", help="GLiNER2 JSONL validation file.")
    parser.add_argument(
        "--labels",
        nargs="+",
        help="Entity labels to predict. Defaults to the full PII_LABELS schema.",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="Prediction confidence threshold.")
    parser.add_argument("--batch-size", type=int, default=8, help="Inference batch size.")
    parser.add_argument("--max-samples", type=int, default=-1, help="Limit validation examples for quick checks.")
    parser.add_argument("--max-len", type=int, help="Maximum number of word tokens GLiNER2 should process per text.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto", help="Inference device.")
    parser.add_argument("--output-json", help="Optional path to write the metrics JSON.")
    return parser.parse_args()


def infer_labels(rows: list[dict[str, Any]]) -> list[str]:
    labels = set()
    for row in rows:
        labels.update(row.get("output", {}).get("entities", {}).keys())
    return sorted(labels)


def resolve_gold_spans(text: str, entities: dict[str, list[str]]) -> tuple[list[Span], int]:
    spans: list[Span] = []
    missed = 0
    used: set[tuple[int, int, str]] = set()

    for label, mentions in entities.items():
        for mention in mentions or []:
            start = 0
            found = None
            while True:
                idx = text.find(mention, start)
                if idx < 0:
                    break
                end = idx + len(mention)
                key = (idx, end, label)
                if key not in used:
                    found = key
                    break
                start = idx + 1

            if found is None:
                missed += 1
                continue

            used.add(found)
            spans.append((label, found[0], found[1], mention))

    return spans, missed


def extract_pred_spans(prediction: dict[str, Any], labels: set[str]) -> list[Span]:
    spans: list[Span] = []
    entities = prediction.get("entities", prediction)

    for label, values in entities.items():
        if labels and label not in labels:
            continue
        if values is None:
            continue
        if not isinstance(values, list):
            values = [values]

        for value in values:
            if not isinstance(value, dict):
                continue
            text = value.get("text")
            start = value.get("start")
            end = value.get("end")
            if text is None or start is None or end is None:
                continue
            spans.append((label, int(start), int(end), str(text)))

    return spans


def prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def count_matches(gold: Counter, pred: Counter) -> tuple[int, int, int]:
    tp = sum((gold & pred).values())
    fp = sum((pred - gold).values())
    fn = sum((gold - pred).values())
    return tp, fp, fn


def evaluate(rows: list[dict[str, Any]], predictions: list[dict[str, Any]], labels: list[str]) -> dict[str, Any]:
    label_set = set(labels)
    entity_gold: Counter = Counter()
    entity_pred: Counter = Counter()
    span_gold: Counter = Counter()
    span_pred: Counter = Counter()
    text_gold: Counter = Counter()
    text_pred: Counter = Counter()
    per_label_gold: dict[str, Counter] = defaultdict(Counter)
    per_label_pred: dict[str, Counter] = defaultdict(Counter)
    unresolved_gold_mentions = 0

    for row_idx, (row, prediction) in enumerate(zip(rows, predictions)):
        text = row.get("input", "")
        gold_entities = row.get("output", {}).get("entities", {})
        gold_spans, missed = resolve_gold_spans(text, gold_entities)
        pred_spans = extract_pred_spans(prediction, label_set)
        unresolved_gold_mentions += missed

        for label, start, end, mention in gold_spans:
            if label not in label_set:
                continue
            entity_key = (row_idx, label, start, end)
            span_key = (row_idx, start, end)
            text_key = (row_idx, label, mention.casefold())
            entity_gold[entity_key] += 1
            span_gold[span_key] += 1
            text_gold[text_key] += 1
            per_label_gold[label][entity_key] += 1

        for label, start, end, mention in pred_spans:
            entity_key = (row_idx, label, start, end)
            span_key = (row_idx, start, end)
            text_key = (row_idx, label, mention.casefold())
            entity_pred[entity_key] += 1
            span_pred[span_key] += 1
            text_pred[text_key] += 1
            per_label_pred[label][entity_key] += 1

    entity_tp, entity_fp, entity_fn = count_matches(entity_gold, entity_pred)
    span_tp, span_fp, span_fn = count_matches(span_gold, span_pred)
    text_tp, text_fp, text_fn = count_matches(text_gold, text_pred)

    per_label = {}
    for label in labels:
        tp, fp, fn = count_matches(per_label_gold[label], per_label_pred[label])
        per_label[label] = prf(tp, fp, fn)

    return {
        "examples": len(rows),
        "labels": labels,
        "threshold": None,
        "entity_exact": prf(entity_tp, entity_fp, entity_fn),
        "span_exact": prf(span_tp, span_fp, span_fn),
        "text_exact": prf(text_tp, text_fp, text_fn),
        "per_label_entity_exact": per_label,
        "gold_mentions_unresolved_to_offsets": unresolved_gold_mentions,
    }


def maybe_move_model(model: GLiNER2, device: str) -> None:
    if device == "auto":
        return
    model.to(device)


def batched_predict(
    model: GLiNER2,
    rows: list[dict[str, Any]],
    labels: list[str],
    batch_size: int,
    threshold: float,
    max_len: int | None,
) -> list[dict[str, Any]]:
    predictions = []
    total = len(rows)
    for start in range(0, total, batch_size):
        batch = rows[start : start + batch_size]
        texts = [row.get("input", "") for row in batch]
        predictions.extend(
            model.batch_extract_entities(
                texts,
                labels,
                batch_size=batch_size,
                threshold=threshold,
                include_spans=True,
                include_confidence=True,
                max_len=max_len,
            )
        )
        print(f"\rEvaluated {min(start + batch_size, total)}/{total}", end="", flush=True)
    print()
    return predictions


def evaluate_model_on_file(
    *,
    model_path: str,
    val_data: str | Path,
    labels: list[str] | None = None,
    threshold: float = 0.5,
    batch_size: int = 8,
    max_samples: int = -1,
    max_len: int | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    val_path = Path(val_data)
    rows = load_jsonl(val_path, max_samples=max_samples)
    if not rows:
        raise ValueError(f"No validation examples found in {val_path}")

    resolved_labels = labels or PII_LABELS
    if not resolved_labels:
        resolved_labels = infer_labels(rows)
    if not resolved_labels:
        raise ValueError("No labels provided or found in validation data.")

    model = GLiNER2.from_pretrained(model_path)
    maybe_move_model(model, device)

    predictions = batched_predict(
        model=model,
        rows=rows,
        labels=resolved_labels,
        batch_size=batch_size,
        threshold=threshold,
        max_len=max_len,
    )
    metrics = evaluate(rows, predictions, resolved_labels)
    metrics["model"] = model_path
    metrics["val_data"] = str(val_path)
    metrics["threshold"] = threshold
    return metrics


def main() -> None:
    args = parse_args()
    metrics = evaluate_model_on_file(
        model_path=args.model,
        val_data=args.val_data,
        labels=args.labels,
        batch_size=args.batch_size,
        threshold=args.threshold,
        max_len=args.max_len,
        max_samples=args.max_samples,
        device=args.device,
    )

    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
