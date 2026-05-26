"""JSONL data loading for training and evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:
    from pii_schema import normalize_entity_labels
except ImportError:
    from scripts.pii_schema import normalize_entity_labels


def load_jsonl(path: str | Path, *, max_samples: int = -1) -> list[dict[str, Any]]:
    input_path = Path(path)
    rows: list[dict[str, Any]] = []
    with input_path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {input_path}:{line_no}: {exc}") from exc
            if 0 < max_samples <= len(rows):
                break
    return rows


def load_pii_records(
    path: str | Path,
    *,
    include_all_labels: bool,
    unknown_label_policy: str,
    max_samples: int = -1,
) -> list[dict[str, Any]]:
    records = load_jsonl(path, max_samples=max_samples)
    input_path = Path(path)

    for line_no, record in enumerate(records, start=1):
        output = record.setdefault("output", {})
        entities = output.get("entities", {})
        try:
            output["entities"] = normalize_entity_labels(
                entities,
                include_all_labels=include_all_labels,
                unknown_label_policy=unknown_label_policy,
            )
        except ValueError as exc:
            raise ValueError(f"{input_path}:{line_no}: {exc}") from exc

    return records
