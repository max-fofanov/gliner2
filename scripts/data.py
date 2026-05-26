"""JSONL data loading for training and evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from gliner2.training.data import TrainingDataset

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


def normalize_pii_records(
    records: list[dict[str, Any]],
    *,
    include_all_labels: bool,
    unknown_label_policy: str,
    source: str | Path = "<records>",
) -> list[dict[str, Any]]:
    normalized_records: list[dict[str, Any]] = []
    input_path = Path(source) if source != "<records>" else source

    for line_no, record in enumerate(records, start=1):
        copied = dict(record)
        output = dict(copied.setdefault("output", {}))
        entities = output.get("entities", {})
        try:
            output["entities"] = normalize_entity_labels(
                entities,
                include_all_labels=include_all_labels,
                unknown_label_policy=unknown_label_policy,
            )
        except ValueError as exc:
            raise ValueError(f"{input_path}:{line_no}: {exc}") from exc
        copied["output"] = output
        normalized_records.append(copied)

    return normalized_records


def dataset_stats_jsonable(stats: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(stats, ensure_ascii=False))


def prepare_pii_dataset(
    path: str | Path,
    *,
    include_all_labels: bool,
    unknown_label_policy: str,
    validate: bool = True,
    print_stats: bool = False,
    cache_path: str | Path | None = None,
    stats_path: str | Path | None = None,
) -> TrainingDataset:
    records = load_jsonl(path)
    normalized_records = normalize_pii_records(
        records,
        include_all_labels=include_all_labels,
        unknown_label_policy=unknown_label_policy,
        source=path,
    )
    dataset = TrainingDataset.from_records(normalized_records)

    if validate:
        dataset.validate(raise_on_error=True)
    if print_stats:
        dataset.print_stats()
    if stats_path:
        output_stats = Path(stats_path)
        output_stats.parent.mkdir(parents=True, exist_ok=True)
        output_stats.write_text(
            json.dumps(dataset_stats_jsonable(dataset.stats()), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if cache_path:
        dataset.save(cache_path, validate_first=False)

    return dataset
