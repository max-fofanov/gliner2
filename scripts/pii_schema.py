"""Shared PII entity schema for GLiNER2 training and evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


PII_LABELS = [
    "person",
    "first_name",
    "last_name",
    "alias",
    "title",
    "country",
    "region",
    "city",
    "district",
    "street",
    "building",
    "unit",
    "postal_code",
    "landmark",
    "address",
    "company",
    "government",
    "education",
    "media",
    "product",
    "email",
    "phone",
    "social_account",
    "messenger",
    "passport",
    "national_id",
    "document_id",
    "date_of_birth",
    "event_date",
    "card_number",
    "bank_account",
    "crypto_wallet",
]

PII_LABEL_SET = frozenset(PII_LABELS)

LABEL_ALIASES = {
    "phone_number": "phone",
    "passport_number": "passport",
    "ssn": "national_id",
    "credit_card": "card_number",
}


def normalize_entity_labels(
    entities: Mapping[str, Any],
    *,
    include_all_labels: bool = True,
    unknown_label_policy: str = "error",
) -> dict[str, list[str]]:
    """Normalize entity labels to the shared PII schema.

    Empty lists are kept for missing labels when ``include_all_labels`` is true
    so every training row presents GLiNER2 with the same PII schema.
    """

    if unknown_label_policy not in {"error", "drop", "keep"}:
        raise ValueError(f"Unsupported unknown label policy: {unknown_label_policy}")

    normalized: dict[str, list[str]] = {label: [] for label in PII_LABELS} if include_all_labels else {}
    unknown_labels = []

    for label, mentions in entities.items():
        normalized_label = LABEL_ALIASES.get(label, label)
        if normalized_label not in PII_LABEL_SET:
            if unknown_label_policy == "drop":
                continue
            if unknown_label_policy == "error":
                unknown_labels.append(label)
                continue

        if mentions is None:
            mention_list = []
        elif isinstance(mentions, list):
            mention_list = [str(mention) for mention in mentions if mention is not None]
        else:
            mention_list = [str(mentions)]

        normalized.setdefault(normalized_label, []).extend(mention_list)

    if unknown_labels:
        labels = ", ".join(sorted(unknown_labels))
        raise ValueError(f"Labels outside PII_LABELS: {labels}")

    return normalized
