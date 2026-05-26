#!/usr/bin/env python3
"""Minimal GLiNER2 training script for PII NER.

Expected JSONL format:
{"input": "Email john@example.com or call +1 415 555 0134.", "output": {"entities": {"email": ["john@example.com"], "phone": ["+1 415 555 0134"]}}}
"""

import argparse
import json
from pathlib import Path

from gliner2 import GLiNER2
from gliner2.training.trainer import GLiNER2Trainer, TrainingConfig

try:
    from pii_schema import PII_LABELS, normalize_entity_labels
except ImportError:
    from scripts.pii_schema import PII_LABELS, normalize_entity_labels


LORA_TARGET_MODULE_CHOICES = [
    "encoder",
    "encoder.query",
    "encoder.key",
    "encoder.value",
    "encoder.dense",
    "span_rep",
    "classifier",
    "count_embed",
    "count_pred",
]
DEFAULT_LORA_TARGET_MODULES = ["encoder", "span_rep", "classifier", "count_embed", "count_pred"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GLiNER2 for PII NER.")
    parser.add_argument("--train-data", required=True, help="Path to GLiNER2 JSONL train file.")
    parser.add_argument("--val-data", help="Optional GLiNER2 JSONL validation file.")
    parser.add_argument("--output-dir", default="pii_ner_model", help="Directory for checkpoints.")
    parser.add_argument("--model", default="fastino/gliner2-base-v1", help="Base GLiNER2 model.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--encoder-lr", type=float, default=1e-5)
    parser.add_argument("--task-lr", type=float, default=5e-4)
    parser.add_argument("--fp16", action="store_true", help="Use fp16 training when supported.")
    parser.add_argument(
        "--use-lora",
        action="store_true",
        help="Train with LoRA parameter-efficient fine-tuning.",
    )
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank.")
    parser.add_argument("--lora-alpha", type=float, default=32.0, help="LoRA scaling factor.")
    parser.add_argument("--lora-dropout", type=float, default=0.0, help="LoRA dropout probability.")
    parser.add_argument(
        "--lora-use-dora",
        action="store_true",
        help="Use DoRA when LoRA is enabled.",
    )
    parser.add_argument(
        "--lora-target-modules",
        nargs="+",
        choices=LORA_TARGET_MODULE_CHOICES,
        default=DEFAULT_LORA_TARGET_MODULES,
        help="Module groups to adapt with LoRA.",
    )
    parser.add_argument(
        "--no-save-adapter-only",
        dest="save_adapter_only",
        action="store_false",
        help="When using LoRA, save full model checkpoints instead of adapter-only checkpoints.",
    )
    parser.add_argument(
        "--no-full-schema",
        action="store_true",
        help="Do not expand every training row to the full PII label schema.",
    )
    parser.add_argument(
        "--unknown-label-policy",
        choices=["error", "drop", "keep"],
        default="error",
        help="How to handle entity labels outside PII_LABELS after alias normalization.",
    )
    return parser.parse_args()


def load_pii_records(path: str, *, include_all_labels: bool, unknown_label_policy: str) -> list[dict]:
    records = []
    input_path = Path(path)

    with input_path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {input_path}:{line_no}: {exc}") from exc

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

            records.append(record)

    return records


def main() -> None:
    args = parse_args()
    include_all_labels = not args.no_full_schema
    train_data = load_pii_records(
        args.train_data,
        include_all_labels=include_all_labels,
        unknown_label_policy=args.unknown_label_policy,
    )
    eval_data = (
        load_pii_records(
            args.val_data,
            include_all_labels=include_all_labels,
            unknown_label_policy=args.unknown_label_policy,
        )
        if args.val_data
        else None
    )

    if include_all_labels:
        print(f"Training with full PII schema ({len(PII_LABELS)} labels): {', '.join(PII_LABELS)}")

    model = GLiNER2.from_pretrained(args.model)
    config = TrainingConfig(
        output_dir=args.output_dir,
        experiment_name="pii_ner",
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        encoder_lr=args.encoder_lr,
        task_lr=args.task_lr,
        fp16=args.fp16,
        use_lora=args.use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_use_dora=args.lora_use_dora,
        lora_target_modules=args.lora_target_modules,
        save_adapter_only=args.save_adapter_only,
    )

    trainer = GLiNER2Trainer(model, config)
    trainer.train(train_data=train_data, eval_data=eval_data)


if __name__ == "__main__":
    main()
