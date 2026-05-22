#!/usr/bin/env python3
"""Minimal GLiNER2 training script for PII NER.

Expected JSONL format:
{"input": "Email john@example.com or call +1 415 555 0134.", "output": {"entities": {"email": ["john@example.com"], "phone_number": ["+1 415 555 0134"]}}}
"""

import argparse

from gliner2 import GLiNER2
from gliner2.training.trainer import GLiNER2Trainer, TrainingConfig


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
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    model = GLiNER2.from_pretrained(args.model)
    config = TrainingConfig(
        output_dir=args.output_dir,
        experiment_name="pii_ner",
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        encoder_lr=args.encoder_lr,
        task_lr=args.task_lr,
        fp16=args.fp16,
    )

    trainer = GLiNER2Trainer(model, config)
    trainer.train(train_data=args.train_data, eval_data=args.val_data)


if __name__ == "__main__":
    main()
