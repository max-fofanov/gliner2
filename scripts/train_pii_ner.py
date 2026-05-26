#!/usr/bin/env python3
"""Train GLiNER2 for PII NER."""

import argparse

from gliner2 import GLiNER2

try:
    from config import load_yaml_config, validate_config, DEFAULT_LORA_TARGET_MODULES
    from data import load_pii_records
    from pii_schema import PII_LABELS
    from tb_trainer import TBGLiNER2Trainer, TBTrainingConfig
except ImportError:
    from scripts.config import load_yaml_config, validate_config, DEFAULT_LORA_TARGET_MODULES
    from scripts.data import load_pii_records
    from scripts.pii_schema import PII_LABELS
    from scripts.tb_trainer import TBGLiNER2Trainer, TBTrainingConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GLiNER2 for PII NER.")
    parser.add_argument(
        "--config",
        default="configs/russian_fio.yaml",
        help="Path to YAML training config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    validate_config(config)

    data_config = config["data"]
    model_config = config["model"]
    training_config = config["training"]
    lora_config = config["lora"]

    include_all_labels = data_config.get("include_full_schema", True)
    train_data = load_pii_records(
        data_config["train_data"],
        include_all_labels=include_all_labels,
        unknown_label_policy=data_config["unknown_label_policy"],
    )
    eval_data = (
        load_pii_records(
            data_config["val_data"],
            include_all_labels=include_all_labels,
            unknown_label_policy=data_config["unknown_label_policy"],
        )
        if data_config.get("val_data")
        else None
    )

    if include_all_labels:
        print(f"Training with full PII schema ({len(PII_LABELS)} labels): {', '.join(PII_LABELS)}")

    tb_config = config.get("tensorboard", {})

    model = GLiNER2.from_pretrained(model_config["name"])
    trainer_config = TBTrainingConfig(
        output_dir=training_config["output_dir"],
        experiment_name=training_config.get("experiment_name", "pii_ner"),
        num_epochs=training_config.get("num_epochs", 3),
        batch_size=training_config.get("batch_size", 8),
        encoder_lr=training_config.get("encoder_lr", 1e-5),
        task_lr=training_config.get("task_lr", 5e-4),
        warmup_ratio=training_config.get("warmup_ratio", 0.1),
        scheduler_type=training_config.get("scheduler_type", "linear"),
        fp16=training_config.get("fp16", False),
        eval_strategy=training_config.get("eval_strategy", "steps"),
        save_best=training_config.get("save_best", True),
        early_stopping=training_config.get("early_stopping", False),
        early_stopping_patience=training_config.get("early_stopping_patience", 3),
        use_lora=lora_config.get("enabled", False),
        lora_r=lora_config.get("r", 16),
        lora_alpha=lora_config.get("alpha", 32.0),
        lora_dropout=lora_config.get("dropout", 0.0),
        lora_use_dora=lora_config.get("use_dora", False),
        lora_target_modules=lora_config.get("target_modules", DEFAULT_LORA_TARGET_MODULES),
        save_adapter_only=lora_config.get("save_adapter_only", True),
        report_to_tensorboard=tb_config.get("enabled", True),
        tensorboard_log_dir=tb_config.get("log_dir"),
    )

    trainer = TBGLiNER2Trainer(model, trainer_config)
    trainer.train(train_data=train_data, eval_data=eval_data)


if __name__ == "__main__":
    main()
