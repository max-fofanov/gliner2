#!/usr/bin/env python3
"""Train GLiNER2 for PII NER."""

import argparse
from pathlib import Path

from gliner2 import GLiNER2
from gliner2.training.data import TrainingDataset

try:
    from config import build_training_config, load_yaml_config, validate_config
    from data import prepare_pii_dataset
    from pii_schema import PII_LABELS
    from tb_trainer import TBGLiNER2Trainer
except ImportError:
    from scripts.config import build_training_config, load_yaml_config, validate_config
    from scripts.data import prepare_pii_dataset
    from scripts.pii_schema import PII_LABELS
    from scripts.tb_trainer import TBGLiNER2Trainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GLiNER2 for PII NER.")
    parser.add_argument(
        "--config",
        default="configs/russian_fio.yaml",
        help="Path to YAML training config.",
    )
    return parser.parse_args()


def default_cache_path(input_path: str | Path, cache_dir: str | Path) -> Path:
    path = Path(input_path)
    return Path(cache_dir) / f"{path.stem}.normalized{path.suffix or '.jsonl'}"


def prepare_training_inputs(config: dict) -> tuple[TrainingDataset, TrainingDataset | None]:
    data_config = config["data"]
    training_config = config["training"]
    include_all_labels = data_config.get("include_full_schema", True)
    validate_data = training_config.get("validate_data", True)
    print_stats = data_config.get("print_stats", False)
    cache_dir = data_config.get("normalized_cache_dir")
    stats_dir = data_config.get("stats_dir")

    train_cache_path = default_cache_path(data_config["train_data"], cache_dir) if cache_dir else None
    train_stats_path = (
        Path(stats_dir) / f"{Path(data_config['train_data']).stem}.stats.json" if stats_dir else None
    )
    train_data = prepare_pii_dataset(
        data_config["train_data"],
        include_all_labels=include_all_labels,
        unknown_label_policy=data_config["unknown_label_policy"],
        validate=validate_data,
        print_stats=print_stats,
        cache_path=train_cache_path,
        stats_path=train_stats_path,
    )

    eval_data = None
    if data_config.get("val_data"):
        val_cache_path = default_cache_path(data_config["val_data"], cache_dir) if cache_dir else None
        val_stats_path = (
            Path(stats_dir) / f"{Path(data_config['val_data']).stem}.stats.json" if stats_dir else None
        )
        eval_data = prepare_pii_dataset(
            data_config["val_data"],
            include_all_labels=include_all_labels,
            unknown_label_policy=data_config["unknown_label_policy"],
            validate=validate_data,
            print_stats=print_stats,
            cache_path=val_cache_path,
            stats_path=val_stats_path,
        )

    return train_data, eval_data


def train_from_config(config: dict) -> None:
    validate_config(config)

    data_config = config["data"]
    model_config = config["model"]

    train_data, eval_data = prepare_training_inputs(config)

    if data_config.get("include_full_schema", True):
        print(f"Training with full PII schema ({len(PII_LABELS)} labels): {', '.join(PII_LABELS)}")

    model = GLiNER2.from_pretrained(model_config["name"])
    trainer_config = build_training_config(config)

    trainer = TBGLiNER2Trainer(model, trainer_config)
    trainer.train(train_data=train_data, eval_data=eval_data)


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    train_from_config(config)


if __name__ == "__main__":
    main()
