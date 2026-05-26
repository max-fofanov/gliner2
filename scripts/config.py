"""YAML config loading and validation."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Any

try:
    from tb_trainer import TBTrainingConfig
except ImportError:
    from scripts.tb_trainer import TBTrainingConfig

try:
    import yaml
except ImportError as exc:
    raise SystemExit(
        "PyYAML is required for YAML configs. Install it with `pip install pyyaml`."
    ) from exc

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


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = Path.cwd() / config_path
    config_path = config_path.resolve()

    with config_path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{config_path} must contain a YAML mapping at the top level.")
    return data


def require_config_section(config: dict[str, Any], section: str) -> dict[str, Any]:
    value = config.get(section)
    if not isinstance(value, dict):
        raise ValueError(f"Config section `{section}` is required and must be a mapping.")
    return value


def validate_config(config: dict[str, Any]) -> None:
    data = require_config_section(config, "data")
    training = require_config_section(config, "training")
    model = require_config_section(config, "model")
    lora = config.get("lora", {})
    if lora is None:
        lora = {}
    if not isinstance(lora, dict):
        raise ValueError("Config section `lora` must be a mapping when provided.")

    if not data.get("train_data"):
        raise ValueError("Config field `data.train_data` is required.")
    if not training.get("output_dir"):
        raise ValueError("Config field `training.output_dir` is required.")
    if not model.get("name"):
        raise ValueError("Config field `model.name` is required.")
    if data.get("unknown_label_policy") not in {"error", "drop", "keep"}:
        raise ValueError("Config field `data.unknown_label_policy` must be one of: error, drop, keep.")

    target_modules = lora.get("target_modules", [])
    invalid_modules = sorted(set(target_modules) - set(LORA_TARGET_MODULE_CHOICES))
    if invalid_modules:
        choices = ", ".join(LORA_TARGET_MODULE_CHOICES)
        invalid = ", ".join(invalid_modules)
        raise ValueError(f"Invalid LoRA target module(s): {invalid}. Valid choices: {choices}.")

    allowed_training_fields = {field.name for field in fields(TBTrainingConfig)}
    unknown_training_fields = sorted(set(training) - allowed_training_fields)
    if unknown_training_fields:
        unknown = ", ".join(unknown_training_fields)
        raise ValueError(f"Unknown training field(s): {unknown}.")


def build_training_config(config: dict[str, Any]) -> TBTrainingConfig:
    training = dict(config["training"])
    tensorboard = config.get("tensorboard", {}) or {}
    lora = config.get("lora", {}) or {}

    training["use_lora"] = lora.get("enabled", training.get("use_lora", False))
    training["lora_r"] = lora.get("r", training.get("lora_r", 16))
    training["lora_alpha"] = lora.get("alpha", training.get("lora_alpha", 32.0))
    training["lora_dropout"] = lora.get("dropout", training.get("lora_dropout", 0.0))
    training["lora_use_dora"] = lora.get("use_dora", training.get("lora_use_dora", False))
    training["lora_target_modules"] = lora.get(
        "target_modules", training.get("lora_target_modules", DEFAULT_LORA_TARGET_MODULES)
    )
    training["save_adapter_only"] = lora.get("save_adapter_only", training.get("save_adapter_only", True))
    training["report_to_tensorboard"] = tensorboard.get(
        "enabled", training.get("report_to_tensorboard", True)
    )
    training["tensorboard_log_dir"] = tensorboard.get(
        "log_dir", training.get("tensorboard_log_dir")
    )

    allowed_fields = {field.name for field in fields(TBTrainingConfig)}
    return TBTrainingConfig(**{key: value for key, value in training.items() if key in allowed_fields})
