"""YAML config loading and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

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
    lora = require_config_section(config, "lora")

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
