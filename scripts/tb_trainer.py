"""GLiNER2Trainer subclass with TensorBoard logging."""

from __future__ import annotations

import math
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Union

from gliner2.training.trainer import GLiNER2Trainer, TrainingConfig, TrainingMetrics

logger = logging.getLogger(__name__)


@dataclass
class TBTrainingConfig(TrainingConfig):
    report_to_tensorboard: bool = True
    tensorboard_log_dir: Optional[str] = None


class TBGLiNER2Trainer(GLiNER2Trainer):
    """GLiNER2Trainer with TensorBoard support."""

    def __init__(self, *args, **kwargs):
        self.tb_writer = None
        super().__init__(*args, **kwargs)

    def _setup_logging(self):
        super()._setup_logging()
        if not isinstance(self.config, TBTrainingConfig):
            return
        if not self.config.report_to_tensorboard or not self.is_main_process:
            return
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            logger.warning("tensorboard not installed. Run: pip install tensorboard")
            self.config.report_to_tensorboard = False
            return

        log_dir = self.config.tensorboard_log_dir or str(
            self.logs_dir / f"tb_{self.config.experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
        self.tb_writer = SummaryWriter(log_dir=log_dir)
        self.tb_writer.add_text("config", str(self.config))
        logger.info(f"TensorBoard logging to {log_dir}")

    def _log_metrics(self, metrics: Union[Dict, TrainingMetrics], prefix: str = ""):
        super()._log_metrics(metrics, prefix=prefix)
        if self.tb_writer is None:
            return
        if isinstance(metrics, TrainingMetrics):
            metrics = metrics.to_dict()
        if not metrics:
            return

        step = self.global_step
        for key, value in metrics.items():
            if not isinstance(value, (int, float)):
                continue
            if math.isnan(value) or math.isinf(value):
                continue
            tag = f"{prefix}/{key}" if prefix else key
            self.tb_writer.add_scalar(tag, value, step)
        self.tb_writer.flush()

    def train(self, *args, **kwargs):
        try:
            result = super().train(*args, **kwargs)
        finally:
            if self.tb_writer is not None:
                self.tb_writer.close()
                self.tb_writer = None
        return result
