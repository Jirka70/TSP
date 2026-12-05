"""Runtime methodology guard called by the pipelines before selected stages."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from src.types.dto.config.experiment_config import ExperimentConfig
from src.validation.methodology.methodology_report import MethodologyReport, resolve_report_dir
from src.validation.methodology.methodology_validator import MethodologyValidator
from src.validation.methodology.rule_model import RulePhase, RuntimeCheckpoint

log = logging.getLogger(__name__)


class MethodologyViolationError(RuntimeError):
    """Raised when a runtime rule blocks the experiment at the current rigor level.

    Attributes:
        checkpoint: Checkpoint at which the run was stopped.
        report_path: Saved runtime report with all findings collected so far.
    """

    def __init__(self, checkpoint: RuntimeCheckpoint, report_path: Path) -> None:
        super().__init__(f"Runtime methodology validation failed at '{checkpoint.value}', report: {report_path}")
        self.checkpoint = checkpoint
        self.report_path = report_path


class RuntimeMethodologyGuard:
    """Evaluates runtime rules of one experiment run, checkpoint by checkpoint.

    The pipeline calls :meth:`check` right before a stage with that stage's input data.
    Findings of all checkpoints are collected into one runtime report
    (``methodology_report_runtime.json`` next to the static report, see ``resolve_report_dir``),
    which is saved after every checkpoint, so it also exists when the run is stopped.

    Usage::

        guard = RuntimeMethodologyGuard(MethodologyValidator(catalog), ex_conf)
        guard.check(RuntimeCheckpoint.BEFORE_SPLIT, epoch_preprocessing_result.data)
    """

    def __init__(self, validator: MethodologyValidator | None, config: ExperimentConfig) -> None:
        """
        Args:
            validator: Validator with the loaded rules catalog; ``None`` disables the guard (see ``disabled``).
            config: Validated experiment configuration of the run.
        """
        self._validator = validator
        self._config = config
        self._report: MethodologyReport | None = None

    @classmethod
    def disabled(cls, config: ExperimentConfig) -> RuntimeMethodologyGuard:
        """Guard that evaluates nothing and writes no report (rigor ``none``)."""
        return cls(validator=None, config=config)

    def check(self, checkpoint: RuntimeCheckpoint, data: Any) -> None:
        """Evaluates the runtime rules of ``checkpoint`` against the next stage's input data.

        Side effects: logs the findings and saves the accumulated runtime report.

        Args:
            checkpoint: Checkpoint being evaluated.
            data: Input data of the next stage (type given by ``RuntimeCheckpoint``).

        Raises:
            MethodologyViolationError: A violated rule blocks the experiment at the current rigor level.
        """
        if self._validator is None:
            return

        checkpoint_report = self._validator.validate_runtime(self._config, checkpoint, data)
        accumulated_report = self._accumulated_report(checkpoint_report)
        report_path = accumulated_report.save(resolve_report_dir(self._config))

        if not checkpoint_report.is_valid:
            raise MethodologyViolationError(checkpoint, report_path)
        log.info(
            "Runtime methodology checkpoint '%s' passed (violations=%d)",
            checkpoint.value,
            len(checkpoint_report.violations),
        )

    def _accumulated_report(self, checkpoint_report: MethodologyReport) -> MethodologyReport:
        """Adds the checkpoint results to the run's runtime report and returns it."""
        if self._report is None:
            self._report = MethodologyReport(
                phase=RulePhase.RUNTIME,
                rigor=checkpoint_report.rigor,
                config=self._config,
            )
        self._report.extend(checkpoint_report)
        return self._report
