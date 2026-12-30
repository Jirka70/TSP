from enum import Enum
from typing import ClassVar, Literal

from pydantic import field_validator
from sklearn.metrics import get_scorer_names

from src.types.dto.config.astageconfig import AStageConfig


class EvaluationInput(str, Enum):
    """Evaluation input an evaluator reads. Every evaluation config class declares it in ``evaluated_input``.

    The methodology rule ``PROT-007`` compares it with the input the pipeline of the configured mode passes,
    so a new evaluator only declares its input here and needs no change of the rules. The pipeline mode itself
    cannot be declared here: ``ExperimentConfig``, which defines ``Mode``, imports this module.
    """

    SINGLE_MODEL_TEST = "single_model_test"
    """``TrainingEvaluationInputDTO``: one trained model and its labelled test data (training pipeline)."""

    CROSS_VALIDATION_FOLDS = "cross_validation_folds"
    """``CrossValidationEvaluationInputDTO``: one model per fold and the folds (benchmark pipeline)."""

    EXPERIMENT_DATA = "experiment_data"
    """``ExperimentEvaluationInputDTO``: a loaded model and data that may lack labels (experiment pipeline)."""


class TrainingEvaluationConfig(AStageConfig):
    evaluated_input: ClassVar[EvaluationInput] = EvaluationInput.SINGLE_MODEL_TEST

    backend: Literal["training"]
    metrics: list[str]

    @field_validator("metrics")
    @classmethod
    def validate_metrics(cls, v: list[str]) -> list[str]:
        """Validates that all metrics are supported by scikit-learn."""
        valid_names = get_scorer_names()
        for metric in v:
            if metric not in valid_names:
                raise ValueError(f"Metric '{metric}' is not a valid scikit-learn scorer name. Valid options are: {valid_names}")
        return v


class ExperimentEvaluationConfig(AStageConfig):
    evaluated_input: ClassVar[EvaluationInput] = EvaluationInput.EXPERIMENT_DATA

    backend: Literal["experiment"]
    metrics: list[str]

    @field_validator("metrics")
    @classmethod
    def validate_metrics(cls, v: list[str]) -> list[str]:
        """Validates that all metrics are supported by scikit-learn."""
        valid_names = get_scorer_names()
        for metric in v:
            if metric not in valid_names:
                raise ValueError(f"Metric '{metric}' is not a valid scikit-learn scorer name. Valid options are: {valid_names}")
        return v


class CrossValidationEvaluationConfig(AStageConfig):
    evaluated_input: ClassVar[EvaluationInput] = EvaluationInput.CROSS_VALIDATION_FOLDS

    backend: Literal["cross_validation"]
    metrics: list[str]

    @field_validator("metrics")
    @classmethod
    def validate_metrics(cls, v: list[str]) -> list[str]:
        """Validates that all metrics are supported by scikit-learn."""
        valid_names = get_scorer_names()
        for metric in v:
            if metric not in valid_names:
                raise ValueError(f"Metric '{metric}' is not a valid scikit-learn scorer name. Valid options are: {valid_names}")
        return v
