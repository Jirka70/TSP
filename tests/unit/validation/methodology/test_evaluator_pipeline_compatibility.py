"""Unit tests of PROT-007: the evaluator must read the evaluation input the pipeline mode passes."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar, Literal, get_args

import pytest
from hydra import compose, initialize_config_dir
from pydantic import Field

from src.types.dto.config.astageconfig import AStageConfig
from src.types.dto.config.evaluation_config import EvaluationInput
from src.types.dto.config.experiment_config import ExperimentConfig
from src.validation.config_validator import ExperimentConfigValidator
from src.validation.methodology.methodology_validator import MethodologyValidator
from src.validation.methodology.rule_model import RuleAction

PROJECT_ROOT = Path(__file__).resolve().parents[4]
CONFIG_DIR = PROJECT_ROOT / "configs"


class CustomTrainingEvaluationConfig(AStageConfig):
    """A second evaluator for the training pipeline added later: it only declares its input."""

    evaluated_input: ClassVar[EvaluationInput] = EvaluationInput.SINGLE_MODEL_TEST

    backend: Literal["custom_training"] = "custom_training"
    metrics: list[str] = Field(default_factory=lambda: ["accuracy"])


def load_config(overrides: list[str]) -> ExperimentConfig:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        hydra_config = compose(config_name="test/smoke/synthetic/training_ml", overrides=overrides)
    validation_result = ExperimentConfigValidator().validate(hydra_config)
    assert validation_result.is_valid
    return validation_result.config


def evaluator_compatibility_violations(config: ExperimentConfig) -> list[tuple[RuleAction, str | None, str]]:
    report = MethodologyValidator.from_file().validate(config)
    return [
        (violation.action, violation.location, violation.detail)
        for violation in report.violations
        if violation.rule.id == "PROT-007"
    ]


@pytest.mark.parametrize("evaluation_config_class", get_args(ExperimentConfig.model_fields["evaluation"].annotation))
def test_every_evaluation_config_declares_its_input(evaluation_config_class: type) -> None:
    assert isinstance(evaluation_config_class.evaluated_input, EvaluationInput)


def test_training_pipeline_rejects_experiment_evaluator() -> None:
    config = load_config(["evaluation=experiment"])

    ((action, location, detail),) = evaluator_compatibility_violations(config)

    assert action == RuleAction.ERROR
    assert location == "evaluation.backend"
    assert "'training' pipeline passes 'single_model_test'" in detail
    assert "evaluation 'experiment' reads 'experiment_data'" in detail


@pytest.mark.parametrize(
    ("overrides", "expected_detail"),
    [
        (
            ["mode=benchmark", "split=cross_validation/moabb_within_session", "evaluation=training"],
            "'benchmark' pipeline passes 'cross_validation_folds'",
        ),
        (
            ["mode=experiment", "save_artifacts.backend=experiment", "evaluation=cross_validation"],
            "'experiment' pipeline passes 'experiment_data'",
        ),
    ],
)
def test_other_pipelines_reject_foreign_evaluator(overrides: list[str], expected_detail: str) -> None:
    ((action, _, detail),) = evaluator_compatibility_violations(load_config(overrides))

    assert action == RuleAction.ERROR
    assert expected_detail in detail


@pytest.mark.parametrize(
    "overrides",
    [
        [],
        ["mode=benchmark", "split=cross_validation/moabb_within_session", "evaluation=cross_validation"],
        ["mode=experiment", "save_artifacts.backend=experiment", "evaluation=experiment"],
    ],
)
def test_matching_evaluator_is_accepted(overrides: list[str]) -> None:
    assert evaluator_compatibility_violations(load_config(overrides)) == []


# The custom config is not a member of the evaluation union, so dumping the config for `when` rules warns.
@pytest.mark.filterwarnings("ignore:Pydantic serializer warnings:UserWarning")
def test_new_evaluator_needs_no_rule_change() -> None:
    config = load_config([]).model_copy(update={"evaluation": CustomTrainingEvaluationConfig()})

    assert evaluator_compatibility_violations(config) == []
