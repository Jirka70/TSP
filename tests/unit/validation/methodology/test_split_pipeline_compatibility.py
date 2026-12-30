"""Unit tests of PROT-006: the splitter must produce the partitions the pipeline mode consumes."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar, Literal, get_args

import pytest
from hydra import compose, initialize_config_dir

from src.types.dto.config.astageconfig import AStageConfig
from src.types.dto.config.experiment_config import ExperimentConfig, Mode
from src.types.dto.config.split_config import SplitConfig, SplitLayout
from src.validation.config_validator import ExperimentConfigValidator
from src.validation.methodology.methodology_validator import MethodologyValidator
from src.validation.methodology.rule_model import RuleAction

PROJECT_ROOT = Path(__file__).resolve().parents[4]
CONFIG_DIR = PROJECT_ROOT / "configs"


class CustomFoldSplitConfig(AStageConfig):
    """A splitter added later: it only declares its layout, the rules are not changed."""

    partition_layout: ClassVar[SplitLayout] = SplitLayout.FOLDS

    backend: Literal["custom_folds"] = "custom_folds"


class CustomTrainValidationTestSplitConfig(AStageConfig):
    """A new train / validation / test splitter without the ratios of the general splitter."""

    partition_layout: ClassVar[SplitLayout] = SplitLayout.TRAIN_VALIDATION_TEST

    backend: Literal["custom_train_validation_test"] = "custom_train_validation_test"


def load_config(
    overrides: list[str],
    config_name: str = "test/smoke/synthetic/training_ml",
) -> ExperimentConfig:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        hydra_config = compose(config_name=config_name, overrides=overrides)
    validation_result = ExperimentConfigValidator().validate(hydra_config)
    assert validation_result.is_valid
    return validation_result.config


def split_compatibility_violations(config: ExperimentConfig) -> list[tuple[RuleAction, str | None, str]]:
    report = MethodologyValidator.from_file().validate(config)
    return [
        (violation.action, violation.location, violation.detail)
        for violation in report.violations
        if violation.rule.id == "PROT-006"
    ]


@pytest.mark.parametrize("split_config_class", get_args(SplitConfig))
def test_every_split_config_declares_its_partition_layout(split_config_class: type) -> None:
    assert isinstance(split_config_class.partition_layout, SplitLayout)


def test_training_mode_rejects_fold_splitter() -> None:
    config = load_config(["split=cross_validation/moabb_within_session"])

    ((action, location, detail),) = split_compatibility_violations(config)

    assert action == RuleAction.ERROR
    assert location == "split.backend"
    assert "'training' pipeline needs a splitter producing 'train_validation_test'" in detail
    assert "split 'moabb_within_session' produces 'folds'" in detail


def test_benchmark_mode_rejects_train_validation_test_splitter() -> None:
    config = load_config(["mode=benchmark", "evaluation=cross_validation"])

    ((action, _, detail),) = split_compatibility_violations(config)

    assert action == RuleAction.ERROR
    assert "split 'general' produces 'train_validation_test'" in detail


@pytest.mark.parametrize(
    "overrides",
    [
        [],
        ["mode=benchmark", "split=cross_validation/moabb_within_session", "evaluation=cross_validation"],
        ["mode=experiment", "split=cross_validation/moabb_within_session"],
    ],
)
def test_compatible_or_unused_splitter_is_accepted(overrides: list[str]) -> None:
    assert split_compatibility_violations(load_config(overrides)) == []


# The custom config is not a member of the SplitConfig union, so dumping the config for `when` rules warns.
@pytest.mark.filterwarnings("ignore:Pydantic serializer warnings:UserWarning")
@pytest.mark.parametrize(("mode", "is_rejected"), [(Mode.BENCHMARK, False), (Mode.TRAINING, True)])
def test_new_splitter_needs_no_rule_change(mode: Mode, is_rejected: bool) -> None:
    config = load_config(["evaluation=cross_validation"]).model_copy(
        update={"mode": mode, "split": CustomFoldSplitConfig()}
    )

    violations = split_compatibility_violations(config)

    assert len(violations) == int(is_rejected)


# The custom config is not a member of the SplitConfig union, so dumping the config for `when` rules warns.
@pytest.mark.filterwarnings("ignore:Pydantic serializer warnings:UserWarning")
def test_eegnet_accepts_new_train_validation_test_splitter() -> None:
    config = load_config([], config_name="test/smoke/synthetic/training_dl_final_only").model_copy(
        update={"split": CustomTrainValidationTestSplitConfig()}
    )

    report = MethodologyValidator.from_file().validate(config)

    assert {"PROT-004", "PROT-006"}.isdisjoint(violation.rule.id for violation in report.violations)
