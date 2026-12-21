"""Unit tests of the runtime methodology rules (checkpoints, checks and the runtime guard)."""

import json
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from src.types.dto.config.experiment_config import ExperimentConfig
from src.types.dto.config.protocol_config import EvaluationScheme, RigorLevel
from src.types.dto.epoch_preprocessing.epoch_preprocessed_dto import EpochPreprocessedDTO
from src.types.dto.evaluation.evaluation_input_dto import ExperimentEvaluationInputDTO, TrainingEvaluationInputDTO
from src.types.dto.load.recording import RecordingDTO
from src.types.dto.split.dataset_split_dto import DatasetSplitDTO, FoldDTO
from src.validation.config_validator import ExperimentConfigValidator
from src.validation.methodology.check_registry import get_check
from src.validation.methodology.methodology_report import REPORT_FILE_NAMES, MethodologyReport, RuleViolation
from src.validation.methodology.methodology_validator import MethodologyValidator
from src.validation.methodology.rule_loader import DEFAULT_RULES_PATH, RulesCatalogError, load_rules_catalog
from src.validation.methodology.rule_model import RuleAction, RulePhase, RuntimeCheckpoint
from src.validation.methodology.runtime_methodology_guard import MethodologyViolationError, RuntimeMethodologyGuard

PROJECT_ROOT = Path(__file__).resolve().parents[4]
CONFIG_DIR = PROJECT_ROOT / "configs"


def load_config(
    scheme: EvaluationScheme,
    output_dir: Path,
    rigor: RigorLevel = RigorLevel.STANDARD,
    *,
    config_name: str = "test/methodology/F_correct_cross_session",
    overrides: list[str] | None = None,
) -> ExperimentConfig:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        hydra_config = compose(config_name=config_name, overrides=overrides)
    validation_result = ExperimentConfigValidator().validate(hydra_config)
    assert validation_result.is_valid
    config = validation_result.config
    protocol = config.protocol.model_copy(update={"evaluation_scheme": scheme, "rigor": rigor})
    return config.model_copy(update={"protocol": protocol, "output_dir": str(output_dir)})


@pytest.fixture
def eegnet_config(tmp_path: Path) -> ExperimentConfig:
    return load_config(
        EvaluationScheme.WITHIN_SESSION,
        tmp_path,
        RigorLevel.PUBLICATION,
        config_name="test/smoke/synthetic/training_dl_final_only",
        overrides=["model.n_classes=3"],
    )


def recording(subject: int, session: str = "0train", labels: list[int] | None = None) -> RecordingDTO:
    metadata = {} if labels is None else {"labels": labels}
    return RecordingDTO(
        data=None,
        dataset_name="BNCI2014_001",
        subject_id=subject,
        session_id=session,
        run_id="0",
        metadata=metadata,
    )


def epochs(*recordings: RecordingDTO) -> EpochPreprocessedDTO:
    return EpochPreprocessedDTO(data=list(recordings))


def violations_at(
    config: ExperimentConfig,
    checkpoint: RuntimeCheckpoint,
    data: object,
) -> dict[str, list[str | None]]:
    report = MethodologyValidator.from_file().validate_runtime(config, checkpoint, data)
    locations_by_rule: dict[str, list[str | None]] = {}
    for violation in report.violations:
        locations_by_rule.setdefault(violation.rule.id, []).append(violation.location)
    return locations_by_rule


def violations_of_rule(report: MethodologyReport, rule_id: str) -> list[RuleViolation]:
    """Violations of one rule; the partial splits of these tests also trigger the split rules."""
    return [violation for violation in report.violations if violation.rule.id == rule_id]


def test_runtime_rules_are_bound_to_checkpoints() -> None:
    catalog = load_rules_catalog(DEFAULT_RULES_PATH)
    checkpoint_by_rule = {
        rule.id: get_check(rule.check).checkpoint
        for rule in catalog.rules
        if rule.phase == RulePhase.RUNTIME and rule.check is not None
    }

    assert checkpoint_by_rule == {
        "PROT-102": RuntimeCheckpoint.BEFORE_SPLIT,
        "PROT-101": RuntimeCheckpoint.BEFORE_AUGMENTATION,
        "PROT-103": RuntimeCheckpoint.BEFORE_AUGMENTATION,
        "PROT-104": RuntimeCheckpoint.BEFORE_AUGMENTATION,
        "SEL-102": RuntimeCheckpoint.BEFORE_AUGMENTATION,
        "AUG-103": RuntimeCheckpoint.BEFORE_AUGMENTATION,
        "AUG-101": RuntimeCheckpoint.AFTER_AUGMENTATION,
        "AUG-102": RuntimeCheckpoint.AFTER_AUGMENTATION,
        "SEL-101": RuntimeCheckpoint.BEFORE_AUGMENTATION,
        "EVAL-101": RuntimeCheckpoint.BEFORE_EVALUATION,
        "EVAL-102": RuntimeCheckpoint.BEFORE_AUGMENTATION,
    }


def test_static_rule_with_runtime_check_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "rules_runtime.yaml"
    path.write_text(
        "rules:\n  - {id: X-1, title: t, certainty: proven, check: groups_disjoint_for_protocol}\n",
        encoding="utf-8",
    )

    with pytest.raises(RulesCatalogError, match="is 'static' but check"):
        load_rules_catalog(path)


def test_subject_in_train_and_test_is_reported_for_cross_subject(tmp_path: Path) -> None:
    config = load_config(EvaluationScheme.CROSS_SUBJECT, tmp_path)
    split = DatasetSplitDTO(
        train=epochs(recording(1), recording(2)),
        validation=epochs(recording(3)),
        test=epochs(recording(3), recording(4)),
    )

    violations = violations_at(config, RuntimeCheckpoint.BEFORE_AUGMENTATION, split)

    assert violations == {"PROT-101": ["split.test"]}


def test_disjoint_subjects_pass_for_cross_subject(tmp_path: Path) -> None:
    config = load_config(EvaluationScheme.CROSS_SUBJECT, tmp_path)
    split = DatasetSplitDTO(train=epochs(recording(1), recording(2)), test=epochs(recording(3)))

    assert violations_at(config, RuntimeCheckpoint.BEFORE_AUGMENTATION, split) == {}


def test_every_fold_is_checked(tmp_path: Path) -> None:
    config = load_config(EvaluationScheme.CROSS_SUBJECT, tmp_path)
    folds = [
        FoldDTO(fold_idx=0, train_data=epochs(recording(1)), test_data=epochs(recording(2))),
        FoldDTO(fold_idx=1, train_data=epochs(recording(1), recording(2)), test_data=epochs(recording(2))),
    ]

    violations = violations_at(config, RuntimeCheckpoint.BEFORE_AUGMENTATION, DatasetSplitDTO(folds=folds))

    assert violations == {"PROT-101": ["fold 1.test"]}


def test_raw_augmented_copy_counts_as_its_original_session(tmp_path: Path) -> None:
    config = load_config(EvaluationScheme.CROSS_SESSION, tmp_path)
    split = DatasetSplitDTO(
        train=epochs(recording(1, "0train"), recording(1, "1test_0raw_augmented")),
        test=epochs(recording(1, "1test")),
    )

    violations = violations_at(config, RuntimeCheckpoint.BEFORE_AUGMENTATION, split)

    assert violations == {"PROT-101": ["split.test"]}


def test_within_session_scheme_is_not_checked_for_shared_groups(tmp_path: Path) -> None:
    config = load_config(EvaluationScheme.WITHIN_SESSION, tmp_path)
    split = DatasetSplitDTO(train=epochs(recording(1)), test=epochs(recording(1)))

    assert violations_at(config, RuntimeCheckpoint.BEFORE_AUGMENTATION, split) == {}


@pytest.mark.parametrize("majority_count", [79, 80, 100])
def test_eegnet_validation_majority_threshold(eegnet_config: ExperimentConfig, majority_count: int) -> None:
    second_recording_labels = [0] * (majority_count - 40) + [1] * (100 - majority_count)
    validation = epochs(recording(1, labels=[0] * 40), recording(2, labels=second_recording_labels))
    report = MethodologyValidator.from_file().validate_runtime(
        eegnet_config, RuntimeCheckpoint.BEFORE_AUGMENTATION, DatasetSplitDTO(validation=validation)
    )

    selection_violations = violations_of_rule(report, "SEL-101")
    if majority_count == 79:
        assert selection_violations == []
        return
    (violation,) = selection_violations
    assert violation.action == RuleAction.WARN
    assert violation.location == "split.validation"
    assert f"0={majority_count}" in violation.detail
    assert f"{majority_count}.0% validation accuracy" in violation.detail


def test_eegnet_validation_threshold_can_be_changed_in_yaml(eegnet_config: ExperimentConfig, tmp_path: Path) -> None:
    rules_path = tmp_path / "rules_runtime.yaml"
    rules = (DEFAULT_RULES_PATH / rules_path.name).read_text(encoding="utf-8")
    rules_path.write_text(rules.replace("min_majority_fraction: 0.80", "min_majority_fraction: 0.75"), encoding="utf-8")
    split = DatasetSplitDTO(validation=epochs(recording(1, labels=[0] * 79 + [1] * 21)))

    report = MethodologyValidator.from_file(rules_path).validate_runtime(
        eegnet_config, RuntimeCheckpoint.BEFORE_AUGMENTATION, split
    )
    assert len(violations_of_rule(report, "SEL-101")) == 1


def test_eegnet_validation_imbalance_does_not_apply_to_a_single_epoch(tmp_path: Path) -> None:
    config = load_config(
        EvaluationScheme.WITHIN_SESSION,
        tmp_path,
        config_name="test/smoke/synthetic/training_dl_final_only",
        overrides=["model.training.epochs=1"],
    )
    split = DatasetSplitDTO(validation=epochs(recording(1, labels=[0])))
    assert "SEL-101" not in violations_at(config, RuntimeCheckpoint.BEFORE_AUGMENTATION, split)


def test_eegnet_validation_imbalance_skips_incomplete_labels(eegnet_config: ExperimentConfig) -> None:
    split = DatasetSplitDTO(validation=epochs(recording(1, labels=[0]), recording(2)))
    assert "SEL-101" not in violations_at(eegnet_config, RuntimeCheckpoint.BEFORE_AUGMENTATION, split)


@pytest.mark.parametrize("test_labels", [[3, 7], [3, 7, 9], [3], None])
def test_eegnet_reports_missing_classes_for_multiclass_test_data(
    eegnet_config: ExperimentConfig, test_labels: list[int] | None
) -> None:
    split = DatasetSplitDTO(
        train=epochs(recording(1, labels=[3, 7, 9])),
        test=epochs(recording(2, labels=test_labels)),
    )
    report = MethodologyValidator.from_file().validate_runtime(
        eegnet_config, RuntimeCheckpoint.BEFORE_AUGMENTATION, split
    )

    test_class_violations = violations_of_rule(report, "EVAL-102")
    if test_labels != [3, 7]:
        assert test_class_violations == []
        return
    (violation,) = test_class_violations
    assert violation.action == RuleAction.WARN
    assert violation.location == "split.test"
    assert "training classes [9]" in violation.detail


def test_eegnet_rules_skip_sklearn_training(tmp_path: Path) -> None:
    config = load_config(EvaluationScheme.WITHIN_SESSION, tmp_path, config_name="test/smoke/synthetic/training_ml")
    split = DatasetSplitDTO(
        train=epochs(recording(1, labels=[3, 7, 9])),
        validation=epochs(recording(2, labels=[3])),
        test=epochs(recording(3, labels=[3, 7])),
    )
    violated_rule_ids = violations_at(config, RuntimeCheckpoint.BEFORE_AUGMENTATION, split).keys()
    assert violated_rule_ids.isdisjoint({"SEL-101", "SEL-102", "EVAL-102"})


def test_single_subject_in_loaded_data_is_reported_for_cross_subject(tmp_path: Path) -> None:
    config = load_config(EvaluationScheme.CROSS_SUBJECT, tmp_path)

    violations = violations_at(config, RuntimeCheckpoint.BEFORE_SPLIT, epochs(recording(1), recording(1)))

    assert violations == {"PROT-102": ["data.subject_id"]}


def test_subject_with_one_session_is_reported_for_cross_session(tmp_path: Path) -> None:
    config = load_config(EvaluationScheme.CROSS_SESSION, tmp_path)
    loaded_data = epochs(
        recording(1, "0train"),
        recording(1, "1test"),
        recording(2, "0train"),
        recording(2, "0train_0raw_augmented"),
    )

    report = MethodologyValidator.from_file().validate_runtime(config, RuntimeCheckpoint.BEFORE_SPLIT, loaded_data)

    assert [violation.rule.id for violation in report.violations] == ["PROT-102"]
    assert "subject(s) 2." in report.violations[0].detail


def test_single_class_test_data_is_reported(tmp_path: Path) -> None:
    config = load_config(EvaluationScheme.CROSS_SESSION, tmp_path)
    evaluation_input = TrainingEvaluationInputDTO(
        config=None,
        trained_model=None,
        test_data=epochs(recording(1, labels=[2, 2]), recording(2, labels=[2])),
    )

    violations = violations_at(config, RuntimeCheckpoint.BEFORE_EVALUATION, evaluation_input)

    assert violations == {"EVAL-101": ["test"]}


def test_unlabelled_experiment_data_are_not_reported(tmp_path: Path) -> None:
    config = load_config(EvaluationScheme.CROSS_SESSION, tmp_path)
    evaluation_input = ExperimentEvaluationInputDTO(config=None, trained_model=None, data=epochs(recording(1)))

    assert violations_at(config, RuntimeCheckpoint.BEFORE_EVALUATION, evaluation_input) == {}


def test_runtime_validation_evaluates_only_rules_of_the_checkpoint(tmp_path: Path) -> None:
    config = load_config(EvaluationScheme.CROSS_SUBJECT, tmp_path)
    loaded_data = epochs(recording(1), recording(2))

    report = MethodologyValidator.from_file().validate_runtime(config, RuntimeCheckpoint.BEFORE_SPLIT, loaded_data)

    evaluated_rule_ids = report.passed_rules + [skipped.rule_id for skipped in report.skipped_rules]
    assert evaluated_rule_ids == ["PROT-102"]
    assert report.checkpoints == [RuntimeCheckpoint.BEFORE_SPLIT]


def test_guard_stops_run_and_saves_runtime_report(tmp_path: Path) -> None:
    config = load_config(EvaluationScheme.CROSS_SUBJECT, tmp_path)
    guard = RuntimeMethodologyGuard(MethodologyValidator.from_file(), config)
    split = DatasetSplitDTO(train=epochs(recording(1), recording(2)), test=epochs(recording(2)))

    guard.check(RuntimeCheckpoint.BEFORE_SPLIT, epochs(recording(1), recording(2)))
    with pytest.raises(MethodologyViolationError) as error_info:
        guard.check(RuntimeCheckpoint.BEFORE_AUGMENTATION, split)

    saved_report = json.loads(error_info.value.report_path.read_text(encoding="utf-8"))
    assert error_info.value.report_path == tmp_path / REPORT_FILE_NAMES[RulePhase.RUNTIME]
    assert saved_report["phase"] == "runtime"
    assert saved_report["is_valid"] is False
    assert saved_report["checkpoints"] == ["before_split", "before_augmentation"]
    assert [violation["checkpoint"] for violation in saved_report["violations"]] == ["before_augmentation"]
    assert not (tmp_path / REPORT_FILE_NAMES[RulePhase.STATIC]).exists()


def test_guard_continues_when_violation_does_not_block(tmp_path: Path) -> None:
    config = load_config(EvaluationScheme.CROSS_SUBJECT, tmp_path, rigor=RigorLevel.EXPLORATORY)
    guard = RuntimeMethodologyGuard(MethodologyValidator.from_file(), config)
    split = DatasetSplitDTO(train=epochs(recording(1)), test=epochs(recording(1)))

    guard.check(RuntimeCheckpoint.BEFORE_AUGMENTATION, split)

    saved_report = json.loads((tmp_path / REPORT_FILE_NAMES[RulePhase.RUNTIME]).read_text(encoding="utf-8"))
    assert saved_report["is_valid"] is True
    assert [violation["action"] for violation in saved_report["violations"]] == [RuleAction.WARN.value]


def test_disabled_guard_evaluates_nothing(tmp_path: Path) -> None:
    config = load_config(EvaluationScheme.CROSS_SUBJECT, tmp_path)
    guard = RuntimeMethodologyGuard.disabled(config)
    split = DatasetSplitDTO(train=epochs(recording(1)), test=epochs(recording(1)))

    guard.check(RuntimeCheckpoint.BEFORE_AUGMENTATION, split)

    assert not (tmp_path / REPORT_FILE_NAMES[RulePhase.RUNTIME]).exists()
