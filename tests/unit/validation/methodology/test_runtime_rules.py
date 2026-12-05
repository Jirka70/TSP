"""Unit tests of the runtime methodology rules (checkpoints, checks and the runtime guard)."""

import json
from pathlib import Path

import mne
import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from src.types.dto.config.experiment_config import ExperimentConfig, Mode
from src.types.dto.config.protocol_config import EvaluationScheme, RigorLevel
from src.types.dto.epoch_preprocessing.epoch_preprocessed_dto import EpochPreprocessedDTO
from src.types.dto.evaluation.evaluation_input_dto import ExperimentEvaluationInputDTO, TrainingEvaluationInputDTO
from src.types.dto.load.recording import RecordingDTO
from src.types.dto.split.dataset_split_dto import DatasetSplitDTO, FoldDTO
from src.validation.config_validator import ExperimentConfigValidator
from src.validation.methodology.check_registry import get_check
from src.validation.methodology.methodology_report import REPORT_FILE_NAMES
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
) -> ExperimentConfig:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        hydra_config = compose(config_name="test/methodology/F_correct_cross_session")
    validation_result = ExperimentConfigValidator().validate(hydra_config)
    assert validation_result.is_valid
    config = validation_result.config
    protocol = config.protocol.model_copy(update={"evaluation_scheme": scheme, "rigor": rigor})
    return config.model_copy(update={"protocol": protocol, "output_dir": str(output_dir)})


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
        "EVAL-101": RuntimeCheckpoint.BEFORE_EVALUATION,
        "PRE-101": RuntimeCheckpoint.BEFORE_SPLIT,
        "PRE-102": RuntimeCheckpoint.BEFORE_SPLIT,
        "PRE-103": RuntimeCheckpoint.BEFORE_SPLIT,
        "STAT-101": RuntimeCheckpoint.BEFORE_AUGMENTATION,
        "SEL-101": RuntimeCheckpoint.BEFORE_AUGMENTATION,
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
    assert sorted(evaluated_rule_ids) == ["PRE-101", "PRE-102", "PRE-103", "PROT-102"]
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


def mne_recording(
    subject: int,
    channel_names: list[str] | None = None,
    sampling_frequency: float = 100.0,
    time_sample_count: int = 50,
    epoch_count: int = 4,
) -> RecordingDTO:
    channel_names = channel_names or ["C3", "Cz", "C4", "Pz"]
    info = mne.create_info(channel_names, sampling_frequency, "eeg")
    signal = np.zeros((epoch_count, len(channel_names), time_sample_count))
    labels = [1 + epoch_index % 2 for epoch_index in range(epoch_count)]
    events = np.column_stack([np.arange(epoch_count) * 1000, np.zeros(epoch_count, dtype=int), labels])
    epochs = mne.EpochsArray(signal, info, events=events, event_id={"left": 1, "right": 2}, verbose=False)
    return RecordingDTO(
        data=epochs,
        dataset_name="BNCI2014_001",
        subject_id=subject,
        session_id="0train",
        run_id="0",
    )


def with_estimator(config: ExperimentConfig, estimator: str) -> ExperimentConfig:
    parameters = {**config.model.parameters, "estimator": estimator}
    return config.model_copy(update={"model": config.model.model_copy(update={"parameters": parameters})})


def test_different_channel_order_is_reported(tmp_path: Path) -> None:
    config = load_config(EvaluationScheme.CROSS_SESSION, tmp_path)
    loaded_data = epochs(mne_recording(1), mne_recording(2, channel_names=["Cz", "C3", "C4", "Pz"]))

    violations = violations_at(config, RuntimeCheckpoint.BEFORE_SPLIT, loaded_data)

    assert violations.get("PRE-101") == ["data.channels"]


def test_same_signal_layout_passes(tmp_path: Path) -> None:
    config = load_config(EvaluationScheme.CROSS_SESSION, tmp_path)
    loaded_data = epochs(mne_recording(1), mne_recording(2))

    assert "PRE-101" not in violations_at(config, RuntimeCheckpoint.BEFORE_SPLIT, loaded_data)


def test_heavy_epoch_cleaning_is_reported_and_ignored_events_do_not_count(tmp_path: Path) -> None:
    config = load_config(EvaluationScheme.CROSS_SESSION, tmp_path)
    heavily_cleaned = mne_recording(1, epoch_count=8)
    heavily_cleaned.data.drop([0, 1, 2, 3, 4], reason="AUTOREJECT", verbose=False)
    ignored_events_only = mne_recording(2, epoch_count=8)
    ignored_events_only.data.drop([0, 1, 2, 3, 4], reason="IGNORED", verbose=False)

    report = MethodologyValidator.from_file().validate_runtime(
        config,
        RuntimeCheckpoint.BEFORE_SPLIT,
        epochs(heavily_cleaned, ignored_events_only),
    )

    cleaning_violations = [violation for violation in report.violations if violation.rule.id == "PRE-102"]
    assert len(cleaning_violations) == 1
    assert "subject=1" in cleaning_violations[0].detail
    assert "subject=2" not in cleaning_violations[0].detail
    assert cleaning_violations[0].action == RuleAction.WARN


def test_unregularized_covariance_of_short_epochs_is_reported(tmp_path: Path) -> None:
    config = with_estimator(load_config(EvaluationScheme.CROSS_SESSION, tmp_path), "scm")
    loaded_data = epochs(mne_recording(1, time_sample_count=3))

    violations = violations_at(config, RuntimeCheckpoint.BEFORE_SPLIT, loaded_data)

    assert violations.get("PRE-103") == ["model.parameters.estimator"]


def test_regularized_covariance_of_short_epochs_passes(tmp_path: Path) -> None:
    config = with_estimator(load_config(EvaluationScheme.CROSS_SESSION, tmp_path), "oas")
    loaded_data = epochs(mne_recording(1, time_sample_count=3))

    assert "PRE-103" not in violations_at(config, RuntimeCheckpoint.BEFORE_SPLIT, loaded_data)


def test_class_with_few_training_epochs_is_reported_per_fold(tmp_path: Path) -> None:
    config = load_config(EvaluationScheme.CROSS_SESSION, tmp_path)
    enough_epochs = recording(1, labels=[1] * 10 + [2] * 10)
    few_epochs_of_class_2 = recording(1, labels=[1] * 10 + [2] * 3)
    folds = [
        FoldDTO(fold_idx=0, train_data=epochs(enough_epochs), test_data=epochs(recording(2))),
        FoldDTO(fold_idx=1, train_data=epochs(few_epochs_of_class_2), test_data=epochs(recording(2))),
    ]

    violations = violations_at(config, RuntimeCheckpoint.BEFORE_AUGMENTATION, DatasetSplitDTO(folds=folds))

    assert violations.get("STAT-101") == ["fold 1.train"]


def test_validation_without_a_training_class_is_reported(tmp_path: Path) -> None:
    config = load_config(EvaluationScheme.CROSS_SESSION, tmp_path).model_copy(update={"mode": Mode.TRAINING})
    split = DatasetSplitDTO(
        train=epochs(recording(1, labels=[1] * 10 + [2] * 10)),
        validation=epochs(recording(1, labels=[1, 1])),
        test=epochs(recording(2, labels=[1, 2])),
    )

    violations = violations_at(config, RuntimeCheckpoint.BEFORE_AUGMENTATION, split)

    assert violations.get("SEL-101") == ["split.validation"]


def test_split_without_validation_is_not_reported_for_missing_classes(tmp_path: Path) -> None:
    config = load_config(EvaluationScheme.CROSS_SESSION, tmp_path).model_copy(update={"mode": Mode.TRAINING})
    split = DatasetSplitDTO(train=epochs(recording(1, labels=[1] * 10 + [2] * 10)), test=epochs(recording(2)))

    assert "SEL-101" not in violations_at(config, RuntimeCheckpoint.BEFORE_AUGMENTATION, split)
