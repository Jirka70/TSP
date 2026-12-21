"""Unit tests of the runtime rules for the splitter output and the augmentation stage."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import mne
import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from src.impl.augmentation.basic_augmentor import BasicAugmentor
from src.pipeline.context.run_context import RunContext
from src.types.dto.augmentation.augmentation_input_dto import AugmentationInputDTO
from src.types.dto.config.experiment_config import ExperimentConfig
from src.types.dto.config.protocol_config import RigorLevel
from src.types.dto.epoch_preprocessing.epoch_preprocessed_dto import EpochPreprocessedDTO
from src.types.dto.load.recording import RecordingDTO
from src.types.dto.split.dataset_split_dto import DatasetSplitDTO, FoldDTO
from src.validation.config_validator import ExperimentConfigValidator
from src.validation.methodology.augmentation_outcome import AugmentationOutcome
from src.validation.methodology.checks.augmentation_runtime_checks import partition_signal_standard_deviation
from src.validation.methodology.methodology_report import REPORT_FILE_NAMES, MethodologyReport, RuleViolation
from src.validation.methodology.methodology_validator import MethodologyValidator
from src.validation.methodology.rule_loader import DEFAULT_RULES_PATH
from src.validation.methodology.rule_model import RuleAction, RulePhase, RuntimeCheckpoint
from src.validation.methodology.runtime_methodology_guard import MethodologyViolationError, RuntimeMethodologyGuard

PROJECT_ROOT = Path(__file__).resolve().parents[4]
CONFIG_DIR = PROJECT_ROOT / "configs"
EEGNET_TRAINING_CONFIG = "test/smoke/synthetic/training_dl_final_only"
SKLEARN_TRAINING_CONFIG = "test/smoke/synthetic/training_ml"
BENCHMARK_CONFIG = "test/methodology/F_correct_cross_session"
BASIC_AUGMENTATION_OVERRIDES = ["augmentation=basic", "augmentation.time_shift.max_samples=0"]


def load_config(
    config_name: str,
    output_dir: Path,
    rigor: RigorLevel = RigorLevel.STANDARD,
    overrides: list[str] | None = None,
) -> ExperimentConfig:
    """Validated experiment config with the given rigor, writing reports into ``output_dir``."""
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        hydra_config = compose(config_name=config_name, overrides=overrides)
    validation_result = ExperimentConfigValidator().validate(hydra_config)
    assert validation_result.is_valid
    config = validation_result.config
    protocol = config.protocol.model_copy(update={"rigor": rigor})
    return config.model_copy(update={"protocol": protocol, "output_dir": str(output_dir)})


def labelled_recording(labels: list[int], subject: int = 1) -> RecordingDTO:
    """Recording known only by its labels, as the splitters store them in ``metadata['labels']``."""
    return RecordingDTO(
        data=None,
        dataset_name="BNCI2014_001",
        subject_id=subject,
        session_id="0train",
        run_id="0",
        metadata={"labels": labels},
    )


def signal_recording(signal: np.ndarray | mne.BaseEpochs, labels: list[int], subject: int = 1) -> RecordingDTO:
    """Recording with a NumPy signal of shape (epochs, channels, samples) and one label per epoch."""
    return RecordingDTO(
        data=signal,
        dataset_name="BNCI2014_001",
        subject_id=subject,
        session_id="0train",
        run_id="0",
        metadata={"labels": np.asarray(labels)},
    )


def epochs(*recordings: RecordingDTO) -> EpochPreprocessedDTO:
    return EpochPreprocessedDTO(data=list(recordings))


def partition_with_epochs(epoch_count: int, subject: int = 1) -> EpochPreprocessedDTO:
    """Partition with ``epoch_count`` epochs alternating between classes 0 and 1."""
    return epochs(labelled_recording([epoch_index % 2 for epoch_index in range(epoch_count)], subject))


def random_signal(epoch_count: int, standard_deviation: float, seed: int = 0) -> np.ndarray:
    random_generator = np.random.default_rng(seed)
    return random_generator.normal(0.0, standard_deviation, size=(epoch_count, 2, 16))


def validate_runtime(config: ExperimentConfig, checkpoint: RuntimeCheckpoint, data: object) -> MethodologyReport:
    return MethodologyValidator.from_file().validate_runtime(config, checkpoint, data)


def violations_of_rule(report: MethodologyReport, rule_id: str) -> list[RuleViolation]:
    return [violation for violation in report.violations if violation.rule.id == rule_id]


def write_rules_with_replacement(tmp_path: Path, old_text: str, new_text: str) -> Path:
    """Copy of the runtime rules file with one parameter changed."""
    rules_text = (DEFAULT_RULES_PATH / "rules_runtime.yaml").read_text(encoding="utf-8")
    assert old_text in rules_text
    rules_path = tmp_path / "rules_runtime.yaml"
    rules_path.write_text(rules_text.replace(old_text, new_text), encoding="utf-8")
    return rules_path


# --- PROT-103: partition used by the run contains no epochs ---


def test_missing_test_and_validation_are_blocking_for_eegnet(tmp_path: Path) -> None:
    config = load_config(EEGNET_TRAINING_CONFIG, tmp_path)
    split = DatasetSplitDTO(train=partition_with_epochs(10), validation=None, test=epochs())

    report = validate_runtime(config, RuntimeCheckpoint.BEFORE_AUGMENTATION, split)

    empty_partition_violations = violations_of_rule(report, "PROT-103")
    assert [violation.location for violation in empty_partition_violations] == ["split.validation", "split.test"]
    assert {violation.action for violation in empty_partition_violations} == {RuleAction.ERROR}
    assert "configured test ratio is 0.2" in empty_partition_violations[1].detail
    assert not report.is_valid


def test_missing_validation_is_not_reported_for_sklearn(tmp_path: Path) -> None:
    config = load_config(SKLEARN_TRAINING_CONFIG, tmp_path)
    split = DatasetSplitDTO(train=partition_with_epochs(10), validation=None, test=None)

    report = validate_runtime(config, RuntimeCheckpoint.BEFORE_AUGMENTATION, split)

    assert [violation.location for violation in violations_of_rule(report, "PROT-103")] == ["split.test"]


def test_zero_test_ratio_does_not_require_test_data(tmp_path: Path) -> None:
    config = load_config(
        SKLEARN_TRAINING_CONFIG,
        tmp_path,
        overrides=["split.ratios.train=0.9", "split.ratios.test=0.0"],
    )
    split = DatasetSplitDTO(train=partition_with_epochs(9), validation=partition_with_epochs(1))

    assert violations_of_rule(validate_runtime(config, RuntimeCheckpoint.BEFORE_AUGMENTATION, split), "PROT-103") == []


def test_partition_with_unknown_epoch_count_is_not_reported_as_empty(tmp_path: Path) -> None:
    config = load_config(EEGNET_TRAINING_CONFIG, tmp_path)
    unknown_recording = RecordingDTO(
        data=None, dataset_name="BNCI2014_001", subject_id=1, session_id="0", run_id="0", metadata={}
    )
    split = DatasetSplitDTO(
        train=epochs(unknown_recording),
        validation=epochs(unknown_recording),
        test=epochs(unknown_recording),
    )

    report = validate_runtime(config, RuntimeCheckpoint.BEFORE_AUGMENTATION, split)

    assert violations_of_rule(report, "PROT-103") == []
    assert violations_of_rule(report, "PROT-104") == []


def test_empty_fold_partitions_are_reported(tmp_path: Path) -> None:
    config = load_config(BENCHMARK_CONFIG, tmp_path)
    folds = [
        FoldDTO(fold_idx=0, train_data=partition_with_epochs(4, subject=1), test_data=partition_with_epochs(2, 2)),
        FoldDTO(fold_idx=1, train_data=epochs(), test_data=None),
    ]

    report = validate_runtime(config, RuntimeCheckpoint.BEFORE_AUGMENTATION, DatasetSplitDTO(folds=folds))

    locations = [violation.location for violation in violations_of_rule(report, "PROT-103")]
    assert locations == ["fold 1.train", "fold 1.test"]


# --- PROT-104: actual split fractions differ from the configured ratios ---


@pytest.mark.parametrize(
    ("train_count", "validation_count", "test_count", "deviating_names"),
    [
        (70, 10, 20, None),
        (72, 8, 20, None),
        (73, 7, 20, "train, validation"),
        (75, 10, 15, "train, test"),
    ],
)
def test_split_fraction_deviation_limit_is_inclusive(
    tmp_path: Path,
    train_count: int,
    validation_count: int,
    test_count: int,
    deviating_names: str | None,
) -> None:
    config = load_config(EEGNET_TRAINING_CONFIG, tmp_path)
    split = DatasetSplitDTO(
        train=partition_with_epochs(train_count),
        validation=partition_with_epochs(validation_count),
        test=partition_with_epochs(test_count),
    )

    ratio_violations = violations_of_rule(
        validate_runtime(config, RuntimeCheckpoint.BEFORE_AUGMENTATION, split), "PROT-104"
    )

    if deviating_names is None:
        assert ratio_violations == []
        return
    (violation,) = ratio_violations
    assert violation.action == RuleAction.WARN
    assert violation.location == "split"
    assert f"{deviating_names} deviate by more than 2 percentage points" in violation.detail
    assert "configured 70.0%/10.0%/20.0%" in violation.detail


def test_split_fraction_limit_can_be_changed_in_yaml(tmp_path: Path) -> None:
    config = load_config(EEGNET_TRAINING_CONFIG, tmp_path)
    rules_path = write_rules_with_replacement(tmp_path, "max_ratio_deviation: 0.02", "max_ratio_deviation: 0.01")
    split = DatasetSplitDTO(
        train=partition_with_epochs(72),
        validation=partition_with_epochs(8),
        test=partition_with_epochs(20),
    )

    report = MethodologyValidator.from_file(rules_path).validate_runtime(
        config, RuntimeCheckpoint.BEFORE_AUGMENTATION, split
    )

    (violation,) = violations_of_rule(report, "PROT-104")
    assert "72.0%/8.0%/20.0% of 100 epochs" in violation.detail


def test_split_fractions_are_not_checked_for_folds(tmp_path: Path) -> None:
    config = load_config(BENCHMARK_CONFIG, tmp_path, overrides=["mode=training"])
    folds = [FoldDTO(fold_idx=0, train_data=partition_with_epochs(99), test_data=partition_with_epochs(1))]

    report = validate_runtime(config, RuntimeCheckpoint.BEFORE_AUGMENTATION, DatasetSplitDTO(folds=folds))

    assert violations_of_rule(report, "PROT-104") == []


# --- SEL-102: EEGNet validation data omit training classes ---


def test_validation_without_a_training_class_is_reported_for_eegnet(tmp_path: Path) -> None:
    config = load_config(EEGNET_TRAINING_CONFIG, tmp_path, overrides=["model.n_classes=3"])
    split = DatasetSplitDTO(
        train=epochs(labelled_recording([0, 1, 2, 0, 1, 2])),
        validation=epochs(labelled_recording([0, 1])),
    )

    (violation,) = violations_of_rule(validate_runtime(config, RuntimeCheckpoint.BEFORE_AUGMENTATION, split), "SEL-102")

    assert violation.action == RuleAction.WARN
    assert violation.location == "split.validation"
    assert "training classes [2]" in violation.detail


@pytest.mark.parametrize(
    ("config_name", "overrides", "validation_labels"),
    [
        (EEGNET_TRAINING_CONFIG, ["model.n_classes=3"], [0, 1, 2]),
        (EEGNET_TRAINING_CONFIG, ["model.n_classes=3", "model.training.epochs=1"], [0, 1]),
        (SKLEARN_TRAINING_CONFIG, [], [0, 1]),
    ],
)
def test_validation_classes_are_not_reported(
    tmp_path: Path, config_name: str, overrides: list[str], validation_labels: list[int]
) -> None:
    config = load_config(config_name, tmp_path, overrides=overrides)
    split = DatasetSplitDTO(
        train=epochs(labelled_recording([0, 1, 2])),
        validation=epochs(labelled_recording(validation_labels)),
    )

    assert violations_of_rule(validate_runtime(config, RuntimeCheckpoint.BEFORE_AUGMENTATION, split), "SEL-102") == []


# --- AUG-101: augmentation changed validation or test data ---


def test_unchanged_evaluation_data_pass(tmp_path: Path) -> None:
    config = load_config(EEGNET_TRAINING_CONFIG, tmp_path)
    validation = epochs(signal_recording(random_signal(2, 1.0), [0, 1]))
    test = epochs(signal_recording(random_signal(3, 1.0), [0, 1, 0]))
    split = DatasetSplitDTO(train=partition_with_epochs(4), validation=validation, test=test)
    copied_test = epochs(signal_recording(random_signal(3, 1.0), [0, 1, 0]))
    augmented_split = DatasetSplitDTO(train=partition_with_epochs(8), validation=validation, test=copied_test)

    report = validate_runtime(config, RuntimeCheckpoint.AFTER_AUGMENTATION, AugmentationOutcome(split, augmented_split))

    assert violations_of_rule(report, "AUG-101") == []


@pytest.mark.parametrize(
    ("augmented_test", "expected_change"),
    [
        (None, "the partition was removed"),
        (epochs(), "the number of recordings changed from 1 to 0"),
        (epochs(signal_recording(random_signal(2, 1.0), [0, 1])), "recording 0: the number of epochs changed"),
        (epochs(signal_recording(random_signal(3, 1.0), [1, 1, 0])), "recording 0: the class labels changed"),
        (epochs(signal_recording(random_signal(3, 1.0, seed=1), [0, 1, 0])), "recording 0: the signal values"),
    ],
)
def test_changed_test_data_are_blocking(
    tmp_path: Path, augmented_test: EpochPreprocessedDTO | None, expected_change: str
) -> None:
    config = load_config(EEGNET_TRAINING_CONFIG, tmp_path)
    split = DatasetSplitDTO(
        train=partition_with_epochs(4), test=epochs(signal_recording(random_signal(3, 1.0), [0, 1, 0]))
    )
    augmented_split = DatasetSplitDTO(train=partition_with_epochs(8), test=augmented_test)

    report = validate_runtime(config, RuntimeCheckpoint.AFTER_AUGMENTATION, AugmentationOutcome(split, augmented_split))

    (violation,) = violations_of_rule(report, "AUG-101")
    assert violation.action == RuleAction.ERROR
    assert violation.location == "split.test"
    assert expected_change in violation.detail


def test_added_validation_data_are_reported(tmp_path: Path) -> None:
    config = load_config(EEGNET_TRAINING_CONFIG, tmp_path)
    split = DatasetSplitDTO(train=partition_with_epochs(4))
    augmented_split = DatasetSplitDTO(train=partition_with_epochs(8), validation=partition_with_epochs(2))

    report = validate_runtime(config, RuntimeCheckpoint.AFTER_AUGMENTATION, AugmentationOutcome(split, augmented_split))

    (violation,) = violations_of_rule(report, "AUG-101")
    assert violation.location == "split.validation"
    assert "the partition was added" in violation.detail


def test_changed_fold_test_data_are_reported(tmp_path: Path) -> None:
    config = load_config(BENCHMARK_CONFIG, tmp_path)
    original_test = epochs(signal_recording(random_signal(2, 1.0), [0, 1]))
    folds = [
        FoldDTO(fold_idx=0, train_data=partition_with_epochs(4), test_data=original_test),
        FoldDTO(fold_idx=1, train_data=partition_with_epochs(4), test_data=original_test),
    ]
    augmented_folds = [
        FoldDTO(fold_idx=0, train_data=partition_with_epochs(8), test_data=original_test),
        FoldDTO(
            fold_idx=1,
            train_data=partition_with_epochs(8),
            test_data=epochs(signal_recording(random_signal(2, 1.0, seed=2), [0, 1])),
        ),
    ]
    outcome = AugmentationOutcome(DatasetSplitDTO(folds=folds), DatasetSplitDTO(folds=augmented_folds))

    report = validate_runtime(config, RuntimeCheckpoint.AFTER_AUGMENTATION, outcome)

    assert [violation.location for violation in violations_of_rule(report, "AUG-101")] == ["fold 1.test"]


def test_mne_test_data_equal_to_their_eeg_signal_pass(tmp_path: Path) -> None:
    config = load_config(EEGNET_TRAINING_CONFIG, tmp_path)
    eeg_signal = random_signal(3, 1e-5)
    stim_channel = np.zeros((3, 1, eeg_signal.shape[2]))
    info = mne.create_info(["C3", "C4", "STI"], sfreq=128.0, ch_types=["eeg", "eeg", "stim"])
    mne_epochs = mne.EpochsArray(np.concatenate([eeg_signal, stim_channel], axis=1), info, verbose=False)
    mne_test = epochs(signal_recording(mne_epochs, [0, 1, 0]))
    numpy_test = epochs(signal_recording(eeg_signal.copy(), [0, 1, 0]))
    split = DatasetSplitDTO(train=partition_with_epochs(4), test=mne_test)
    augmented_split = DatasetSplitDTO(train=partition_with_epochs(8), test=numpy_test)

    report = validate_runtime(config, RuntimeCheckpoint.AFTER_AUGMENTATION, AugmentationOutcome(split, augmented_split))

    assert violations_of_rule(report, "AUG-101") == []


# --- AUG-102: augmentation did not preserve training class counts ---


@pytest.mark.parametrize(
    ("augmented_labels", "is_reported"),
    [
        ([0, 0, 1], False),
        ([0, 0, 1, 1, 0, 0, 0, 1, 0], False),
        ([0, 0, 1, 0, 1, 1], True),
        ([0, 0, 1, 0], True),
    ],
)
def test_training_class_counts_must_scale_by_one_factor(
    tmp_path: Path, augmented_labels: list[int], is_reported: bool
) -> None:
    config = load_config(EEGNET_TRAINING_CONFIG, tmp_path)
    split = DatasetSplitDTO(train=epochs(labelled_recording([0, 0, 1])))
    augmented_split = DatasetSplitDTO(train=epochs(labelled_recording(augmented_labels)))

    report = validate_runtime(config, RuntimeCheckpoint.AFTER_AUGMENTATION, AugmentationOutcome(split, augmented_split))

    class_count_violations = violations_of_rule(report, "AUG-102")
    assert len(class_count_violations) == int(is_reported)
    if is_reported:
        assert class_count_violations[0].action == RuleAction.ERROR
        assert class_count_violations[0].location == "split.train"
        assert "from 0=2, 1=1 to" in class_count_violations[0].detail


def test_lost_training_labels_are_reported_per_fold(tmp_path: Path) -> None:
    config = load_config(BENCHMARK_CONFIG, tmp_path)
    unlabelled_recording = RecordingDTO(
        data=None, dataset_name="BNCI2014_001", subject_id=1, session_id="0", run_id="0", metadata={}
    )
    folds = [FoldDTO(fold_idx=3, train_data=epochs(labelled_recording([0, 1])), test_data=None)]
    augmented_folds = [FoldDTO(fold_idx=3, train_data=epochs(unlabelled_recording), test_data=None)]
    outcome = AugmentationOutcome(DatasetSplitDTO(folds=folds), DatasetSplitDTO(folds=augmented_folds))

    (violation,) = violations_of_rule(
        validate_runtime(config, RuntimeCheckpoint.AFTER_AUGMENTATION, outcome), "AUG-102"
    )

    assert violation.location == "fold 3.train"
    assert "lack complete integer class labels" in violation.detail


def test_unlabelled_training_data_are_not_checked(tmp_path: Path) -> None:
    config = load_config(EEGNET_TRAINING_CONFIG, tmp_path)
    unlabelled_recording = RecordingDTO(
        data=None, dataset_name="BNCI2014_001", subject_id=1, session_id="0", run_id="0", metadata={}
    )
    split = DatasetSplitDTO(train=epochs(unlabelled_recording))
    augmented_split = DatasetSplitDTO(train=epochs(labelled_recording([0, 0, 0])))

    report = validate_runtime(config, RuntimeCheckpoint.AFTER_AUGMENTATION, AugmentationOutcome(split, augmented_split))

    assert violations_of_rule(report, "AUG-102") == []


def test_basic_augmentor_output_passes_augmentation_rules(tmp_path: Path) -> None:
    config = load_config(EEGNET_TRAINING_CONFIG, tmp_path, overrides=BASIC_AUGMENTATION_OVERRIDES)
    split = DatasetSplitDTO(
        train=epochs(signal_recording(random_signal(6, 1e-5), [0, 1, 2, 0, 1, 1])),
        validation=epochs(signal_recording(random_signal(2, 1e-5, seed=1), [0, 1])),
        test=epochs(signal_recording(random_signal(3, 1e-5, seed=2), [0, 1, 2])),
    )
    run_context = Mock(spec=RunContext, logger=Mock())

    augmentation_result = BasicAugmentor().run(AugmentationInputDTO(config.augmentation, split), run_context)
    report = validate_runtime(
        config, RuntimeCheckpoint.AFTER_AUGMENTATION, AugmentationOutcome(split, augmentation_result.data)
    )

    assert report.violations == []
    assert report.passed_rules == ["AUG-101", "AUG-102"]


# --- AUG-103: Gaussian noise does not match the signal amplitude ---


@pytest.mark.parametrize(
    ("signal_standard_deviation", "expected_detail"),
    [
        (1e-4, None),
        (1e-5, "the noise can mask the EEG"),
        (10.0, "the noise has practically no effect"),
    ],
)
def test_noise_is_compared_with_train_signal_amplitude(
    tmp_path: Path, signal_standard_deviation: float, expected_detail: str | None
) -> None:
    config = load_config(
        EEGNET_TRAINING_CONFIG,
        tmp_path,
        overrides=[*BASIC_AUGMENTATION_OVERRIDES, "augmentation.gaussian_noise.std=0.00001"],
    )
    split = DatasetSplitDTO(train=epochs(signal_recording(random_signal(50, signal_standard_deviation), [0] * 50)))

    noise_violations = violations_of_rule(
        validate_runtime(config, RuntimeCheckpoint.BEFORE_AUGMENTATION, split), "AUG-103"
    )

    if expected_detail is None:
        assert noise_violations == []
        return
    (violation,) = noise_violations
    assert violation.action == RuleAction.WARN
    assert violation.location == "split.train"
    assert expected_detail in violation.detail


def test_noise_rule_skips_augmentation_without_noise(tmp_path: Path) -> None:
    config = load_config(
        EEGNET_TRAINING_CONFIG,
        tmp_path,
        overrides=[*BASIC_AUGMENTATION_OVERRIDES, "augmentation.gaussian_noise.std=0.0"],
    )
    split = DatasetSplitDTO(train=epochs(signal_recording(random_signal(5, 10.0), [0] * 5)))

    assert violations_of_rule(validate_runtime(config, RuntimeCheckpoint.BEFORE_AUGMENTATION, split), "AUG-103") == []


def test_noise_is_checked_in_every_fold(tmp_path: Path) -> None:
    config = load_config(BENCHMARK_CONFIG, tmp_path, overrides=BASIC_AUGMENTATION_OVERRIDES)
    folds = [
        FoldDTO(fold_idx=0, train_data=epochs(signal_recording(random_signal(20, 1e-4), [0] * 20)), test_data=None),
        FoldDTO(fold_idx=1, train_data=epochs(signal_recording(random_signal(20, 1e-6), [0] * 20)), test_data=None),
    ]

    report = validate_runtime(config, RuntimeCheckpoint.BEFORE_AUGMENTATION, DatasetSplitDTO(folds=folds))

    assert [violation.location for violation in violations_of_rule(report, "AUG-103")] == ["fold 1.train"]


def test_partition_signal_deviation_equals_deviation_of_all_values() -> None:
    first_signal = random_signal(4, 2.0, seed=3) + 5.0
    second_signal = random_signal(7, 0.5, seed=4) - 1.0
    partition = epochs(signal_recording(first_signal, [0] * 4), signal_recording(second_signal, [0] * 7))

    expected_deviation = np.std(np.concatenate([first_signal.ravel(), second_signal.ravel()]))

    assert partition_signal_standard_deviation(partition) == pytest.approx(expected_deviation, rel=1e-12)


# --- Guard at the after_augmentation checkpoint ---


def test_guard_stops_run_after_augmentation_and_records_checkpoint(tmp_path: Path) -> None:
    config = load_config(EEGNET_TRAINING_CONFIG, tmp_path)
    guard = RuntimeMethodologyGuard(MethodologyValidator.from_file(), config)
    split = DatasetSplitDTO(train=partition_with_epochs(4), test=partition_with_epochs(2))
    augmented_split = DatasetSplitDTO(train=partition_with_epochs(8), test=partition_with_epochs(3))

    with pytest.raises(MethodologyViolationError) as error_info:
        guard.check(RuntimeCheckpoint.AFTER_AUGMENTATION, AugmentationOutcome(split, augmented_split))

    saved_report = json.loads(error_info.value.report_path.read_text(encoding="utf-8"))
    assert error_info.value.report_path == tmp_path / REPORT_FILE_NAMES[RulePhase.RUNTIME]
    assert saved_report["checkpoints"] == ["after_augmentation"]
    assert [violation["rule_id"] for violation in saved_report["violations"]] == ["AUG-101"]


def test_after_augmentation_check_rejects_other_data(tmp_path: Path) -> None:
    config = load_config(EEGNET_TRAINING_CONFIG, tmp_path)

    with pytest.raises(TypeError, match="AugmentationOutcome"):
        validate_runtime(config, RuntimeCheckpoint.AFTER_AUGMENTATION, DatasetSplitDTO())
