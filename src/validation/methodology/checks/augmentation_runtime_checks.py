"""Runtime methodology checks of the augmentation stage.

``augmentation_noise_matches_signal_amplitude`` compares the configured noise with the train signal before
augmentation (checkpoint ``before_augmentation``). The other checks compare the split before and after
augmentation (checkpoint ``after_augmentation``, data ``AugmentationOutcome``).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import mne
import numpy as np

from src.impl.model.util.extract.brain_channel_signal import extract_brain_channel_epochs
from src.types.dto.config.augmentation_config import AugmentationConfigBasic, AugmentationConfigTorchEEG
from src.types.dto.config.experiment_config import ExperimentConfig
from src.types.dto.epoch_preprocessing.epoch_preprocessed_dto import EpochPreprocessedDTO
from src.types.dto.load.recording import RecordingDTO
from src.types.dto.split.dataset_split_dto import DatasetSplitDTO
from src.validation.methodology.augmentation_outcome import AugmentationOutcome
from src.validation.methodology.check_registry import CheckContext, Finding, methodology_check
from src.validation.methodology.checks.runtime_checks import (
    count_partition_classes,
    count_recording_epochs,
    recording_labels,
    recordings_of,
    require_checkpoint_data,
)
from src.validation.methodology.rule_model import RuntimeCheckpoint

PartitionsByLocation = dict[str, EpochPreprocessedDTO | None]
"""Partitions of a split keyed by their location in findings, e.g. ``split.test`` or ``fold 2.test``."""


@methodology_check("augmentation_preserves_evaluation_data", checkpoint=RuntimeCheckpoint.AFTER_AUGMENTATION)
def augmentation_preserves_evaluation_data(ctx: CheckContext) -> list[Finding]:
    """Augmentation must leave validation and test data (test data of every fold) unchanged.

    Compared per recording: number of epochs, class labels and signal values.
    """
    outcome = require_checkpoint_data(ctx, AugmentationOutcome)
    original_partitions = evaluation_partitions(outcome.split)
    augmented_partitions = evaluation_partitions(outcome.augmented_split)
    added_locations = [location for location in augmented_partitions if location not in original_partitions]

    findings: list[Finding] = []
    for location in list(original_partitions) + added_locations:
        change = describe_partition_change(original_partitions.get(location), augmented_partitions.get(location))
        if change is None:
            continue
        findings.append(
            Finding(detail=f"Augmentation changed data that must stay unchanged: {change}.", location=location)
        )
    return findings


@methodology_check("augmentation_preserves_training_class_counts", checkpoint=RuntimeCheckpoint.AFTER_AUGMENTATION)
def augmentation_preserves_training_class_counts(ctx: CheckContext) -> list[Finding]:
    """Augmentation must multiply the epochs of every training class by the same factor.

    The factor is taken from the data (augmented epochs / original epochs), so a backend that creates no copies
    is not reported. Training data without complete integer labels before augmentation are not checked.
    """
    outcome = require_checkpoint_data(ctx, AugmentationOutcome)
    augmented_partitions = training_partitions(outcome.augmented_split)

    findings: list[Finding] = []
    for location, original_partition in training_partitions(outcome.split).items():
        change = describe_class_count_change(original_partition, augmented_partitions.get(location))
        if change is None:
            continue
        findings.append(Finding(detail=change, location=location))
    return findings


@methodology_check("augmentation_noise_matches_signal_amplitude", checkpoint=RuntimeCheckpoint.BEFORE_AUGMENTATION)
def augmentation_noise_matches_signal_amplitude(ctx: CheckContext) -> list[Finding]:
    """The configured Gaussian noise must be comparable with the amplitude of the train signal.

    The noise standard deviation is in the unit of the preprocessed signal, so the same value can mask
    a signal in volts and have no effect on a signal in microvolts.

    Params:
        max_noise_to_signal: largest allowed ratio of the noise std to the train signal std (default 0.5).
        min_noise_to_signal: smallest ratio at which the noise still augments the data (default 0.001).
    """
    noise_standard_deviation = configured_noise_standard_deviation(ctx.config)
    if noise_standard_deviation == 0.0:
        return []

    split = require_checkpoint_data(ctx, DatasetSplitDTO)
    max_noise_to_signal = float(ctx.params.get("max_noise_to_signal", 0.5))
    min_noise_to_signal = float(ctx.params.get("min_noise_to_signal", 0.001))

    findings: list[Finding] = []
    for location, partition in training_partitions(split).items():
        signal_standard_deviation = partition_signal_standard_deviation(partition)
        if signal_standard_deviation is None or signal_standard_deviation == 0.0:
            continue

        noise_to_signal = noise_standard_deviation / signal_standard_deviation
        amplitude_comparison = (
            f"Gaussian noise std {noise_standard_deviation:.3g} is {noise_to_signal:.3g}x "
            f"the standard deviation of the train signal ({signal_standard_deviation:.3g})"
        )
        if noise_to_signal > max_noise_to_signal:
            findings.append(Finding(detail=f"{amplitude_comparison}; the noise can mask the EEG.", location=location))
        elif noise_to_signal < min_noise_to_signal:
            findings.append(
                Finding(
                    detail=(
                        f"{amplitude_comparison}; the noise has practically no effect. "
                        "Check the unit of the preprocessed signal."
                    ),
                    location=location,
                )
            )
    return findings


@dataclass(frozen=True)
class SignalStatistics:
    """Count, mean and sum of squared deviations of signal values, combined recording by recording.

    Combining per-recording statistics avoids concatenating all epochs into one large array.
    """

    value_count: int = 0
    mean: float = 0.0
    squared_deviation_sum: float = 0.0

    def including(self, signal: np.ndarray) -> SignalStatistics:
        """Statistics of the values seen so far together with ``signal`` (parallel variance algorithm)."""
        signal_value_count = int(signal.size)
        signal_mean = float(np.mean(signal, dtype=np.float64))
        signal_squared_deviation_sum = float(np.var(signal, dtype=np.float64)) * signal_value_count

        value_count = self.value_count + signal_value_count
        mean_difference = signal_mean - self.mean
        between_recordings_deviation = mean_difference**2 * self.value_count * signal_value_count / value_count
        squared_deviation_sum = self.squared_deviation_sum + signal_squared_deviation_sum + between_recordings_deviation
        return SignalStatistics(
            value_count=value_count,
            mean=self.mean + mean_difference * signal_value_count / value_count,
            squared_deviation_sum=squared_deviation_sum,
        )

    @property
    def standard_deviation(self) -> float:
        """Population standard deviation of all values; requires at least one value."""
        return math.sqrt(self.squared_deviation_sum / self.value_count)


def evaluation_partitions(split: DatasetSplitDTO) -> PartitionsByLocation:
    """Validation and test data of a split, or the test data of every fold."""
    if split.folds is None:
        return {"split.validation": split.validation, "split.test": split.test}
    return {f"fold {fold.fold_idx}.test": fold.test_data for fold in split.folds}


def training_partitions(split: DatasetSplitDTO) -> PartitionsByLocation:
    """Train data of a split, or the train data of every fold."""
    if split.folds is None:
        return {"split.train": split.train}
    return {f"fold {fold.fold_idx}.train": fold.train_data for fold in split.folds}


def describe_partition_change(
    original_partition: EpochPreprocessedDTO | None,
    augmented_partition: EpochPreprocessedDTO | None,
) -> str | None:
    """Describes the first difference between a partition before and after augmentation; ``None`` if equal."""
    if original_partition is augmented_partition:
        return None
    if original_partition is None:
        return "the partition was added"
    if augmented_partition is None:
        return "the partition was removed"

    original_recordings = original_partition.data
    augmented_recordings = augmented_partition.data
    if len(original_recordings) != len(augmented_recordings):
        return f"the number of recordings changed from {len(original_recordings)} to {len(augmented_recordings)}"

    for recording_index, (original_recording, augmented_recording) in enumerate(
        zip(original_recordings, augmented_recordings)
    ):
        change = describe_recording_change(original_recording, augmented_recording)
        if change is not None:
            return f"recording {recording_index}: {change}"
    return None


def describe_recording_change(original_recording: RecordingDTO, augmented_recording: RecordingDTO) -> str | None:
    """Describes how augmentation changed one recording; ``None`` if epochs, labels and signal are equal."""
    if original_recording is augmented_recording:
        return None

    original_epoch_count = count_recording_epochs(original_recording)
    augmented_epoch_count = count_recording_epochs(augmented_recording)
    if original_epoch_count != augmented_epoch_count:
        return f"the number of epochs changed from {original_epoch_count} to {augmented_epoch_count}"
    if not are_labels_equal(recording_labels(original_recording), recording_labels(augmented_recording)):
        return "the class labels changed"
    if not are_signals_equal(recording_signal(original_recording), recording_signal(augmented_recording)):
        return "the signal values changed"
    return None


def describe_class_count_change(
    original_partition: EpochPreprocessedDTO | None,
    augmented_partition: EpochPreprocessedDTO | None,
) -> str | None:
    """Describes training class counts that augmentation did not scale by one common factor; ``None`` if scaled."""
    original_class_counts = count_partition_classes(original_partition)
    if len(original_class_counts) == 0:
        return None

    augmented_class_counts = count_partition_classes(augmented_partition)
    if len(augmented_class_counts) == 0:
        return "The augmented training data lack complete integer class labels."

    copy_factor, remaining_epoch_count = divmod(
        sum(augmented_class_counts.values()), sum(original_class_counts.values())
    )
    expected_class_counts = Counter({label: count * copy_factor for label, count in original_class_counts.items()})
    if remaining_epoch_count == 0 and augmented_class_counts == expected_class_counts:
        return None

    return (
        f"Training class counts changed from {describe_class_counts(original_class_counts)} "
        f"to {describe_class_counts(augmented_class_counts)}; "
        "augmentation should multiply every class by the same number of copies."
    )


def configured_noise_standard_deviation(config: ExperimentConfig) -> float:
    """Gaussian noise std of the augmentation backend; ``0.0`` when the backend adds no Gaussian noise."""
    augmentation_configuration = config.augmentation
    if isinstance(augmentation_configuration, (AugmentationConfigBasic, AugmentationConfigTorchEEG)):
        return augmentation_configuration.gaussian_noise.std
    return 0.0


def partition_signal_standard_deviation(partition: EpochPreprocessedDTO | None) -> float | None:
    """Standard deviation of all signal values of a partition.

    Returns ``None`` when a recording has no readable signal or the partition has no values.
    """
    statistics = SignalStatistics()
    for recording in recordings_of(partition):
        signal = recording_signal(recording)
        if signal is None:
            return None
        if signal.size > 0:
            statistics = statistics.including(signal)

    if statistics.value_count == 0:
        return None
    return statistics.standard_deviation


def recording_signal(recording: RecordingDTO) -> np.ndarray | None:
    """Signal of a recording as the augmentors see it: EEG/CSD channels of MNE epochs, or the NumPy array."""
    if isinstance(recording.data, np.ndarray):
        return recording.data
    if isinstance(recording.data, mne.BaseEpochs):
        signal, _ = extract_brain_channel_epochs(recording.data)
        return signal
    return None


def are_labels_equal(original_labels: np.ndarray | None, augmented_labels: np.ndarray | None) -> bool:
    """Whether both recordings have the same labels in the same order, or both have none."""
    if original_labels is None or augmented_labels is None:
        return original_labels is None and augmented_labels is None
    return bool(np.array_equal(original_labels, augmented_labels))


def are_signals_equal(original_signal: np.ndarray | None, augmented_signal: np.ndarray | None) -> bool:
    """Whether both signals have the same shape and all values equal (NaN equals NaN), or both are unknown."""
    if original_signal is None or augmented_signal is None:
        return original_signal is None and augmented_signal is None
    return bool(np.array_equal(original_signal, augmented_signal, equal_nan=True))


def describe_class_counts(class_counts: Counter[int]) -> str:
    """Class counts sorted by label, e.g. ``0=40, 1=60``."""
    return ", ".join(f"{label}={count}" for label, count in sorted(class_counts.items()))
