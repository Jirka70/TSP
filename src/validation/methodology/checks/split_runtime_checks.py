"""Runtime methodology checks of the splitter output (checkpoint ``before_augmentation``).

They check what the split configuration cannot show: how many epochs each partition really received.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TypeGuard

from src.types.dto.config.experiment_config import ExperimentConfig
from src.types.dto.config.split_config import SplitGeneralConfig
from src.types.dto.epoch_preprocessing.epoch_preprocessed_dto import EpochPreprocessedDTO
from src.types.dto.split.dataset_split_dto import DatasetSplitDTO, FoldDTO
from src.validation.methodology.check_registry import CheckContext, Finding, methodology_check
from src.validation.methodology.checks.runtime_checks import (
    count_recording_epochs,
    recordings_of,
    require_checkpoint_data,
)
from src.validation.methodology.rule_model import RuntimeCheckpoint

SPLIT_PARTITION_NAMES: tuple[str, ...] = ("train", "validation", "test")
"""Partitions of the general splitter, in the order of ``SplitRatiosConfig``."""


@methodology_check("split_has_required_partitions", checkpoint=RuntimeCheckpoint.BEFORE_AUGMENTATION)
def split_has_required_partitions(ctx: CheckContext) -> list[Finding]:
    """Every partition the run uses must contain epochs.

    General train / validation / test split: train, test with a positive configured ratio, and validation with
    a positive configured ratio when EEGNet selects its best epoch on it (other models do not use validation).
    Cross-validation folds: train and test data of every fold. A partition whose recordings have an unknown
    number of epochs is not reported.
    """
    split = require_checkpoint_data(ctx, DatasetSplitDTO)
    if split.folds is not None:
        return find_empty_fold_partitions(split.folds)

    split_configuration = ctx.config.split
    if not is_general_split_enabled(split_configuration):
        return []

    configured_ratios = configured_split_ratios(split_configuration)
    partitions = split_partitions(split)
    findings: list[Finding] = []
    for partition_name in required_partition_names(ctx.config, configured_ratios):
        if not is_partition_empty(partitions[partition_name]):
            continue
        findings.append(
            Finding(
                detail=(
                    f"The configured {partition_name} ratio is {configured_ratios[partition_name]}, "
                    f"but the split contains no {partition_name} epochs."
                ),
                location=f"split.{partition_name}",
            )
        )
    return findings


@methodology_check("split_ratios_match_config", checkpoint=RuntimeCheckpoint.BEFORE_AUGMENTATION)
def split_ratios_match_config(ctx: CheckContext) -> list[Finding]:
    """The actual fractions of train / validation / test epochs must match the configured ratios.

    Only the general splitter is checked; partitions with an unknown number of epochs skip the check.

    Params:
        max_ratio_deviation: largest allowed absolute difference between the actual and the configured
            fraction of every partition (default 0.02, i.e. 2 percentage points; the limit itself is allowed).
    """
    split = require_checkpoint_data(ctx, DatasetSplitDTO)
    if split.folds is not None:
        return []
    split_configuration = ctx.config.split
    if not is_general_split_enabled(split_configuration):
        return []

    epoch_counts: dict[str, int] = {}
    for partition_name, partition in split_partitions(split).items():
        epoch_count = count_partition_epochs(partition)
        if epoch_count is None:
            return []
        epoch_counts[partition_name] = epoch_count

    total_epoch_count = sum(epoch_counts.values())
    if total_epoch_count == 0:
        return []

    max_ratio_deviation = float(ctx.params.get("max_ratio_deviation", 0.02))
    configured_ratios = configured_split_ratios(split_configuration)
    actual_ratios = {name: epoch_count / total_epoch_count for name, epoch_count in epoch_counts.items()}
    deviating_partition_names = [
        name
        for name in SPLIT_PARTITION_NAMES
        if is_ratio_deviation_above_limit(actual_ratios[name], configured_ratios[name], max_ratio_deviation)
    ]
    if len(deviating_partition_names) == 0:
        return []

    return [
        Finding(
            detail=(
                f"Actual train/validation/test fractions are {describe_ratios(actual_ratios)} "
                f"of {total_epoch_count} epochs, configured {describe_ratios(configured_ratios)}; "
                f"{', '.join(deviating_partition_names)} deviate by more than "
                f"{max_ratio_deviation * 100:g} percentage points."
            ),
            location="split",
        )
    ]


def find_empty_fold_partitions(folds: Sequence[FoldDTO]) -> list[Finding]:
    """Reports folds whose train or test data contain no epochs."""
    findings: list[Finding] = []
    for fold in folds:
        if is_partition_empty(fold.train_data):
            findings.append(
                Finding(detail="The fold contains no train epochs.", location=f"fold {fold.fold_idx}.train")
            )
        if is_partition_empty(fold.test_data):
            findings.append(Finding(detail="The fold contains no test epochs.", location=f"fold {fold.fold_idx}.test"))
    return findings


def is_general_split_enabled(split_configuration: object) -> TypeGuard[SplitGeneralConfig]:
    """Whether the run uses the general train / validation / test splitter with splitting enabled."""
    return isinstance(split_configuration, SplitGeneralConfig) and split_configuration.enabled


def configured_split_ratios(split_configuration: SplitGeneralConfig) -> dict[str, float]:
    """Configured fraction of every partition, keyed by ``SPLIT_PARTITION_NAMES``."""
    ratios = split_configuration.ratios
    return {"train": ratios.train, "validation": ratios.validation, "test": ratios.test}


def split_partitions(split: DatasetSplitDTO) -> dict[str, EpochPreprocessedDTO | None]:
    """Partitions of a train / validation / test split, keyed by ``SPLIT_PARTITION_NAMES``."""
    return {"train": split.train, "validation": split.validation, "test": split.test}


def required_partition_names(config: ExperimentConfig, configured_ratios: dict[str, float]) -> list[str]:
    """Partitions the training run uses: train, test with a positive ratio, validation used by EEGNet."""
    partition_names = ["train"]
    if configured_ratios["validation"] > 0.0 and config.model.backend == "eegnet":
        partition_names.append("validation")
    if configured_ratios["test"] > 0.0:
        partition_names.append("test")
    return partition_names


def is_partition_empty(partition: EpochPreprocessedDTO | None) -> bool:
    """Whether a partition is absent or provably has no epochs (an unknown count is not empty)."""
    if partition is None:
        return True
    return count_partition_epochs(partition) == 0


def count_partition_epochs(partition: EpochPreprocessedDTO | None) -> int | None:
    """Number of epochs of an optional partition; ``None`` when a recording has an unknown number of epochs."""
    epoch_count = 0
    for recording in recordings_of(partition):
        recording_epoch_count = count_recording_epochs(recording)
        if recording_epoch_count is None:
            return None
        epoch_count += recording_epoch_count
    return epoch_count


def is_ratio_deviation_above_limit(actual_ratio: float, configured_ratio: float, max_ratio_deviation: float) -> bool:
    """Whether the actual ratio deviates from the configured one by more than the limit.

    A deviation equal to the limit is allowed, also when floating point rounding makes it slightly larger
    (``0.72 - 0.70`` is ``0.0200000000000002``).
    """
    ratio_deviation = abs(actual_ratio - configured_ratio)
    return ratio_deviation > max_ratio_deviation and not math.isclose(ratio_deviation, max_ratio_deviation)


def describe_ratios(ratios_by_partition: dict[str, float]) -> str:
    """Fractions of train / validation / test as percentages, e.g. ``72.0%/8.0%/20.0%``."""
    return "/".join(f"{ratios_by_partition[name]:.1%}" for name in SPLIT_PARTITION_NAMES)
