"""Runtime methodology checks evaluated from the actual input data of a pipeline stage.

Each check is registered with the ``RuntimeCheckpoint`` it belongs to; ``CheckContext.data`` then carries
the input data of the stage right after that checkpoint (type documented in ``RuntimeCheckpoint``).
The checks are evaluated by ``RuntimeMethodologyGuard`` called from the pipelines.

Provenance is available per recording (dataset, subject, session, run), not per epoch,
so trial-level checks (windows of one trial in train and test) are not possible yet.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeVar

import mne
import numpy as np

from src.types.dto.config.protocol_config import EvaluationScheme
from src.types.dto.epoch_preprocessing.epoch_preprocessed_dto import EpochPreprocessedDTO
from src.types.dto.evaluation.evaluation_input_dto import (
    CrossValidationEvaluationInputDTO,
    ExperimentEvaluationInputDTO,
    TrainingEvaluationInputDTO,
)
from src.types.dto.load.recording import RecordingDTO
from src.types.dto.split.dataset_split_dto import DatasetSplitDTO
from src.validation.methodology.check_registry import CheckContext, Finding, methodology_check
from src.validation.methodology.rule_model import RuntimeCheckpoint

GroupKey = tuple[str, ...]
CheckpointDataType = TypeVar("CheckpointDataType")

RAW_AUGMENTED_SESSION_SUFFIX = re.compile(r"_\d+raw_augmented$")
"""Suffix ``_<copy>raw_augmented`` that the raw augmentor appends to the session id of a synthetic copy."""

GROUP_FIELDS_BY_SCHEME: dict[EvaluationScheme, tuple[str, ...]] = {
    EvaluationScheme.CROSS_SUBJECT: ("subject",),
    EvaluationScheme.CROSS_SESSION: ("subject", "session"),
    EvaluationScheme.CROSS_DATASET: ("dataset",),
}
"""Group that must be new in the test data for each evaluation scheme.

Within-session and within-subject schemes are not listed: they need trial-level provenance.
"""

MAX_LISTED_GROUPS = 5


@dataclass(frozen=True)
class SplitPartition:
    """Train, validation and test recordings of the split or of one cross-validation fold.

    Attributes:
        name: Location used in findings, e.g. ``split`` or ``fold 2``.
        train_recordings: Recordings the model is fitted on.
        validation_recordings: Recordings that select the model (empty for folds).
        test_recordings: Test recordings.
    """

    name: str
    train_recordings: list[RecordingDTO]
    validation_recordings: list[RecordingDTO]
    test_recordings: list[RecordingDTO]


@methodology_check("enough_groups_in_data", checkpoint=RuntimeCheckpoint.BEFORE_SPLIT)
def enough_groups_in_data(ctx: CheckContext) -> list[Finding]:
    """The loaded epochs must contain enough subjects / sessions for the declared protocol.

    Complements the static ``enough_groups_for_protocol``, which sees only explicit id lists in the config.

    Params:
        min_subjects: minimum number of subjects for cross-subject (default 2).
        min_sessions: minimum number of sessions of every subject for cross-session (default 2).
    """
    epochs = require_checkpoint_data(ctx, EpochPreprocessedDTO)
    scheme = ctx.config.protocol.evaluation_scheme

    if scheme == EvaluationScheme.CROSS_SUBJECT:
        return find_too_few_subjects(epochs.data, int(ctx.params.get("min_subjects", 2)))
    if scheme == EvaluationScheme.CROSS_SESSION:
        return find_subjects_with_too_few_sessions(epochs.data, int(ctx.params.get("min_sessions", 2)))
    return []


@methodology_check("groups_disjoint_for_protocol", checkpoint=RuntimeCheckpoint.BEFORE_AUGMENTATION)
def groups_disjoint_for_protocol(ctx: CheckContext) -> list[Finding]:
    """No group that must be new in the test data (see ``GROUP_FIELDS_BY_SCHEME``) is also in the training data.

    Checked for the train / validation / test split and for every cross-validation fold.
    Validation selects the model, so it counts as training data. Raw augmented copies count as their original session.
    """
    split = require_checkpoint_data(ctx, DatasetSplitDTO)
    scheme = ctx.config.protocol.evaluation_scheme
    group_fields = GROUP_FIELDS_BY_SCHEME.get(scheme)
    if group_fields is None:
        return []

    findings: list[Finding] = []
    for partition in split_partitions(split):
        training_recordings = partition.train_recordings + partition.validation_recordings
        training_groups = collect_group_keys(training_recordings, group_fields)
        test_groups = collect_group_keys(partition.test_recordings, group_fields)
        shared_groups = training_groups & test_groups
        if len(shared_groups) == 0:
            continue

        findings.append(
            Finding(
                detail=(
                    f"{len(shared_groups)} group(s) are in both training and test data, "
                    f"but the '{scheme.value}' protocol requires them to be new in the test data: "
                    f"{describe_groups(shared_groups, group_fields)}."
                ),
                location=f"{partition.name}.test",
            )
        )
    return findings


@methodology_check("single_class_test_data", checkpoint=RuntimeCheckpoint.BEFORE_EVALUATION)
def single_class_test_data(ctx: CheckContext) -> list[Finding]:
    """Test data with only one class cannot show whether the model separates classes.

    Test data without any labels (pure inference in the experiment mode) are not reported.
    """
    findings: list[Finding] = []
    for location, test_data in evaluated_partitions(ctx.data):
        classes = collect_classes(test_data.data)
        if classes is None or len(classes) != 1:
            continue

        findings.append(
            Finding(
                detail=f"Test data contain only class {sorted(classes)[0]!r}; metrics do not measure class separation.",
                location=location,
            )
        )
    return findings


@methodology_check("few_training_epochs_per_class", checkpoint=RuntimeCheckpoint.BEFORE_AUGMENTATION)
def few_training_epochs_per_class(ctx: CheckContext) -> list[Finding]:
    """Every class should have enough real training epochs (counted before augmentation adds copies).

    Params:
        min_epochs_per_class: recommended minimum of training epochs per class (default 10).
    """
    min_epochs_per_class = int(ctx.params.get("min_epochs_per_class", 10))
    split = require_checkpoint_data(ctx, DatasetSplitDTO)

    findings: list[Finding] = []
    for partition in split_partitions(split):
        epoch_counts = count_epochs_per_class(partition.train_recordings)
        rare_classes = [
            f"{label} ({count})" for label, count in epoch_counts.items() if count < min_epochs_per_class
        ]
        if len(rare_classes) == 0:
            continue

        findings.append(
            Finding(
                detail=(
                    f"Class(es) {describe_values(rare_classes)} have fewer than {min_epochs_per_class} "
                    f"training epochs; the model cannot learn them reliably."
                ),
                location=f"{partition.name}.train",
            )
        )
    return findings


@methodology_check("validation_misses_training_classes", checkpoint=RuntimeCheckpoint.BEFORE_AUGMENTATION)
def validation_misses_training_classes(ctx: CheckContext) -> list[Finding]:
    """Validation data that select the model should contain every class of the training data.

    Splits without validation data are not reported.
    """
    split = require_checkpoint_data(ctx, DatasetSplitDTO)

    findings: list[Finding] = []
    for partition in split_partitions(split):
        validation_classes = collect_classes(partition.validation_recordings)
        training_classes = collect_classes(partition.train_recordings)
        if validation_classes is None or training_classes is None:
            continue

        missing_classes = training_classes - validation_classes
        if len(missing_classes) == 0:
            continue

        findings.append(
            Finding(
                detail=(
                    f"Validation data miss training class(es) {describe_values(sorted(missing_classes))}; "
                    f"model selection ignores how the model handles them."
                ),
                location=f"{partition.name}.validation",
            )
        )
    return findings


def require_checkpoint_data(
    ctx: CheckContext,
    expected_type: type[CheckpointDataType],
) -> CheckpointDataType:
    """Returns ``ctx.data`` when it has the type expected at the check's checkpoint.

    Raises:
        TypeError: The pipeline passed different data to the checkpoint.
    """
    if not isinstance(ctx.data, expected_type):
        raise TypeError(f"Runtime check expects {expected_type.__name__}, got {type(ctx.data).__name__}.")
    return ctx.data


def find_too_few_subjects(recordings: Sequence[RecordingDTO], min_subjects: int) -> list[Finding]:
    """Reports when the recordings contain fewer distinct subjects than ``min_subjects``."""
    subjects = collect_group_keys(recordings, ("subject",))
    if len(subjects) >= min_subjects:
        return []
    return [
        Finding(
            detail=(
                f"Cross-subject protocol needs at least {min_subjects} subjects, "
                f"the loaded data contain {len(subjects)}."
            ),
            location="data.subject_id",
        )
    ]


def find_subjects_with_too_few_sessions(recordings: Sequence[RecordingDTO], min_sessions: int) -> list[Finding]:
    """Reports subjects whose recordings come from fewer than ``min_sessions`` distinct sessions."""
    sessions_by_subject: dict[str, set[str]] = {}
    for recording in recordings:
        subject = str(recording.subject_id)
        sessions_by_subject.setdefault(subject, set()).add(original_session_id(recording.session_id))

    subjects_with_too_few_sessions = [
        subject for subject, sessions in sessions_by_subject.items() if len(sessions) < min_sessions
    ]
    if len(subjects_with_too_few_sessions) == 0:
        return []
    return [
        Finding(
            detail=(
                f"Cross-session protocol needs at least {min_sessions} sessions per subject; "
                f"too few sessions in the loaded data for subject(s) "
                f"{describe_values(subjects_with_too_few_sessions)}."
            ),
            location="data.session_id",
        )
    ]


def split_partitions(split: DatasetSplitDTO) -> list[SplitPartition]:
    """Partitions of the split: one for the train / validation / test split, or one per cross-validation fold."""
    if split.folds is not None:
        return [
            SplitPartition(
                name=f"fold {fold.fold_idx}",
                train_recordings=recordings_of(fold.train_data),
                validation_recordings=[],
                test_recordings=recordings_of(fold.test_data),
            )
            for fold in split.folds
        ]

    return [
        SplitPartition(
            name="split",
            train_recordings=recordings_of(split.train),
            validation_recordings=recordings_of(split.validation),
            test_recordings=recordings_of(split.test),
        )
    ]


def evaluated_partitions(evaluation_input: object) -> list[tuple[str, EpochPreprocessedDTO]]:
    """Test data of the evaluation input of any pipeline, each with its location for findings.

    Raises:
        TypeError: ``evaluation_input`` is not an evaluation input DTO.
    """
    if isinstance(evaluation_input, TrainingEvaluationInputDTO):
        return [("test", evaluation_input.test_data)]
    if isinstance(evaluation_input, ExperimentEvaluationInputDTO):
        return [("evaluated data", evaluation_input.data)]
    if not isinstance(evaluation_input, CrossValidationEvaluationInputDTO):
        raise TypeError(f"Runtime check expects an evaluation input DTO, got {type(evaluation_input).__name__}.")

    partitions: list[tuple[str, EpochPreprocessedDTO]] = []
    for fold in evaluation_input.folds:
        if fold.test_data is not None:
            partitions.append((f"fold {fold.fold_idx}.test", fold.test_data))
    return partitions


def recordings_of(epochs: EpochPreprocessedDTO | None) -> list[RecordingDTO]:
    """Recordings of an optional data partition (an absent partition has none)."""
    if epochs is None:
        return []
    return list(epochs.data)


def collect_group_keys(recordings: Sequence[RecordingDTO], group_fields: tuple[str, ...]) -> set[GroupKey]:
    """Distinct groups of the recordings, e.g. ``{("1", "0train"), ...}`` for ``("subject", "session")``."""
    return {recording_group_key(recording, group_fields) for recording in recordings}


def recording_group_key(recording: RecordingDTO, group_fields: tuple[str, ...]) -> GroupKey:
    """Values of ``group_fields`` (``dataset``, ``subject``, ``session``) of one recording.

    Values are compared as text because the splitters rebuild ids from pandas columns (``1`` vs ``"1"``).
    """
    provenance = {
        "dataset": str(recording.dataset_name),
        "subject": str(recording.subject_id),
        "session": original_session_id(recording.session_id),
    }
    return tuple(provenance[group_field] for group_field in group_fields)


def original_session_id(session_id: str | None) -> str:
    """Session id of the real recording; a raw augmented copy is mapped back to the session it was made from."""
    return RAW_AUGMENTED_SESSION_SUFFIX.sub("", str(session_id))


def collect_classes(recordings: Sequence[RecordingDTO]) -> set[str] | None:
    """Distinct class labels of the recordings' epochs; ``None`` when no recording has labels."""
    classes: set[str] = set()
    has_labels = False
    for recording in recordings:
        labels = recording_labels(recording)
        if labels is None:
            continue
        has_labels = True
        classes.update(str(label) for label in labels.tolist())

    if not has_labels:
        return None
    return classes


def count_epochs_per_class(recordings: Sequence[RecordingDTO]) -> dict[str, int]:
    """Number of epochs of every class label in the recordings (recordings without labels are skipped)."""
    epoch_counts: dict[str, int] = {}
    for recording in recordings:
        labels = recording_labels(recording)
        if labels is None:
            continue
        for label in labels.tolist():
            epoch_counts[str(label)] = epoch_counts.get(str(label), 0) + 1
    return epoch_counts


def recording_labels(recording: RecordingDTO) -> np.ndarray | None:
    """Class label of every epoch: ``metadata['labels']`` set by the splitters, otherwise MNE epoch events.

    Returns ``None`` when the recording has no labels.
    """
    if "labels" in recording.metadata:
        labels = np.asarray(recording.metadata["labels"])
    elif isinstance(recording.data, mne.BaseEpochs):
        labels = recording.data.events[:, -1]
    else:
        return None

    if labels.size == 0:
        return None
    return labels


def describe_groups(groups: set[GroupKey], group_fields: tuple[str, ...]) -> str:
    """Readable list of groups, e.g. ``subject=1, subject=4``."""
    descriptions = []
    for group in groups:
        field_values = [f"{group_field}={value}" for group_field, value in zip(group_fields, group)]
        descriptions.append("/".join(field_values))
    return describe_values(descriptions)


def describe_values(values: Sequence[str]) -> str:
    """Sorted values, at most ``MAX_LISTED_GROUPS`` of them, with a count of the rest."""
    sorted_values = sorted(values)
    description = ", ".join(sorted_values[:MAX_LISTED_GROUPS])
    hidden_count = len(sorted_values) - MAX_LISTED_GROUPS
    if hidden_count > 0:
        description += f" (+{hidden_count} more)"
    return description
