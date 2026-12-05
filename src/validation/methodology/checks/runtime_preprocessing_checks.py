"""Runtime methodology checks of the preprocessed epochs and their compatibility with the model.

All checks run at ``RuntimeCheckpoint.BEFORE_SPLIT`` and read the MNE epochs of every recording.
Recordings whose data are not MNE epochs are skipped.
"""

from __future__ import annotations

from collections.abc import Sequence

import mne

from src.types.dto.config.model.model_config import SklearnModelConfig
from src.types.dto.epoch_preprocessing.epoch_preprocessed_dto import EpochPreprocessedDTO
from src.types.dto.load.recording import RecordingDTO
from src.validation.methodology.check_registry import CheckContext, Finding, methodology_check
from src.validation.methodology.checks.runtime_checks import describe_values, require_checkpoint_data
from src.validation.methodology.rule_model import RuntimeCheckpoint

NOT_CLEANING_DROP_REASONS = frozenset({"IGNORED", "NO_DATA"})
"""MNE drop reasons that do not come from cleaning: an event outside ``event_id`` or an epoch past the recording end."""

REGULARIZED_COVARIANCE_ESTIMATORS = frozenset({"oas", "lwf", "sch"})
"""pyRiemann covariance estimators with shrinkage; they stay invertible even for short epochs."""


@methodology_check("consistent_signal_layout", checkpoint=RuntimeCheckpoint.BEFORE_SPLIT)
def consistent_signal_layout(ctx: CheckContext) -> list[Finding]:
    """All recordings must have the same channels (names and order), sampling frequency and epoch length.

    Models stack epochs of all recordings into one array, so a different channel order mixes features silently.
    """
    epochs_by_recording = mne_epochs_of(require_checkpoint_data(ctx, EpochPreprocessedDTO).data)
    if len(epochs_by_recording) == 0:
        return []

    reference_name, reference_epochs = epochs_by_recording[0]
    reference_layout = signal_layout(reference_epochs)
    differing_recordings = [
        recording_name
        for recording_name, epochs in epochs_by_recording
        if signal_layout(epochs) != reference_layout
    ]
    if len(differing_recordings) == 0:
        return []

    return [
        Finding(
            detail=(
                f"Recording(s) {describe_values(differing_recordings)} differ from '{reference_name}' "
                f"in channel names / order, sampling frequency or epoch length."
            ),
            location="data.channels",
        )
    ]


@methodology_check("epoch_cleaning_drop_rate", checkpoint=RuntimeCheckpoint.BEFORE_SPLIT)
def epoch_cleaning_drop_rate(ctx: CheckContext) -> list[Finding]:
    """Cleaning (annotations, AutoReject) should not drop a large share of a recording's epochs.

    Counted from the MNE drop log; events outside ``event_id`` and epochs past the recording end do not count.

    Params:
        max_dropped_ratio: largest acceptable share of dropped epochs per recording (default 0.5).
    """
    max_dropped_ratio = float(ctx.params.get("max_dropped_ratio", 0.5))
    epochs_by_recording = mne_epochs_of(require_checkpoint_data(ctx, EpochPreprocessedDTO).data)

    heavily_cleaned_recordings = []
    for recording_name, epochs in epochs_by_recording:
        dropped_ratio = cleaning_dropped_ratio(epochs.drop_log)
        if dropped_ratio > max_dropped_ratio:
            heavily_cleaned_recordings.append(f"{recording_name} ({dropped_ratio:.0%})")

    if len(heavily_cleaned_recordings) == 0:
        return []
    return [
        Finding(
            detail=(
                f"Cleaning dropped more than {max_dropped_ratio:.0%} of the epochs of recording(s) "
                f"{describe_values(heavily_cleaned_recordings)}."
            ),
            location="epoch_preprocessing.autoreject",
        )
    ]


@methodology_check("covariance_from_short_epochs", checkpoint=RuntimeCheckpoint.BEFORE_SPLIT)
def covariance_from_short_epochs(ctx: CheckContext) -> list[Finding]:
    """A Riemannian model with an unregularized covariance estimator needs more time samples than channels.

    With ``n_times <= n_channels`` every epoch covariance is singular (not positive definite).
    """
    estimator = unregularized_riemannian_estimator(ctx)
    if estimator is None:
        return []

    short_epoch_shapes = set()
    for _, epochs in mne_epochs_of(require_checkpoint_data(ctx, EpochPreprocessedDTO).data):
        channel_count = len(epochs.ch_names)
        time_sample_count = len(epochs.times)
        if time_sample_count <= channel_count:
            short_epoch_shapes.add(f"{time_sample_count} samples x {channel_count} channels")

    if len(short_epoch_shapes) == 0:
        return []
    return [
        Finding(
            detail=(
                f"Covariance estimator '{estimator}' gets epochs with no more time samples than channels "
                f"({describe_values(sorted(short_epoch_shapes))}); the covariances are singular."
            ),
            location="model.parameters.estimator",
        )
    ]


def mne_epochs_of(recordings: Sequence[RecordingDTO]) -> list[tuple[str, mne.BaseEpochs]]:
    """MNE epochs of the recordings with a readable recording name; other data types are skipped."""
    epochs_by_recording = []
    for recording in recordings:
        if not isinstance(recording.data, mne.BaseEpochs):
            continue
        recording_name = f"subject={recording.subject_id}/session={recording.session_id}/run={recording.run_id}"
        epochs_by_recording.append((recording_name, recording.data))
    return epochs_by_recording


def signal_layout(epochs: mne.BaseEpochs) -> tuple[tuple[str, ...], float, int]:
    """Channel names in order, sampling frequency in Hz and number of time samples per epoch."""
    return tuple(epochs.ch_names), float(epochs.info["sfreq"]), len(epochs.times)


def cleaning_dropped_ratio(drop_log: Sequence[tuple[str, ...]]) -> float:
    """Share of epochs dropped by cleaning among the epochs that could have been created."""
    possible_epoch_count = 0
    dropped_epoch_count = 0
    for drop_reasons in drop_log:
        if NOT_CLEANING_DROP_REASONS.intersection(drop_reasons):
            continue
        possible_epoch_count += 1
        if len(drop_reasons) > 0:
            dropped_epoch_count += 1

    if possible_epoch_count == 0:
        return 0.0
    return dropped_epoch_count / possible_epoch_count


def unregularized_riemannian_estimator(ctx: CheckContext) -> str | None:
    """Covariance estimator of a Riemannian sklearn model, or ``None`` when it is regularized or not used."""
    model = ctx.config.model
    if not isinstance(model, SklearnModelConfig):
        return None
    if not model.model_name.startswith("riemannian_"):
        return None

    estimator = str(model.parameters.get("estimator", "oas"))
    if estimator in REGULARIZED_COVARIANCE_ESTIMATORS:
        return None
    return estimator
