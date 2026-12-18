"""Shared recording extraction and group-key helpers for dataset splitters."""

import mne
import numpy as np
import pandas as pd

from src.impl.model.util.extract.brain_channel_signal import extract_brain_channel_epochs
from src.types.dto.load.recording import RecordingDTO


def extract_recording_signal_and_labels(
    recording: RecordingDTO,
    splitter_name: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Extract EEG/CSD signal array, epoch labels, and normalized metadata from a recording.

    Raises:
        ValueError: If no labels are available in MNE events or recording metadata,
            or if MNE epochs contain no EEG or CSD channels.
    """
    metadata: dict[str, object] = recording.metadata.copy() if isinstance(recording.metadata, dict) else {}
    signal_source = recording.data

    if isinstance(signal_source, mne.BaseEpochs):
        signal, brain_channel_names = extract_brain_channel_epochs(signal_source)
        metadata["sfreq"] = float(signal_source.info["sfreq"])
        metadata["channel_names"] = brain_channel_names
        metadata["n_channels"] = len(brain_channel_names)
        labels = np.array(metadata["labels"]) if "labels" in metadata else signal_source.events[:, -1]
    else:
        signal = np.asarray(signal_source)
        labels = np.array(metadata["labels"]) if "labels" in metadata else None

    if labels is None:
        raise ValueError(
            f"No labels found for recording {recording.subject_id}. "
            f"{splitter_name} requires labels for partitioning."
        )

    _standardize_channel_names_key(metadata)
    return signal, labels, metadata


def recording_group_columns(metadata: pd.DataFrame, protocol_columns: list[str]) -> list[str]:
    """Group files separately while keeping recording_id in the reconstructed metadata."""
    if "recording_id" in metadata.columns:
        return [*protocol_columns, "recording_id"]
    return protocol_columns


def unpack_group_identifiers(
    group_keys: object,
    group_column_count: int,
) -> tuple[object, str | None, object]:
    """Unpack pandas groupby keys into (subject_id, session_id, run_id) preserving None."""
    if not isinstance(group_keys, tuple):
        subject_value, session_value, run_value = group_keys, "session_0", "run_0"
    elif group_column_count == 1:
        subject_value, session_value, run_value = group_keys[0], "session_0", "run_0"
    elif group_column_count == 2:
        subject_value, session_value = group_keys[:2]
        run_value = "run_0"
    else:
        subject_value, session_value, run_value = group_keys[:3]

    session_id = None if _is_missing_identifier(session_value) else str(session_value)
    run_id = None if _is_missing_identifier(run_value) else run_value
    return subject_value, session_id, run_id


def _standardize_channel_names_key(metadata: dict[str, object]) -> None:
    if "ch_names" not in metadata:
        return
    if "channel_names" not in metadata:
        metadata["channel_names"] = metadata.pop("ch_names")
        return
    metadata.pop("ch_names", None)


def _is_missing_identifier(value: object) -> bool:
    return value is None or bool(pd.isna(value))
