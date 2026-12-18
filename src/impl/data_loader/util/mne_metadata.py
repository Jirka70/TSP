from mne.io import BaseRaw

from src.types.dto.load.raw_data_dto import RawMetadata


def raw_metadata(raw: BaseRaw, backend: str, recording_id: str) -> RawMetadata:
    """Capture source properties before preprocessing changes the channel set or sampling rate."""
    if not isinstance(raw, BaseRaw):
        raise TypeError(f"{backend} expected MNE BaseRaw for {recording_id}")
    return {
        "backend": backend,
        "recording_id": recording_id,
        "sfreq": float(raw.info["sfreq"]),
        "n_channels": len(raw.ch_names),
        "channel_names": list(raw.ch_names),
    }
