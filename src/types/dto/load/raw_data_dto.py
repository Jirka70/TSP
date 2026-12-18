from dataclasses import dataclass
from typing import Generic, TypedDict, TypeVar

from typing_extensions import NotRequired

Signal = TypeVar("Signal")


class RawMetadata(TypedDict):
    """Source identity and signal properties at load time."""

    recording_id: str
    backend: str
    sfreq: float
    n_channels: int
    channel_names: list[str]
    source_file: NotRequired[str]
    file_name: NotRequired[str]
    directory: NotRequired[str]
    annotation_source: NotRequired[str]


@dataclass(frozen=True)
class RawRecordingDTO(Generic[Signal]):
    """One continuous recording. The adapter supplies the signal representation."""

    data: Signal
    dataset_name: str
    subject_id: int | str
    session_id: str | None
    run_id: int | str | None
    metadata: RawMetadata

    @property
    def recording_id(self) -> str:
        return self.metadata["recording_id"]


@dataclass(frozen=True)
class RawDataDTO(Generic[Signal]):
    """Recordings before augmentation, with one unique ID per source."""

    data: list[RawRecordingDTO[Signal]]

    def __post_init__(self) -> None:
        identifiers: set[str] = set()
        for recording in self.data:
            identifier = recording.metadata.get("recording_id")
            is_valid_identifier = isinstance(identifier, str) and bool(identifier.strip())
            if not is_valid_identifier:
                raise ValueError("Missing recording_id in loader output.")
            if identifier in identifiers:
                raise ValueError(f"Duplicate recording_id: {identifier}")
            identifiers.add(identifier)
