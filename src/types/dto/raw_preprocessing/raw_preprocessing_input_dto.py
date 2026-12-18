from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, TypeVar

from src.types.dto.load.raw_data_dto import RawDataDTO

if TYPE_CHECKING:
    from src.types.dto.config.raw_preprocessing_config import RawPreprocessingConfig

Signal = TypeVar("Signal")


@dataclass(frozen=True)
class RawPreprocessingInputDTO(Generic[Signal]):
    """Preprocessing settings and the recordings supplied by the selected loader."""

    raw_preprocessing_config: RawPreprocessingConfig
    data: RawDataDTO[Signal]
