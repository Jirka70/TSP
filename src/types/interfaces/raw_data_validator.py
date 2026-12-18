from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Generic, TypeVar

from src.types.dto.load.raw_data_dto import RawDataDTO

if TYPE_CHECKING:
    from src.pipeline.context.run_context import RunContext
    from src.validation.validation_message import ValidationResult

Signal = TypeVar("Signal")


class IRawDataValidator(ABC, Generic[Signal]):
    @abstractmethod
    def validate(self, raw_data: RawDataDTO[Signal], run_ctx: RunContext) -> ValidationResult:
        raise NotImplementedError
