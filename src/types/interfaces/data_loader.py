from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Generic, TypeVar

from src.pipeline.contracts.step_result import StepResult
from src.types.dto.load.raw_data_dto import RawDataDTO

if TYPE_CHECKING:
    from src.pipeline.context.run_context import RunContext

Configuration = TypeVar("Configuration", contravariant=True)
Signal = TypeVar("Signal")


class IDataLoader(ABC, Generic[Configuration, Signal]):
    @abstractmethod
    def run(self, config: Configuration, /, run_ctx: RunContext) -> StepResult[RawDataDTO[Signal]]:
        raise NotImplementedError
