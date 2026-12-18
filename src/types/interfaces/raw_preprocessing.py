from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Generic, TypeVar

from src.pipeline.contracts.step_result import StepResult
from src.types.dto.raw_preprocessing.raw_preprocessed_dto import RawPreprocessedDTO
from src.types.dto.raw_preprocessing.raw_preprocessing_input_dto import RawPreprocessingInputDTO

if TYPE_CHECKING:
    from src.pipeline.context.run_context import RunContext

Signal = TypeVar("Signal")


class IRawPreprocessing(ABC, Generic[Signal]):
    """An interface for the raw preprocessing step in the pipeline."""

    @abstractmethod
    def run(self, input_dto: RawPreprocessingInputDTO[Signal], run_ctx: RunContext) -> StepResult[RawPreprocessedDTO]:
        """
        Runs the raw preprocessing step in the pipeline.

        Args:
            input_dto (RawPreprocessingInputDTO): The raw preprocessing DTO.
            run_ctx (RunContext): The context to run the raw preprocessing step.
        """
        raise NotImplementedError
