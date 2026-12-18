"""Bind a loader to its source and a preprocessor accepting the same signal type."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, Protocol, TypeVar

from src.pipeline.contracts.step_result import StepResult
from src.types.dto.raw_preprocessing.raw_preprocessed_dto import RawPreprocessedDTO
from src.types.dto.raw_preprocessing.raw_preprocessing_input_dto import RawPreprocessingInputDTO
from src.types.interfaces.data_loader import IDataLoader
from src.types.interfaces.raw_preprocessing import IRawPreprocessing

if TYPE_CHECKING:
    from src.pipeline.context.run_context import RunContext
    from src.types.dto.config.raw_preprocessing_config import RawPreprocessingConfig

Configuration = TypeVar("Configuration")
Signal = TypeVar("Signal")


class IRawInputStage(Protocol):
    def run(
        self, preprocessing_configuration: RawPreprocessingConfig, run_ctx: RunContext
    ) -> StepResult[RawPreprocessedDTO]: ...


@dataclass(frozen=True)
class RawInputStage(Generic[Configuration, Signal]):
    source_configuration: Configuration
    data_loader: IDataLoader[Configuration, Signal]
    raw_preprocessing: IRawPreprocessing[Signal]

    def run(
        self, preprocessing_configuration: RawPreprocessingConfig, run_ctx: RunContext
    ) -> StepResult[RawPreprocessedDTO]:
        loaded = self.data_loader.run(self.source_configuration, run_ctx)
        preprocessing_input = RawPreprocessingInputDTO(preprocessing_configuration, loaded.data)
        return self.raw_preprocessing.run(preprocessing_input, run_ctx)
