from collections.abc import Mapping, Sequence
from urllib.parse import quote

import moabb.datasets as moabb_datasets
from mne.io import BaseRaw
from moabb.datasets.base import BaseDataset

from src.impl.data_loader.util.mne_metadata import raw_metadata
from src.pipeline.context.run_context import RunContext
from src.pipeline.contracts.step_result import StepResult
from src.pipeline_logging.pipeline_logger import PipelineLogger
from src.types.dto.config.logging.verbosity_level import VerbosityLevel
from src.types.dto.config.source.external_dataset_config import ExternalDatasetConfig
from src.types.dto.load.raw_data_dto import RawDataDTO, RawRecordingDTO
from src.types.interfaces.data_loader import IDataLoader


class MOABBDataLoader(IDataLoader[ExternalDatasetConfig, BaseRaw]):
    """
    See datasets:
    https://moabb.neurotechx.com/docs/generated/moabb.datasets.Yang2025.html
    """

    @staticmethod
    def _create_dataset(name: str) -> BaseDataset:
        try:
            data_class = getattr(moabb_datasets, name)
            dataset = data_class()
        except AttributeError as err:
            raise ValueError(f"Dataset {name} was not found") from err
        if not isinstance(dataset, BaseDataset):
            raise TypeError(f"{name} is not a MOABB dataset")
        return dataset

    @staticmethod
    def _matches_optional_filter(value: str | int, allowed_values: Sequence[str | int] | None) -> bool:
        if allowed_values is None:
            return True

        value_str = str(value)
        allowed_str = {str(v) for v in allowed_values}
        return value_str in allowed_str

    @staticmethod
    def _get_loadable_subject_ids(
        dataset: BaseDataset, requested_subject_ids: list[int], log: PipelineLogger
    ) -> list[int]:
        subject_list = getattr(dataset, "subject_list", None)
        if subject_list is None:
            return requested_subject_ids

        available_subject_ids = {str(subject_id) for subject_id in subject_list}
        loadable_subject_ids: list[int] = []

        for subject_id in requested_subject_ids:
            if str(subject_id) in available_subject_ids:
                loadable_subject_ids.append(subject_id)
            else:
                log.warning(f'subject_id "{subject_id}" was not found. Skipping...')

        return loadable_subject_ids

    def _load_raw_recordings(
        self, dataset: BaseDataset, config: ExternalDatasetConfig, log: PipelineLogger
    ) -> list[RawRecordingDTO[BaseRaw]]:
        subject_ids = self._get_loadable_subject_ids(dataset, config.subject_ids, log)
        if not subject_ids:
            return []

        recordings: list[RawRecordingDTO[BaseRaw]] = []
        log.info(f"Started loading dataset {config.name}")
        for subject_id, sessions in dataset.get_data(subjects=subject_ids).items():
            log.info(f"Started loading subject with id: {subject_id}", VerbosityLevel.DETAILED)
            for session_id, runs in sessions.items():
                log.info(f"Started loading session {session_id} of subject {subject_id}", VerbosityLevel.TRACE)
                recordings.extend(self._session_recordings(config, subject_id, str(session_id), runs))
        return recordings

    def _session_recordings(
        self,
        config: ExternalDatasetConfig,
        subject_id: int | str,
        session_id: str,
        runs: Mapping[str | int, BaseRaw],
    ) -> list[RawRecordingDTO[BaseRaw]]:
        if not self._matches_optional_filter(session_id, config.session_ids):
            return []

        recordings: list[RawRecordingDTO[BaseRaw]] = []
        for run_id, raw in runs.items():
            if not self._matches_optional_filter(run_id, config.run_ids):
                continue
            components = (config.name, str(subject_id), session_id, str(run_id))
            source_path = "/".join(quote(component, safe="") for component in components)
            recordings.append(
                RawRecordingDTO(
                    data=raw,
                    dataset_name=config.name,
                    subject_id=subject_id,
                    session_id=session_id,
                    run_id=run_id,
                    metadata=raw_metadata(raw, config.backend, f"moabb/{source_path}"),
                )
            )
        return recordings

    def run(self, config: ExternalDatasetConfig, run_ctx: RunContext) -> StepResult[RawDataDTO[BaseRaw]]:
        log = run_ctx.logger.for_step("MOABB_DATA_LOAD")
        log.info("Starting loading MOABB data", VerbosityLevel.QUIET)
        dataset_name: str = config.name

        dataset = self._create_dataset(dataset_name)
        recordings = self._load_raw_recordings(dataset, config=config, log=log)

        return StepResult(RawDataDTO(recordings))
