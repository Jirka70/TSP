import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import mne
import numpy
import pytest

from src.impl.data_loader.FilesystemDatasetLoader import FilesystemDatasetLoader
from src.impl.data_loader.MOABBDataLoader import MOABBDataLoader
from src.impl.data_loader.SyntheticDataLoader import SyntheticDataLoader
from src.impl.paradigm.paradigm_preprocessing import ParadigmPreprocessor
from src.impl.raw_augmentation.torcheeg_raw_augmentor import TorchEEGRawAugmentor
from src.impl.raw_preprocessing.raw_preprocessing import RawPreprocessor
from src.impl.split.general_splitter import GeneralSplitter
from src.impl.split.moabb_splitter import MoabbSplitter
from src.pipeline.context.run_context import RunContext
from src.pipeline.contracts.step_result import StepResult
from src.pipeline.raw_input_stage import RawInputStage
from src.pipeline.stage_factory import StageFactory, StageType
from src.types.dto.config.experiment_config import ExperimentConfig
from src.types.dto.config.paradigm_config import ParadigmConfig
from src.types.dto.config.raw_augmentation_config import RawAugmentationConfigTorchEEG
from src.types.dto.config.raw_preprocessing_config import RawPreprocessingConfig
from src.types.dto.config.source.external_dataset_config import ExternalDatasetConfig
from src.types.dto.config.source.filesystem_dataset_config import FilesystemDatasetConfig
from src.types.dto.config.source.SyntheticDatasetConfig import SyntheticDatasetConfig
from src.types.dto.config.split_config import SplitGeneralConfig, SplitRatiosConfig
from src.types.dto.epoch_preprocessing.epoch_preprocessed_dto import EpochPreprocessedDTO
from src.types.dto.load.raw_data_dto import RawDataDTO, RawRecordingDTO
from src.types.dto.paradigm.paradigm_input_dto import ParadigmInputDTO
from src.types.dto.raw_augmentation.raw_augmentation_input_dto import RawAugmentationInputDTO
from src.types.dto.raw_augmentation.raw_augmented_dto import RawAugmentedDTO
from src.types.dto.raw_preprocessing.raw_preprocessed_dto import RawPreprocessedDTO
from src.types.dto.raw_preprocessing.raw_preprocessing_input_dto import RawPreprocessingInputDTO
from src.types.dto.split.split_input_dto import SplitInputDTO
from src.types.interfaces.data_loader import IDataLoader
from src.types.interfaces.raw_preprocessing import IRawPreprocessing


def synthetic_recording(seed: int = 42) -> RawRecordingDTO[mne.io.BaseRaw]:
    configuration = SyntheticDatasetConfig(backend="synthetic", n_trials=4, random_seed=seed)
    return SyntheticDataLoader().run(configuration, Mock()).data.data[0]


def check_source(recording: RawRecordingDTO[mne.io.BaseRaw], backend: str) -> None:
    assert isinstance(recording.data, mne.io.BaseRaw)
    assert recording.recording_id
    assert recording.metadata["backend"] == backend
    assert recording.metadata["sfreq"] == recording.data.info["sfreq"]
    assert recording.metadata["channel_names"] == recording.data.ch_names
    assert recording.metadata["n_channels"] == len(recording.data.ch_names)


def test_synthetic_identity_is_reproducible() -> None:
    recording = synthetic_recording()
    check_source(recording, "synthetic")
    assert recording.recording_id == synthetic_recording().recording_id
    assert recording.recording_id != synthetic_recording(43).recording_id


def test_loader_contract_imports_without_signal_or_configuration_frameworks() -> None:
    # This process has already imported MNE, so inspect a fresh interpreter.
    program = """
import sys
from src.pipeline.raw_input_stage import RawInputStage
from src.types.dto.load.raw_data_dto import RawDataDTO
from src.types.dto.raw_preprocessing.raw_preprocessing_input_dto import RawPreprocessingInputDTO
from src.types.interfaces.data_loader import IDataLoader
from src.types.interfaces.raw_preprocessing import IRawPreprocessing

frameworks = {"mne", "moabb", "numpy", "torch", "torcheeg", "hydra", "pydantic"}
loaded = frameworks.intersection(sys.modules)
if loaded:
    raise RuntimeError(sorted(loaded))
"""
    subprocess.run([sys.executable, "-c", program], cwd=Path(__file__).resolve().parents[2], check=True)


class BytesLoader(IDataLoader[RawRecordingDTO[bytes], bytes]):
    def run(self, config: RawRecordingDTO[bytes], run_ctx: RunContext) -> StepResult[RawDataDTO[bytes]]:
        return StepResult(RawDataDTO([config]))


class BytesPreprocessor(IRawPreprocessing[bytes]):
    def run(self, input_dto: RawPreprocessingInputDTO[bytes], run_ctx: RunContext) -> StepResult[RawPreprocessedDTO]:
        assert input_dto.data.data[0].data == b"custom payload"
        return StepResult(RawPreprocessedDTO(data=[]))


def test_framework_free_signal_contract() -> None:
    recording = RawRecordingDTO(
        data=b"custom payload",
        dataset_name="example",
        subject_id=1,
        session_id=None,
        run_id=None,
        metadata={
            "recording_id": "example/1",
            "backend": "custom",
            "sfreq": 10.0,
            "n_channels": 1,
            "channel_names": ["Cz"],
        },
    )
    stage = RawInputStage(recording, BytesLoader(), BytesPreprocessor())
    assert stage.run(preprocessing_configuration(), Mock()).data.data == []
    with pytest.raises(ValueError, match="Duplicate recording_id"):
        RawDataDTO([recording, recording])
    with pytest.raises(ValueError, match="Missing recording_id"):
        RawDataDTO([replace(recording, metadata={**recording.metadata, "recording_id": " "})])


def preprocessing_configuration() -> RawPreprocessingConfig:
    return RawPreprocessingConfig.model_validate(
        {
            "backend": "default",
            "resampling": {"enabled": False, "sfreq": 128},
            "high_pass_filter": {"enabled": False, "l_freq": 1},
            "low_pass_filter": {"enabled": False, "h_freq": 40},
            "notch_filter": {"enabled": False, "freqs": [50]},
            "bad_channels_interpolation": {"enabled": False},
            "ica": {"enabled": False},
            "re_referencing": {"enabled": False},
            "annotate_break": {"enabled": False, "min_break_duration": 2},
        }
    )


def preprocess(recordings: list[RawRecordingDTO[mne.io.BaseRaw]]) -> RawPreprocessedDTO:
    preprocessing_input = RawPreprocessingInputDTO(preprocessing_configuration(), RawDataDTO(recordings))
    return RawPreprocessor().run(preprocessing_input, Mock()).data


def test_factory_connects_configured_source_to_preprocessing() -> None:
    configuration = Mock(spec=ExperimentConfig)
    configuration.source = SyntheticDatasetConfig(backend="synthetic", n_channels=5, n_trials=4)
    configuration.raw_preprocessing = preprocessing_configuration()
    stage = StageFactory(configuration).create_raw_input_stage()
    (recording,) = stage.run(configuration.raw_preprocessing, Mock()).data.data
    assert len(recording.data.ch_names) == 5
    assert recording.metadata["recording_id"]


def test_factory_rejects_mismatched_registration_before_loading() -> None:
    configuration = Mock(spec=ExperimentConfig)
    configuration.source = SyntheticDatasetConfig(backend="synthetic")
    configuration.raw_preprocessing = preprocessing_configuration()
    factory = StageFactory(configuration)
    with patch.dict(StageFactory._targets[StageType.DATA_LOADER], synthetic=MOABBDataLoader):
        with pytest.raises(TypeError, match="MOABBDataLoader.*SyntheticDatasetConfig"):
            factory.create_raw_input_stage()
    with patch.dict(StageFactory._targets[StageType.RAW_PREPROCESSING], default=SyntheticDataLoader):
        with pytest.raises(TypeError, match="Unsupported raw preprocessor"):
            factory.create_raw_input_stage()


def test_moabb_identity_includes_session_and_run(tmp_path: Path) -> None:
    configuration = ExternalDatasetConfig(
        backend="external", name="BNCI2014_001", path=tmp_path, subject_ids=[1], session_ids=None, run_ids=None
    )
    raw = synthetic_recording().data
    dataset = Mock(subject_list=[1])
    dataset.get_data.return_value = {1: {"0train": {"0": raw, "1": raw}, "1test": {"0": raw}}}
    loader = MOABBDataLoader()
    with patch.object(loader, "_create_dataset", return_value=dataset):
        recordings = loader.run(configuration, Mock()).data.data
        repeated = loader.run(configuration, Mock()).data.data
    assert len(recordings) == 3
    for recording in recordings:
        check_source(recording, "external")
    assert len({recording.recording_id for recording in recordings}) == 3
    dataset.get_data.return_value = {1: {"0train": {"0": object()}}}
    with patch.object(loader, "_create_dataset", return_value=dataset), pytest.raises(TypeError, match="BaseRaw"):
        loader.run(configuration, Mock())
    assert [entry.recording_id for entry in recordings] == [entry.recording_id for entry in repeated]


def test_two_files_without_session_or_run_survive_both_splitters(tmp_path: Path) -> None:
    directory = tmp_path / "subject_01"
    directory.mkdir()
    for seed in (1, 2):
        synthetic_recording(seed).data.save(directory / f"{seed}_raw.fif", verbose=False)
    configuration = FilesystemDatasetConfig(
        backend="filesystem", path=str(tmp_path), recursive=True, subject_ids=None, global_events_tsv_path=None
    )
    loader = FilesystemDatasetLoader()
    recordings = loader.run(configuration, Mock()).data.data
    assert len(recordings) == 2
    for recording in recordings:
        check_source(recording, "filesystem")
        assert recording.metadata["annotation_source"] == "embedded"
        assert recording.session_id is None and recording.run_id is None
    origins = {entry.recording_id: entry.metadata["source_file"] for entry in recordings}
    assert len(origins) == 2
    repeated = loader.run(configuration, Mock()).data.data
    assert origins == {entry.recording_id: entry.metadata["source_file"] for entry in repeated}

    paradigm = ParadigmConfig(events=["left_hand", "right_hand"])
    raw = RawAugmentedDTO(preprocess(recordings).data)
    epochs = ParadigmPreprocessor().run(ParadigmInputDTO(paradigm, raw), Mock()).data
    split = SplitGeneralConfig(
        backend="general",
        enabled=True,
        ratios=SplitRatiosConfig(train=0.75, validation=0.0, test=0.25),
        shuffle=False,
        random_seed=0,
    )
    split_input = SplitInputDTO(split, EpochPreprocessedDTO(data=list(epochs.data)))
    partitions = GeneralSplitter().run(split_input, Mock()).data
    assert partitions.train is not None and partitions.test is not None
    training_origins = {
        entry.metadata["recording_id"]: entry.metadata["source_file"] for entry in partitions.train.data
    }
    assert training_origins == origins
    assert sum(len(entry.data) for entry in partitions.train.data) == 6
    assert sum(len(entry.data) for entry in partitions.test.data) == 2

    splitter = MoabbSplitter()
    signals, labels, metadata = splitter.extract_data(list(epochs.data))
    assert metadata is not None
    restored = splitter.create_dto(numpy.arange(len(labels)), signals, labels, metadata, "test")
    assert restored is not None
    assert {entry.metadata["recording_id"]: entry.metadata["source_file"] for entry in restored.data} == origins
    assert sum(len(entry.data) for entry in restored.data) == 8


def test_raw_augmentation_preserves_source_identity() -> None:
    configuration = RawAugmentationConfigTorchEEG.model_validate(
        {
            "backend": "raw_torcheeg",
            "random_seed": 42,
            "copies_per_sample": 1,
            "gaussian_noise": {"std": 0.00001},
            "mask": {"prob": 0, "ratio": 0},
            "sign_flip": {"prob": 0},
            "scale": {"prob": 0, "min": 1, "max": 1},
        }
    )
    recording = synthetic_recording()
    augmentation_input = RawAugmentationInputDTO(configuration, preprocess([recording]))
    original, augmented = TorchEEGRawAugmentor().run(augmentation_input, Mock()).data.data
    assert original.metadata["recording_id"] == augmented.metadata["recording_id"] == recording.recording_id
    assert original.data is not augmented.data
