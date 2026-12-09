"""Model input contains only EEG / CSD channels, never stim or EOG channels."""

from datetime import datetime, timezone
from unittest.mock import Mock

import mne
import numpy as np
import pytest

from src.impl.augmentation.basic_augmentor import BasicAugmentor
from src.impl.augmentation.torcheeg_augmentor import TorchEEGAugmentor
from src.impl.model.deep_learning.validation.validate_dl_input import validate_dl_input
from src.impl.model.machine_learning.final_sklearn_trainer import FinalSklearnTrainer
from src.impl.model.util.extract.brain_channel_signal import (
    extract_brain_channel_epochs,
    get_brain_channel_signal,
)
from src.impl.split.general_splitter import GeneralSplitter
from src.impl.split.moabb_splitter import MoabbSplitter
from src.pipeline.context.run_context import RunContext
from src.pipeline_logging.pipeline_logger import PipelineLogger
from src.types.dto.augmentation.augmentation_input_dto import AugmentationInputDTO
from src.types.dto.config.augmentation_config import (
    AugmentationConfigBasic,
    AugmentationConfigTorchEEG,
    SignFlipConfig,
)
from src.types.dto.config.model.model_config import EEGNetConfig, SklearnModelConfig
from src.types.dto.config.split_config import (
    MoabbCrossSessionSplit,
    SplitGeneralConfig,
    SplitMoabbCrossSessionConfig,
    SplitRatiosConfig,
)
from src.types.dto.epoch_preprocessing.epoch_preprocessed_dto import EpochPreprocessedDTO
from src.types.dto.load.recording import RecordingDTO
from src.types.dto.model.final_training_input_dto import FinalTrainingInputDTO
from src.types.dto.split.dataset_split_dto import DatasetSplitDTO
from src.types.dto.split.split_input_dto import SplitInputDTO

EEG_CHANNEL_COUNT = 4
SAMPLE_COUNT = 64


def create_epochs(channel_types: list[str], epoch_count: int = 6) -> mne.EpochsArray:
    random_generator = np.random.default_rng(0)
    channel_names = [f"channel_{channel_index}" for channel_index in range(len(channel_types))]
    info = mne.create_info(channel_names, sfreq=128.0, ch_types=channel_types)
    signal = random_generator.standard_normal((epoch_count, len(channel_types), SAMPLE_COUNT)) * 1e-5
    labels = np.array([1, 2] * (epoch_count // 2))
    events = np.column_stack([np.arange(epoch_count) * SAMPLE_COUNT, np.zeros(epoch_count, dtype=int), labels])
    return mne.EpochsArray(signal, info, events=events, event_id={"left_hand": 1, "right_hand": 2}, verbose=False)


def create_run_context() -> RunContext:
    return RunContext(
        run_id="brain-channel-test",
        started_at=datetime.now(timezone.utc),
        raw_preprocessing_backend="default",
        paradigm_backend="default",
        epoch_preprocessing_backend="default",
        augmentation_backend=None,
        experiment_name="brain-channel-test",
        pipeline_name="training",
        git_commit_hash=None,
        logger=Mock(spec=PipelineLogger),
    )


def test_keeps_only_eeg_channels_in_original_order() -> None:
    epochs = create_epochs(["eeg", "stim", "eeg", "eog"])

    signal = get_brain_channel_signal(epochs)

    assert signal.shape == (6, 2, SAMPLE_COUNT)
    assert np.array_equal(signal, epochs.get_data(picks=[0, 2]))


def test_keeps_csd_channels_after_csd_re_referencing() -> None:
    epochs = create_epochs(["csd", "csd", "stim"])

    signal = get_brain_channel_signal(epochs)

    assert signal.shape == (6, 2, SAMPLE_COUNT)


def test_keeps_channels_marked_as_bad() -> None:
    epochs = create_epochs(["eeg", "eeg", "stim"])
    epochs.info["bads"] = ["channel_1"]

    signal = get_brain_channel_signal(epochs)

    assert signal.shape == (6, 2, SAMPLE_COUNT)


def test_rejects_epochs_without_brain_channels() -> None:
    epochs = create_epochs(["stim", "eog"])

    with pytest.raises(ValueError, match="no EEG or CSD channel"):
        get_brain_channel_signal(epochs)


def test_final_sklearn_model_is_trained_on_eeg_channels_only() -> None:
    epochs = create_epochs(["eeg"] * EEG_CHANNEL_COUNT + ["eog", "stim"], epoch_count=12)
    recording = RecordingDTO(data=epochs, dataset_name="test", subject_id=1, session_id="0", run_id="0")
    model_configuration = SklearnModelConfig(backend="sklearn", model_name="riemannian_lda", fold_training=False)
    training_input = FinalTrainingInputDTO(
        config=model_configuration,
        training_data=EpochPreprocessedDTO(data=[recording]),
    )

    trained_model = FinalSklearnTrainer().run(training_input, create_run_context()).data.trained_model
    predictions = trained_model.model.predict(get_brain_channel_signal(epochs))

    assert predictions.shape == (12,)


def test_extract_brain_channel_epochs_returns_matching_channel_names() -> None:
    epochs = create_epochs(["eeg", "eog", "csd", "stim"])

    signal, channel_names = extract_brain_channel_epochs(epochs)

    assert signal.shape == (6, 2, SAMPLE_COUNT)
    assert channel_names == ["channel_0", "channel_2"]


def test_moabb_splitter_strips_non_brain_channels_and_updates_metadata() -> None:
    epochs = create_epochs(["eeg", "eeg", "eog", "stim"], epoch_count=4)
    recording = RecordingDTO(
        data=epochs,
        dataset_name="BNCI2014_001",
        subject_id=1,
        session_id="0train",
        run_id=None,
        metadata={
            "channel_names": list(epochs.ch_names),
            "n_channels": len(epochs.ch_names),
            "labels": [1, 2, 1, 2],
        },
    )

    splitter = MoabbSplitter()
    signal, labels, metadata_frame = splitter.extract_data([recording])

    assert signal.shape == (4, 2, SAMPLE_COUNT)
    assert labels.tolist() == [1, 2, 1, 2]
    assert metadata_frame is not None
    assert metadata_frame["channel_names"].iloc[0] == ["channel_0", "channel_1"]
    assert metadata_frame["n_channels"].iloc[0] == 2
    assert metadata_frame["sfreq"].iloc[0] == 128.0

    reconstructed = splitter.create_dto(
        idx_list=np.arange(4),
        subset_x=signal,
        subset_y=labels,
        subset_metadata=metadata_frame,
        dataset_name="BNCI2014_001",
    )
    assert reconstructed is not None
    assert len(reconstructed.data) == 1
    assert reconstructed.data[0].run_id is None
    assert reconstructed.data[0].data.shape == (4, 2, SAMPLE_COUNT)
    assert reconstructed.data[0].metadata["channel_names"] == ["channel_0", "channel_1"]
    assert reconstructed.data[0].metadata["n_channels"] == 2


def test_moabb_splitter_rejects_cross_session_when_no_subject_has_two_sessions() -> None:
    first_epochs = create_epochs(["eeg", "eeg"], epoch_count=4)
    second_epochs = create_epochs(["eeg", "eeg"], epoch_count=4)
    recordings = [
        RecordingDTO(data=first_epochs, dataset_name="test", subject_id=1, session_id="sA", run_id="0"),
        RecordingDTO(data=second_epochs, dataset_name="test", subject_id=2, session_id="sB", run_id="0"),
    ]
    split_configuration = SplitMoabbCrossSessionConfig(
        backend="moabb_cross_session",
        evaluator=MoabbCrossSessionSplit(
            _target_="moabb.evaluations.CrossSessionSplitter",
            cv_class="sklearn.model_selection.LeaveOneGroupOut",
            shuffle=False,
            random_state=None,
        ),
    )
    split_input = SplitInputDTO(config=split_configuration, data=EpochPreprocessedDTO(data=recordings))

    with pytest.raises(ValueError, match="no subject has at least 2 sessions"):
        MoabbSplitter().run(split_input, create_run_context())


def test_general_splitter_strips_non_brain_channels_and_preserves_none_run_id() -> None:
    epochs = create_epochs(["eeg", "eeg", "eog", "stim"], epoch_count=6)
    recording = RecordingDTO(
        data=epochs,
        dataset_name="BNCI2014_001",
        subject_id=1,
        session_id="0train",
        run_id=None,
        metadata={"channel_names": list(epochs.ch_names), "n_channels": len(epochs.ch_names)},
    )
    split_configuration = SplitGeneralConfig(
        backend="general",
        enabled=True,
        ratios=SplitRatiosConfig(train=0.5, validation=0.0, test=0.5),
        shuffle=False,
        random_seed=42,
    )
    split_input = SplitInputDTO(config=split_configuration, data=EpochPreprocessedDTO(data=[recording]))

    split_result = GeneralSplitter().run(split_input, create_run_context()).data

    assert split_result.train is not None
    assert split_result.test is not None
    assert len(split_result.train.data) == 1
    assert split_result.train.data[0].run_id is None
    assert split_result.train.data[0].data.shape == (3, 2, SAMPLE_COUNT)
    assert split_result.train.data[0].metadata["channel_names"] == ["channel_0", "channel_1"]
    assert split_result.test.data[0].data.shape == (3, 2, SAMPLE_COUNT)


def test_dl_input_validation_strips_non_brain_channels_from_mne_epochs() -> None:
    train_epochs = create_epochs(["eeg", "eeg", "eog", "stim"], epoch_count=4)
    validation_epochs = create_epochs(["eeg", "eeg", "eog", "stim"], epoch_count=4)
    input_data = FinalTrainingInputDTO(
        config=EEGNetConfig.model_construct(n_classes=2),
        training_data=EpochPreprocessedDTO(
            data=[RecordingDTO(data=train_epochs, dataset_name="test", subject_id=1, session_id="0", run_id="0")]
        ),
        validation_data=EpochPreprocessedDTO(
            data=[RecordingDTO(data=validation_epochs, dataset_name="test", subject_id=1, session_id="0", run_id="1")]
        ),
    )

    validated = validate_dl_input(input_data)

    assert validated.training.x.shape == (4, 2, SAMPLE_COUNT)
    assert validated.validation.x.shape == (4, 2, SAMPLE_COUNT)


def test_augmentors_strip_non_brain_channels_from_epochs_array() -> None:
    epochs = create_epochs(["eeg", "eeg", "eog", "stim"], epoch_count=4)
    recording = RecordingDTO(
        data=epochs,
        dataset_name="test",
        subject_id=1,
        session_id="0",
        run_id="0",
        metadata={"channel_names": list(epochs.ch_names), "n_channels": len(epochs.ch_names)},
    )
    split_data = DatasetSplitDTO(folds=None, train=EpochPreprocessedDTO(data=[recording]))

    torcheeg_config = AugmentationConfigTorchEEG(
        backend="torcheeg",
        copies_per_sample=1,
        random_seed=42,
        sign_flip=SignFlipConfig(prob=0.5),
    )
    torcheeg_output = TorchEEGAugmentor().run(
        AugmentationInputDTO(augmentation_config=torcheeg_config, data=split_data),
        create_run_context(),
    )
    assert torcheeg_output.data.train is not None
    torcheeg_recording = torcheeg_output.data.train.data[0]
    assert torcheeg_recording.data.shape == (8, 2, SAMPLE_COUNT)
    assert torcheeg_recording.metadata["channel_names"] == ["channel_0", "channel_1"]
    assert torcheeg_recording.metadata["n_channels"] == 2

    basic_config = AugmentationConfigBasic(backend="basic", copies_per_sample=1, random_seed=42)
    basic_output = BasicAugmentor().run(
        AugmentationInputDTO(augmentation_config=basic_config, data=split_data),
        create_run_context(),
    )
    assert basic_output.data.train is not None
    basic_recording = basic_output.data.train.data[0]
    assert basic_recording.data.shape == (8, 2, SAMPLE_COUNT)
    assert basic_recording.metadata["channel_names"] == ["channel_0", "channel_1"]
    assert basic_recording.metadata["n_channels"] == 2
