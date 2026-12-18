from enum import Enum

from src.impl.artifacts_saver.artifacts_saver import ArtifactSaver
from src.impl.augmentation.basic_augmentor import BasicAugmentor
from src.impl.augmentation.dummy_augmentor import DummyAugmentor
from src.impl.augmentation.torcheeg_augmentor import TorchEEGAugmentor
from src.impl.data_loader.FilesystemDatasetLoader import FilesystemDatasetLoader
from src.impl.data_loader.MOABBDataLoader import MOABBDataLoader
from src.impl.data_loader.SyntheticDataLoader import SyntheticDataLoader
from src.impl.dataset_export.dummy_dataset_exporter import DummyDatasetExporter
from src.impl.dataset_export.fif_dataset_exporter import FifDatasetExporter
from src.impl.epoch_preprocessing.epoch_preprocessing import EpochPreprocessor
from src.impl.evaluator.cross_validation_evaluator import CrossValidationEvaluator
from src.impl.evaluator.experiment_evaluator import ExperimentEvaluator
from src.impl.evaluator.training_evaluator import TrainingEvaluator
from src.impl.model.deep_learning.eegnet.load.eegnet_model_loader import EEGNetModelLoader
from src.impl.model.deep_learning.eegnet.trainer.final_eegnet_trainer import FinalEEGNetTrainer
from src.impl.model.machine_learning.final_sklearn_trainer import FinalSklearnTrainer
from src.impl.model.machine_learning.generic_sklearn_trainer import GenericSklearnTrainer
from src.impl.model.metrics_aggregator import MetricsAggregator
from src.impl.model.model_loader import ModelLoader
from src.impl.paradigm.paradigm_preprocessing import ParadigmPreprocessor
from src.impl.raw_augmentation.dummy_raw_augmentor import DummyRawAugmentor
from src.impl.raw_augmentation.torcheeg_raw_augmentor import TorchEEGRawAugmentor
from src.impl.raw_preprocessing.raw_preprocessing import RawPreprocessor
from src.impl.save_artifacts.deep_learning.eegnet.eegnet_model_serializer import EEGNetModelSerializer
from src.impl.save_artifacts.machine_learning.sklearn_model_serializer import SklearnModelSerializer
from src.impl.split.general_splitter import GeneralSplitter
from src.impl.split.moabb_splitter import MoabbSplitter
from src.impl.visualization.matplotlib_visualizer import MatplotlibVisualizer
from src.impl.visualization.plotly_visualizer import PlotlyVisualizer
from src.pipeline.raw_input_stage import IRawInputStage, RawInputStage
from src.types.dto.config.experiment_config import ExperimentConfig
from src.types.dto.config.source.external_dataset_config import ExternalDatasetConfig
from src.types.dto.config.source.filesystem_dataset_config import FilesystemDatasetConfig
from src.types.dto.config.source.SyntheticDatasetConfig import SyntheticDatasetConfig
from src.types.interfaces.artifact_saver import IArtifactSaver
from src.types.interfaces.augmentor import IAugmentor
from src.types.interfaces.dataset_exporter import IDatasetExporter
from src.types.interfaces.epoch_preprocessing import IEpochPreprocessing
from src.types.interfaces.evaluator import ICrossValidationEvaluator, IExperimentEvaluator, ITrainingEvaluator
from src.types.interfaces.metrics_aggregator import IMetricsAggregator
from src.types.interfaces.model.final_trainer import IFinalTrainer
from src.types.interfaces.model.model_loader import IModelLoader
from src.types.interfaces.model.model_serializer import IModelSerializer
from src.types.interfaces.model.model_trainer import IModelTrainer
from src.types.interfaces.paradigm import IParadigm
from src.types.interfaces.raw_augmentor import IRawAugmentor
from src.types.interfaces.splitter import ISplitter
from src.types.interfaces.visualizer import IVisualizer

SupportedLoader = MOABBDataLoader | FilesystemDatasetLoader | SyntheticDataLoader


class StageType(Enum):
    DATA_LOADER = "data_loader"
    RAW_PREPROCESSING = "raw_preprocessing"
    RAW_AUGMENTATION = "raw_augmentation"
    PARADIGM = "paradigm"
    EPOCH_PREPROCESSING = "epoch_preprocessing"
    SPLIT = "split"
    AUGMENTATION = "augmentation"
    MODEL_TRAINER = "model_trainer"
    METRICS_AGGREGATOR = "metrics_aggregator"
    FINAL_TRAINER = "final_trainer"
    EVALUATOR = "evaluator"
    SAVER = "saver"
    MODEL_SERIALIZER = "serializer"
    VISUALIZER = "visualizer"
    MODEL_PATH = "model_path"
    DATASET_EXPORT = "dataset_export"


class StageFactory:
    _targets: dict[StageType, dict[str | None, type]] = {
        StageType.DATA_LOADER: {
            "external": MOABBDataLoader,
            "filesystem": FilesystemDatasetLoader,
            "synthetic": SyntheticDataLoader,
        },
        StageType.RAW_PREPROCESSING: {"default": RawPreprocessor},
        StageType.RAW_AUGMENTATION: {
            "none": DummyRawAugmentor,
            "raw_torcheeg": TorchEEGRawAugmentor,
        },
        StageType.PARADIGM: {"default": ParadigmPreprocessor},
        StageType.EPOCH_PREPROCESSING: {"default": EpochPreprocessor},
        StageType.SPLIT: {
            "general": GeneralSplitter,
            "moabb_within_session": MoabbSplitter,
            "moabb_within_subject": MoabbSplitter,
            "moabb_cross_subject": MoabbSplitter,
            "moabb_cross_session": MoabbSplitter,
        },
        StageType.AUGMENTATION: {
            "basic": BasicAugmentor,
            "torcheeg": TorchEEGAugmentor,
            None: DummyAugmentor,
        },
        StageType.MODEL_TRAINER: {
            "sklearn": GenericSklearnTrainer,
        },
        StageType.METRICS_AGGREGATOR: {"default": MetricsAggregator},
        StageType.FINAL_TRAINER: {"sklearn": FinalSklearnTrainer, "eegnet": FinalEEGNetTrainer},
        StageType.EVALUATOR: {
            "training": TrainingEvaluator,
            "cross_validation": CrossValidationEvaluator,
            "experiment": ExperimentEvaluator,
        },
        StageType.SAVER: {
            "default": ArtifactSaver,
            "experiment": ArtifactSaver,
        },
        StageType.MODEL_SERIALIZER: {
            "sklearn": SklearnModelSerializer,
            "eegnet": EEGNetModelSerializer,
        },
        StageType.VISUALIZER: {
            "matplotlib": MatplotlibVisualizer,
            "plotly": PlotlyVisualizer,
        },
        StageType.MODEL_PATH: {"default": ModelLoader, "eegnet": EEGNetModelLoader},
        StageType.DATASET_EXPORT: {
            "default": FifDatasetExporter,
            "none": DummyDatasetExporter,
        },
    }

    _config: ExperimentConfig = None

    def __init__(self, config: ExperimentConfig):
        self._config = config

    def create_raw_input_stage(self) -> IRawInputStage:
        """Check the dynamic registry against the validated source before any data is read."""
        source = self._config.source
        loader = self.create_data_loader()
        preprocessing = self.create_raw_preprocessing_stage()
        if isinstance(source, ExternalDatasetConfig) and isinstance(loader, MOABBDataLoader):
            return RawInputStage(source, loader, preprocessing)
        if isinstance(source, FilesystemDatasetConfig) and isinstance(loader, FilesystemDatasetLoader):
            return RawInputStage(source, loader, preprocessing)
        if isinstance(source, SyntheticDatasetConfig) and isinstance(loader, SyntheticDataLoader):
            return RawInputStage(source, loader, preprocessing)
        raise TypeError(f"Loader {type(loader).__name__} cannot load {type(source).__name__}.")

    def create_data_loader(self) -> SupportedLoader:
        loader = self._targets[StageType.DATA_LOADER][self._config.source.backend]()
        if not isinstance(loader, SupportedLoader):
            raise TypeError(f"Unsupported raw data loader: {type(loader).__name__}")
        return loader

    def create_raw_preprocessing_stage(self) -> RawPreprocessor:
        preprocessing = self._targets[StageType.RAW_PREPROCESSING][self._config.raw_preprocessing.backend]()
        if not isinstance(preprocessing, RawPreprocessor):
            raise TypeError(f"Unsupported raw preprocessor: {type(preprocessing).__name__}")
        return preprocessing

    def create_raw_augmentation_stage(self) -> IRawAugmentor:
        return StageFactory._targets[StageType.RAW_AUGMENTATION][self._config.raw_augmentation.backend]()

    def create_paradigm_stage(self) -> IParadigm:
        return StageFactory._targets[StageType.PARADIGM][self._config.paradigm.backend]()

    def create_epoch_preprocessing_stage(self) -> IEpochPreprocessing:
        return StageFactory._targets[StageType.EPOCH_PREPROCESSING][self._config.epoch_preprocessing.backend]()

    def create_split_stage(self) -> ISplitter:
        return StageFactory._targets[StageType.SPLIT][self._config.split.backend]()

    def create_augmentation_stage(self) -> IAugmentor:
        return StageFactory._targets[StageType.AUGMENTATION][self._config.augmentation.backend]()

    def create_model_trainer_stage(self) -> IModelTrainer:
        if self._config.model.backend == "eegnet":
            raise ValueError("EEGNet does not support fold training. Use FinalEEGNetTrainer with train/val data.")
        return StageFactory._targets[StageType.MODEL_TRAINER][self._config.model.backend]()

    def create_metrics_aggregator_stage(self) -> IMetricsAggregator:
        return StageFactory._targets[StageType.METRICS_AGGREGATOR][self._config.metrics_aggregator.backend]()

    def create_final_trainer_stage(self) -> IFinalTrainer:
        return StageFactory._targets[StageType.FINAL_TRAINER][self._config.final_trainer.backend]()

    def create_single_model_evaluator_stage(self) -> ITrainingEvaluator:
        return StageFactory._targets[StageType.EVALUATOR][self._config.evaluation.backend]()

    def create_fold_evaluator_stage(self) -> ICrossValidationEvaluator:
        return StageFactory._targets[StageType.EVALUATOR][self._config.evaluation.backend]()

    def create_inference_evaluator_stage(self) -> IExperimentEvaluator:
        return StageFactory._targets[StageType.EVALUATOR][self._config.evaluation.backend]()

    def create_evaluator_stage(self) -> ITrainingEvaluator | ICrossValidationEvaluator | IExperimentEvaluator:
        return StageFactory._targets[StageType.EVALUATOR][self._config.evaluation.backend]()

    def create_visualizer(self) -> IVisualizer:
        return StageFactory._targets[StageType.VISUALIZER][self._config.visualization.backend](
            self._config.visualization
        )

    def create_saver(self) -> IArtifactSaver:
        return StageFactory._targets[StageType.SAVER][self._config.save_artifacts.backend]()

    def create_model_serializer(self) -> IModelSerializer:
        return StageFactory._targets[StageType.MODEL_SERIALIZER][self._config.model.backend]()

    def create_model_loader(self) -> IModelLoader:
        return StageFactory._targets[StageType.MODEL_PATH][self._config.model_path.backend]()

    def create_dataset_exporter_stage(self) -> IDatasetExporter:
        return StageFactory._targets[StageType.DATASET_EXPORT][self._config.dataset_export.backend]()
