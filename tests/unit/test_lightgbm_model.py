from pathlib import Path
from unittest.mock import Mock

import numpy as np

from src.impl.model.machine_learning.generic_sklearn_model import GenericSklearnModel
from src.impl.model.model_factory import ModelFactory
from src.impl.model.model_loader import ModelLoader
from src.impl.save_artifacts.machine_learning.sklearn_model_serializer import SklearnModelSerializer
from src.types.dto.config.model.model_config import SklearnModelConfig
from src.types.dto.model.trained_model_dto import TrainedModelDTO

MODEL_NAME = "riemannian_lgbm"
EVENT_CODES = np.array([2, 5])


def test_lightgbm_model_keeps_event_codes_and_survives_saving(tmp_path: Path) -> None:
    random_generator = np.random.default_rng(0)
    signal = random_generator.normal(size=(24, 4, 100))
    labels = np.tile(EVENT_CODES, 12)
    signal[labels == EVENT_CODES[1], 0] *= 3.0
    configuration = SklearnModelConfig(
        backend="sklearn", model_name=MODEL_NAME, fold_training=False, parameters={}
    )
    model = GenericSklearnModel(ModelFactory.create(MODEL_NAME, configuration.parameters), MODEL_NAME)

    model.fit(signal, labels)
    predictions = model.predict(signal)
    probabilities = model.predict_class_probability(signal)

    assert predictions.shape == labels.shape
    assert set(predictions) == set(EVENT_CODES)
    assert probabilities.shape == (len(labels), len(EVENT_CODES))
    np.testing.assert_array_equal(EVENT_CODES[probabilities.argmax(axis=1)], predictions)

    serializer = SklearnModelSerializer()
    assert serializer.supports(MODEL_NAME)
    saved_artifacts = serializer.save(TrainedModelDTO(model=model, model_name=MODEL_NAME), tmp_path)
    loaded_pipeline = ModelLoader().load(saved_artifacts.artifacts[0].path, Mock())
    np.testing.assert_array_equal(loaded_pipeline.predict(signal), predictions)


def test_lightgbm_learns_from_small_training_set_reproducibly() -> None:
    random_generator = np.random.default_rng(0)
    signal = random_generator.normal(size=(16, 4, 100))
    labels = np.tile(EVENT_CODES, 8)
    signal[labels == EVENT_CODES[1], 0] *= 3.0

    first_pipeline = ModelFactory.create(MODEL_NAME, {}).fit(signal, labels)
    second_pipeline = ModelFactory.create(MODEL_NAME, {}).fit(signal, labels)

    assert set(first_pipeline.predict(signal)) == set(EVENT_CODES)
    np.testing.assert_array_equal(first_pipeline.predict_proba(signal), second_pipeline.predict_proba(signal))
