# Adding a new ML library

This guide lets you add a machine learning library (for example XGBoost, LightGBM or CatBoost) to the project with the
help of an AI agent. **You do not need to know how to program.** Read the first part; the rest is for the agent.

# For you

### What you need

- This project open in an AI agent that can edit files and run commands (for example Claude Code).
- The name of the library you want to add. Nothing else is required.

### What to do

1. Attach this file to the agent and send it this message with your library's name filled in:

   ```text
   Add the library <LIBRARY NAME> to this project. Follow the attached guide adding-ml-library.md.
   I am not a programmer: make the technical decisions yourself and explain things to me in plain language.
   ```

2. The agent may ask for permission to install the library. This downloads it from the internet into this project only.
   If you agree, say yes.
3. Wait for the final report. It tells you whether everything works and how to use the new model.

You can write to the agent in any language. If you already know what you want, add it to the message, for example
"use 200 trees". If you do not, leave it out; the agent uses sensible defaults.

### How to tell that it worked

The report must say that **all four checks passed**: tests, training, benchmark and loading a saved model. If any of
them is missing, ask: "Which of the four checks from the guide did not pass, and why?"

The checks use small artificial data. They show that the library is connected correctly, **not that it is better** than
the existing models. To find that out, ask the agent to compare the models on real data.

### If something goes wrong

| Situation | What to write to the agent |
|---|---|
| You do not understand a question | "Explain it without technical terms and recommend one option." |
| The agent stopped or reports an error | "Find the cause, fix it and repeat all the checks from the guide." |
| The agent wants to make a large change ("route C") | "Is there a simpler library that would do the same job?" |
| You want to undo everything | "Undo all the changes you made while adding this library, and nothing else." |

# For the agent

Everything below describes how to integrate the library with as few changes to the existing code as possible.
It covers classical ML, not deep learning.

Read [AGENTS.md](../../AGENTS.md) before you start; its Python conventions are binding. If the code differs from what is
described here, the code wins; mention the difference in the final report.

## 1. Request and communication

Assume the user is not a programmer. The only thing they must provide is the library name.

| Item | Default |
|---|---|
| Library | required; ask if it is missing |
| Classifier from the library | the library's main classifier |
| Features to learn from | Riemannian tangent space (`Covariances` → `TangentSpace`) |
| Model name (`model_name`) | `<features>_<classifier abbreviation>`, for example `riemannian_xgb` |
| Configurable parameters | the 3 to 6 most important ones, always including `random_state` if the library has it |

- **Decide technical matters yourself** using the defaults and this guide. Do not ask about routes, class names,
  parameters or versions.
- **Ask only about** a missing or ambiguous library name, permission to install, route C, and changes to the places listed
  in "What not to change". Ask one question at a time, say in plain words what each answer means, and recommend one.
- **Write in the user's language** and without jargon. If a technical term is unavoidable, explain it in one sentence.
- **Run every command yourself.** Do not ask the user to edit files, run commands or read logs.
- **Fix errors yourself.** If you cannot, say in plain words what does not work and what the options are; do not paste
  raw error output as the explanation.
- **Protect existing work.** Check `git status` before you start and leave changes that are not yours alone. Keep a list
  of the files you change so that you can undo exactly those. Do not commit or push unless the user asks.
- If the library is not for classical ML (for example PyTorch or Keras), or it cannot classify, say so and suggest
  a suitable alternative instead of forcing it in.

In this guide, `<library>` is the library name in `snake_case` and `<model_name>` is the model name.

For a finished route A example, see the `riemannian_lgbm` model (LightGBM): search the project for that name.

## 2. Core idea

**`backend: sklearn` names an interface, not a library.** The trainers, serializer, loader and evaluators work with
an `sklearn.pipeline.Pipeline` object and do not care where its last step comes from. A new library is therefore added
as **another model in `ModelFactory`**, not as a new backend.

```text
configs/model/machine_learning/<model_name>.yaml
  → SklearnModelConfig                 validates the name and parameters
  → StageFactory (backend: sklearn)    selects the trainer and serializer
  → ModelFactory.create(model_name, parameters)  → Pipeline     ← the new library goes here
  → GenericSklearnModel                wraps the Pipeline as an IModel
  → evaluator, SklearnModelSerializer (.joblib), ModelLoader
```

### What you reuse unchanged

| Class | What it already handles |
|---|---|
| `GenericSklearnModel` | `fit`, `predict`, `predict_class_probability`, `get_state_dict` on top of a `Pipeline` |
| `FinalSklearnTrainer` | final training in `training` mode |
| `GenericSklearnTrainer` | fold training in `benchmark` mode |
| `JoblibModelLoader` | loading `.joblib` files in `experiment` mode |
| `StageFactory`, pipelines, evaluators, splitters | the rest of the run |
| `configs/final_trainer/machine_learning/sklearn.yaml`, `configs/model_path/machine_learning/sklearn.yaml` | trainer and loading configuration |

Do not create copies of them for the new library (`XgboostTrainer`, `XgboostSerializer`, ...).

## 3. Choose a route

Check the documentation of the library version you are pinning and choose the **first** route that fits.

| Route | When | New code |
|---|---|---|
| **A** | The library has a classifier with the sklearn API (`fit`, `predict`, ideally `predict_proba`) | only a branch in `ModelFactory` |
| **B** | It has no sklearn API, but it can be trained from `x`, `y` arrays and saved with `joblib` | plus one adapter class |
| **C** | It cannot be saved with `joblib`, or it cannot train without validation data | a new backend |

XGBoost, LightGBM and CatBoost all have classifiers with the sklearn API, so start with route A. Differences in class
numbering or output shape are handled by the route B adapter; they are not a reason for route C.

**Route C is a large change. Do not implement it without the user's approval.** Explain in plain words that this library
does not fit the project easily, that adding it means changing many more files, and offer a similar library that fits
route A or B. The affected places are listed in [section 7](#7-route-c-a-new-backend).

## 4. Contract the model must meet

- **Input `x`** has the shape `(epochs, channels, times)` and contains only EEG/CSD channels. Most classifiers expect
  a 2D matrix, so the `Pipeline` must start by converting the signal to features:
  - Riemannian features: `Covariances` → `TangentSpace`,
  - CSP: `mne.decoding.CSP`.
- **Labels `y`** are integer event codes from MNE. They **may not start at zero or be consecutive** (they can be
  `2` and `3`, for example). A library that requires `0 … n-1` (such as XGBoost) needs the route B adapter, which
  converts the labels in both directions.
- **`predict(x)`** returns a 1D `np.ndarray` with the **original** class codes. Watch out for libraries that return
  the shape `(n, 1)`.
- **`predict_proba(x)`** returns an `np.ndarray` of shape `(n, number of classes)` with columns in `classes_` order.
  If the classifier does not have it, do not fake it; the evaluators handle its absence.
- **Reproducibility:** a classifier that uses randomness has a `random_state` parameter with a fixed `int` default.
- **Small training sets:** EEG training sets can have only tens of epochs, about 17 in the smoke test. Library defaults
  meant for large data can stop the model from learning without any error: LightGBM's `min_child_samples=20` makes it
  always predict the same class. Make such limits configurable, choose a low default and explain it in the YAML file.
- **Do not enable early stopping or hyperparameter tuning.** The trainers pass only `x` and `y` to the classifier.
  Test data, including the test part of a fold, must never reach `fit`.
- **Turn off side outputs:** the library must not write files to the working directory or flood the log
  (for CatBoost: `allow_writing_files=False`, `verbose=False`).

## 5. Steps for routes A and B

`<model_name>` must be identical, character for character, in steps 2, 3, 4, 5 and 6.

### Step 1: dependency

Add the library to `requirements.lock.txt` with an exact version (`==`), including any transitive dependencies that are
not there yet. Verify that it supports Python 3.11 (CI, Docker) and the pinned versions of NumPy, SciPy and
scikit-learn; do not change those for the new library. The rules are in [dependencies.md](../dependencies.md).
If the versions are incompatible, do not force the installation; explain it and suggest another library.

Before installing into `.venv`, ask in plain words unless the request already includes permission: what will be
downloaded, roughly how large it is, and that it affects only this project. After installing, run `pip check`; it always
reports the known TorchEEG exception described in `dependencies.md`, but nothing else may appear.

### Step 2: parameters

In `src/types/dto/config/model/sklearn_model_parameters.py`, add a parameter class and register it in
`SKLEARN_MODEL_PARAMETER_MODELS`. For Riemannian features, inherit from `RiemannianBaseParameters` (it provides
`estimator` and `metric`); otherwise inherit from `SklearnModelParameters`.

```python
class RiemannianXgbParameters(RiemannianBaseParameters):
    """Parameters for the Riemannian + XGBoost pipeline."""

    n_estimators: int = Field(default=100, ge=1)
    max_depth: int = Field(default=3, ge=1)
    learning_rate: float = Field(default=0.1, gt=0.0, le=1.0)
    random_state: int = Field(default=42)
```

```python
    "riemannian_xgb": RiemannianXgbParameters,
```

The base class rejects unknown parameters (`extra="forbid"`). Set value ranges according to the library documentation.

### Step 3: allowed name

In `src/types/dto/config/model/model_config.py`, add `<model_name>` to the `Literal` of
`SklearnModelConfig.model_name`. Do not change the `backend` value.

### Step 4: building the model

In `src/impl/model/model_factory.py`, add a branch to `ModelFactory.create` **before** the
`# Deep learning - EEGNet …` comment. Import the new library inside the branch so that it is loaded only when used.

```python
        if method_id == "riemannian_xgb":
            from src.impl.model.machine_learning.xgboost.xgboost_classifier import XgboostClassifier
            return Pipeline([
                ("cov", Covariances(estimator=params.get("estimator", "oas"))),
                ("ts", TangentSpace(metric=params.get("metric", "riemann"))),
                ("xgb", XgboostClassifier(
                    n_estimators=params.get("n_estimators", 100),
                    max_depth=params.get("max_depth", 3),
                    learning_rate=params.get("learning_rate", 0.1),
                    random_state=params.get("random_state", 42),
                ))
            ])
```

- The defaults in `params.get(...)` must match the class from step 2. They are needed because the factory receives
  an empty dictionary when the whole `parameters` section is missing from the configuration.
- For route A, use the library's classifier directly. Route B uses the adapter from step 4b.
- Feature preprocessing (scaling etc.) belongs inside the `Pipeline` so that it is fitted on training data only.

### Step 4b: adapter (route B only)

Create `src/impl/model/machine_learning/<library>/<library>_classifier.py`. The adapter only translates between the
sklearn API and the library: it does not load data, compute metrics or save anything. Template for a library that
requires labels starting at zero:

```python
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBClassifier


class XgboostClassifier(ClassifierMixin, BaseEstimator):
    """Adapt XGBoost to integer event codes that do not start at zero."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 3,
        learning_rate: float = 0.1,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit(self, x: np.ndarray, y: np.ndarray) -> "XgboostClassifier":
        label_encoder = LabelEncoder()
        encoded_labels = label_encoder.fit_transform(y)
        self.classes_ = label_encoder.classes_
        self.native_model_ = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            random_state=self.random_state,
        )
        self.native_model_.fit(x, encoded_labels)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        check_is_fitted(self)
        encoded_predictions = np.asarray(self.native_model_.predict(x)).ravel().astype(int)
        return self.classes_[encoded_predictions]

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        check_is_fitted(self)
        return np.asarray(self.native_model_.predict_proba(x))
```

- `__init__` only stores the parameters under the same names. It does not compute or validate anything; otherwise
  sklearn cloning stops working.
- Everything learned has a name ending with an underscore (`classes_`). That is how sklearn recognizes a fitted model.
- `ClassifierMixin` must be listed before `BaseEstimator`.
- The class is defined at module level and holds no `lambda`, open files or other objects that `joblib` cannot save.
  Renaming or moving the class makes previously saved models impossible to load.

### Step 5: saving

In `src/impl/save_artifacts/machine_learning/sklearn_model_serializer.py`, add `<model_name>` to
`supported_methods`. **This step is easy to forget:** training then runs to the end and fails only when the model
is saved.

### Step 6: configuration file

Create `configs/model/machine_learning/<model_name>.yaml`. Hydra finds it by file name; it is not registered anywhere
else. Comment every parameter in English, as in the other files in the folder.

```yaml
backend: "sklearn"           # Shared backend for every model exposed as a scikit-learn Pipeline

# --- Model Configuration ---

# Gradient boosted trees (XGBoost) applied to the vectorized tangent space features.

model_name: "riemannian_xgb" # Unique identifier for the Riemannian XGBoost pipeline
fold_training: true          # Required for mode=benchmark; mode=training does not use it

parameters:
  estimator: "oas"           # Robust covariance estimation method
  metric: "riemann"          # Manifold metric for feature extraction
  n_estimators: 100          # Number of boosted trees
  max_depth: 3               # Maximum depth of a single tree
  learning_rate: 0.1         # Contribution of each tree
  random_state: 42           # Seed for reproducible training
```

Do not change the default model in `configs/config.yaml` unless the user asks for it. The model is selected at launch:
`model=machine_learning/<model_name>`.

### Step 7: methodology rules

Some rules in `configs/methodology/` list models by name. Without an update they would silently skip the new model.

- **The model uses `Covariances` and has an `estimator` parameter:** add `<model_name>` to the `model.model_name`
  lists in rules `PRE-003`, `PRE-004` and `PRE-006` (`rules_06_preprocessing_and_model.yaml`).
- **`random_state` can be `None`:** extend `REP-003` (`rules_09_reproducibility.yaml`). This is not needed with
  the fixed `int` type from section 4.

The list may have changed; check it by searching for `riemannian_rf` in `configs/methodology/`.

### Step 8: tests and documentation

1. Add `tests/unit/test_<library>_model.py`. The test checks the contract from section 4, plus saving and loading:

   ```python
   from pathlib import Path
   from unittest.mock import Mock

   import numpy as np

   from src.impl.model.machine_learning.generic_sklearn_model import GenericSklearnModel
   from src.impl.model.model_factory import ModelFactory
   from src.impl.model.model_loader import ModelLoader
   from src.impl.save_artifacts.machine_learning.sklearn_model_serializer import SklearnModelSerializer
   from src.types.dto.config.model.model_config import SklearnModelConfig
   from src.types.dto.model.trained_model_dto import TrainedModelDTO

   MODEL_NAME = "riemannian_xgb"
   EVENT_CODES = np.array([2, 5])


   def test_model_keeps_event_codes_and_survives_saving(tmp_path: Path) -> None:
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
   ```

   If the classifier has no `predict_proba`, leave out the probability checks.

2. Add the smoke configuration `configs/test/smoke/synthetic/training_ml_<library>.yaml`. CI runs every file in this
   folder automatically:

   ```yaml
   # @package _global_

   defaults:
     - training_ml
     - override /model: machine_learning/riemannian_xgb
     - _self_

   output_dir: ./outputs/smoke-synthetic-ml-xgboost
   ```

3. Add the new model to [GUIDE.md](../../GUIDE.md): to the `model` row of the table and to the "Other ML options" list.

## 6. Verification

Use the Python from `.venv` and run the commands from the project root. **Exit code 0 is not enough:** `src.main` also
exits with 0 when configuration or methodology validation fails. Judge the run by its log.

1. **Tests and lint.** Ruff may not be installed in `.venv`; if it is missing, say so in the final report.

   ```powershell
   python -m pytest tests
   ```

   ```powershell
   ruff check .
   ```

2. **Training** on synthetic data, with no download. The log must contain `Evaluation completed successfully`, and
   `model_output/<model_name>-<timestamp>/models/<model_name>.joblib` must be created.

   ```powershell
   python -m src.main --config-name test/smoke/synthetic/training_ml_<library>
   ```

3. **Benchmark** on folds. The log must contain `Fold-level cross_validation completed successfully`.

   ```powershell
   python -m src.main --config-name test/smoke/synthetic/training_ml mode=benchmark split=cross_validation/moabb_within_session '~split.ratios' evaluation=cross_validation model=machine_learning/<model_name>
   ```

4. **Loading the model** from step 2. A different `random_seed` is required; otherwise the rule against evaluating on
   training data stops the run. The log must contain `Inference and cross_validation completed successfully`.

   ```powershell
   python -m src.main --config-name test/smoke/synthetic/training_ml_<library> mode=experiment evaluation=experiment save_artifacts=experiment source.random_seed=7 model_path.path=model_output/<run folder>/models/<model_name>.joblib
   ```

Synthetic data verify the integration, not the quality of the model. Do not present the accuracy as a result.

### Checklist

- [ ] dependency pinned in `requirements.lock.txt`
- [ ] parameter class and its entry in `SKLEARN_MODEL_PARAMETER_MODELS`
- [ ] name in `SklearnModelConfig.model_name`
- [ ] branch in `ModelFactory.create`, plus the adapter if needed
- [ ] name in `SklearnModelSerializer.supports`
- [ ] `configs/model/machine_learning/<model_name>.yaml`
- [ ] methodology rules `PRE-003`, `PRE-004`, `PRE-006`, and `REP-003` if needed
- [ ] test, smoke configuration and `GUIDE.md`
- [ ] all four verification steps passed

### What not to change

- `StageFactory`, the trainers, `GenericSklearnModel`, `ModelLoader`, pipelines, evaluators and splitters,
- existing models, their parameters and configurations,
- the deep learning part (`src/impl/model/deep_learning/`) and the `eegnet_braindecode` branch in `ModelFactory`,
- the structure of the factory: converting it to a registry is a separate task, not part of adding a library.

If it seems necessary to change any of these, stop and ask the user. Explain which existing behavior could be affected
and recommend whether to continue.

### Final report

Write it for a non-programmer, in the user's language and in this order:

1. **Result:** one sentence saying whether the library was added and works.
2. **Checks:** tests, training, benchmark and loading a saved model, each marked as passed, failed or not run, with
   a plain reason if it did not pass. Never report a check as passed if you did not run it.
3. **How to use it:** offer to run the model for the user, and give one complete command that works when copied, with
   the Python from `.venv` and all names filled in. This one trains the model on real data; mention that the first
   run downloads a dataset:

   ```powershell
   .venv\Scripts\python.exe -m src.main --config-name test/smoke/moabb/training_ml model=machine_learning/<model_name>
   ```

4. **What can be adjusted:** the configuration file and a one-line plain explanation of each parameter.
5. **What to know:** anything unverified, and that the checks on artificial data say nothing about the model's quality.
6. **Technical details**, last and short, for a colleague who programs: the chosen route and why, the changed files.

## 7. Route C: a new backend

Only with the user's approval. Besides the new trainer and serializer, these places need changes:

| Place | Change |
|---|---|
| `model_config.py` | new configuration class with its own `backend` |
| `experiment_config.py` | add it to the type union of `model` |
| `training_input_dto.py`, `final_training_input_dto.py` | add it to the types of `config` |
| `final_trainer_config.py` | new `backend` value |
| `stage_factory.py` | registration in `MODEL_TRAINER`, `FINAL_TRAINER`, `MODEL_SERIALIZER`, and `MODEL_PATH` if needed |
| `model_loader.py` | loader for the new file extension, unless `.joblib` is used |
| `configs/model/`, `configs/final_trainer/`, `configs/model_path/` | new configuration files |
| `configs/methodology/` | `backend`-dependent rules: `EVAL-002` covers only `sklearn`, `PROT-003` pairs the model with the trainer |
| `tests/unit/test_stage_factory.py` | new rows in the registration test |

Here too, reuse the existing interfaces `IModel`, `IModelTrainer`, `IFinalTrainer`, `IModelSerializer` and
`IModelLoader`, and the input and output DTOs. The final trainer gets validation data in
`FinalTrainingInputDTO.validation_data`; it does not receive test data and must not.
