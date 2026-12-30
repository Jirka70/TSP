"""Configuration DTOs for data splitting strategies."""

from enum import Enum
from typing import Any, ClassVar, Literal, Union

from pydantic import BaseModel, Field, model_validator

from src.types.dto.config.astageconfig import AStageConfig


class SplitLayout(str, Enum):
    """Partitions a splitter produces. Every split config class declares its layout in ``partition_layout``.

    The methodology rule ``PROT-006`` compares it with the layout the pipeline of the configured mode consumes,
    so a new splitter only declares its layout here and needs no change of the rules.
    """

    TRAIN_VALIDATION_TEST = "train_validation_test"
    """Explicit ``train``, ``validation`` and ``test`` partitions (``DatasetSplitDTO.folds`` is ``None``)."""

    FOLDS = "folds"
    """Cross-validation folds, each with its own train and test data (``DatasetSplitDTO.folds``)."""


class SplitRatiosConfig(BaseModel):
    """Train/validation/test split fractions (must sum to 1.0)."""

    train: float = Field(ge=0.0, le=1.0)
    validation: float = Field(ge=0.0, le=1.0)
    test: float = Field(ge=0.0, le=1.0)


class SplitGeneralConfig(AStageConfig):
    """
    Configuration for the basic percentage-based splitting strategy.

    Split order:
        1. Separate ``test`` data (held-out for final evaluation).
        2. From the remainder, separate ``validation`` data if ``validation > 0.0``
           (used for DL per-epoch training). Skipped when ``validation == 0.0``.
        3. Remaining data becomes ``train``.

    Attributes:
        backend: Literal identifier for the 'basic' splitter.
        enabled: Whether this splitting strategy is enabled.
        ratios: Train/validation/test split fractions. ``validation`` may be 0.0
            (e.g. for ML models that do not require a validation partition).
        shuffle: Whether to shuffle data before splitting.
        random_seed: Seed for the random number generator to ensure reproducibility.
    """

    partition_layout: ClassVar[SplitLayout] = SplitLayout.TRAIN_VALIDATION_TEST

    backend: Literal["general"]
    enabled: bool

    ratios: SplitRatiosConfig

    shuffle: bool
    random_seed: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_ratios_sum(self) -> "SplitGeneralConfig":
        """Ensures that the sum of split ratios is approximately 1.0."""
        if self.enabled:
            total = self.ratios.train + self.ratios.validation + self.ratios.test
            epsilon = 0.01
            if abs(1.0 - total) > epsilon:
                raise ValueError(f"The sum of train, validation, and test ratios must be 1.0 (current sum: {total})")
        return self


class MoabbWithinSessionSplit(BaseModel):
    """
    Evaluator settings for MOABB WithinSessionSplitter.

    Attributes:
        target: The target MOABB class path (aliased to '_target_').
        random_state: Seed for reproducibility.
        n_folds: Number of folds for cross-validation.
        shuffle: Whether to shuffle before splitting (depends on cv_class).
        cv_class: The scikit-learn cross-validation class (e.g., StratifiedKFold).
    """

    target: Literal["moabb.evaluations.WithinSessionSplitter"] = Field(alias="_target_")
    random_state: int | None = Field(default=None, ge=0)
    n_folds: int = Field(ge=2)
    shuffle: bool = True
    cv_class: Any | None = None

    @model_validator(mode="after")
    def validate_random_state_without_shuffle(self) -> "MoabbWithinSessionSplit":
        """Ensures random_state is None if shuffle is False."""
        if not self.shuffle and self.random_state is not None:
            raise ValueError("random_state must be Null if shuffle is False (scikit-learn requirement).")
        return self


class MoabbWithinSubjectSplit(BaseModel):
    """
    Evaluator settings for MOABB WithinSubjectSplitter.

    Attributes:
        target: The target MOABB class path (aliased to '_target_').
        random_state: Seed for reproducibility.
        n_folds: Number of folds for cross-validation.
        shuffle: Whether to shuffle before splitting (depends on cv_class).
        cv_class: The scikit-learn cross-validation class (e.g., StratifiedKFold).
    """

    target: Literal["moabb.evaluations.WithinSubjectSplitter"] = Field(alias="_target_")
    random_state: int | None = Field(default=None, ge=0)
    n_folds: int = Field(ge=2)
    shuffle: bool = True
    cv_class: Any | None = None

    @model_validator(mode="after")
    def validate_random_state_without_shuffle(self) -> "MoabbWithinSubjectSplit":
        """Ensures random_state is None if shuffle is False."""
        if not self.shuffle and self.random_state is not None:
            raise ValueError("random_state must be Null if shuffle is False (scikit-learn requirement).")
        return self


class MoabbCrossSubjectSplit(BaseModel):
    """
    Evaluator settings for MOABB CrossSubjectSplitter.

    Attributes:
        target: The target MOABB class path (aliased to '_target_').
        random_state: Seed for reproducibility.
        cv_class: The scikit-learn cross-validation class (e.g., LeaveOneGroupOut).
    """

    target: Literal["moabb.evaluations.CrossSubjectSplitter"] = Field(alias="_target_")
    random_state: int = Field(ge=0)
    cv_class: Any


class MoabbCrossSessionSplit(BaseModel):
    """
    Evaluator settings for MOABB CrossSessionSplitter.

    Attributes:
        target: The target MOABB class path (aliased to '_target_').
        random_state: Seed for reproducibility.
        cv_class: The scikit-learn cross-validation class (e.g., LeaveOneGroupOut).
        shuffle: Whether to shuffle before splitting.
    """

    target: Literal["moabb.evaluations.CrossSessionSplitter"] = Field(alias="_target_")
    random_state: int | None = Field(default=None, ge=0)
    cv_class: Any | None = None
    shuffle: bool = True

    @model_validator(mode="after")
    def validate_shuffle_cv_class(self) -> "MoabbCrossSessionSplit":
        """Ensures shuffle=False when using LeaveOneGroupOut and handles random_state."""
        cv = str(self.cv_class) if self.cv_class else ""
        # Default in MOABB for CrossSession is LeaveOneGroupOut if cv_class is None
        is_leave_one_group_out = not self.cv_class or "LeaveOneGroupOut" in cv

        if self.shuffle and is_leave_one_group_out:
            raise ValueError(
                "Shuffling is not supported for LeaveOneGroupOut in CrossSessionSplitter. Set shuffle=False or use a different cv_class (e.g., GroupShuffleSplit)."
            )

        if not self.shuffle and self.random_state is not None:
            raise ValueError("random_state must be Null if shuffle is False (scikit-learn requirement).")

        return self


class MoabbSplitConfig(AStageConfig):
    """
    Base configuration for MOABB-based splitting strategies.

    MOABB splitters always produce only train/test folds — no global validation
    data is extracted. Each fold's test set serves as the held-out evaluation
    partition (used by FoldEvaluator in the benchmark pipeline, or for fold-level
    metrics in the training pipeline).
    """

    partition_layout: ClassVar[SplitLayout] = SplitLayout.FOLDS


class SplitMoabbWithinSessionConfig(MoabbSplitConfig):
    """
    Full stage configuration for MOABB Within-Session splitting.
    """

    backend: Literal["moabb_within_session"]
    evaluator: MoabbWithinSessionSplit


class SplitMoabbWithinSubjectConfig(MoabbSplitConfig):
    """
    Full stage configuration for MOABB Within-Subject splitting.
    """

    backend: Literal["moabb_within_subject"]
    evaluator: MoabbWithinSubjectSplit


class SplitMoabbCrossSubjectConfig(MoabbSplitConfig):
    """
    Full stage configuration for MOABB Cross-Subject splitting.
    """

    backend: Literal["moabb_cross_subject"]
    evaluator: MoabbCrossSubjectSplit


class SplitMoabbCrossSessionConfig(MoabbSplitConfig):
    """
    Full stage configuration for MOABB Cross-Session splitting.
    """

    backend: Literal["moabb_cross_session"]
    evaluator: MoabbCrossSessionSplit


SplitConfig = Union[
    SplitGeneralConfig,
    SplitMoabbWithinSessionConfig,
    SplitMoabbWithinSubjectConfig,
    SplitMoabbCrossSubjectConfig,
    SplitMoabbCrossSessionConfig,
]
