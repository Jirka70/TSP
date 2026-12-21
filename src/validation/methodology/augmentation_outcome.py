"""Data of the ``after_augmentation`` runtime checkpoint."""

from __future__ import annotations

from dataclasses import dataclass

from src.types.dto.split.dataset_split_dto import DatasetSplitDTO


@dataclass(frozen=True)
class AugmentationOutcome:
    """The split before and after the augmentation stage.

    Runtime checks compare both to find out what the augmentation actually changed.

    Attributes:
        split: Input of the augmentation stage (output of the splitter).
        augmented_split: Output of the augmentation stage.
    """

    split: DatasetSplitDTO
    augmented_split: DatasetSplitDTO
