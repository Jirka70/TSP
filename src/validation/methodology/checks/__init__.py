"""Built-in methodology checks. Importing this package registers them."""

from src.validation.methodology.checks import (  # noqa: F401
    augmentation_runtime_checks,
    preprocessing_checks,
    runtime_checks,
    split_runtime_checks,
    static_checks,
    training_run_checks,
)

__all__ = [
    "augmentation_runtime_checks",
    "preprocessing_checks",
    "runtime_checks",
    "split_runtime_checks",
    "static_checks",
    "training_run_checks",
]
