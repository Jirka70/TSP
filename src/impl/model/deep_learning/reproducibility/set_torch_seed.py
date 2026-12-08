import random

import numpy as np
import torch


def set_torch_seed(seed: int | None, deterministic: bool = False) -> None:
    """Configure determinism independently of the optional seed."""
    if seed is not None:
        _seed_random_generators(seed)
    torch.backends.cudnn.deterministic = deterministic
    if deterministic:
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(deterministic, warn_only=deterministic)


def _seed_random_generators(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
