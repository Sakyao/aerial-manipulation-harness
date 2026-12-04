"""Global RNG seeding for reproducible runs."""

import random

import numpy as np


class Seed:
    @staticmethod
    def setSeedGlobal(seed):
        random.seed(seed)
        np.random.seed(seed)
        try:
            import torch

            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        except Exception:
            pass