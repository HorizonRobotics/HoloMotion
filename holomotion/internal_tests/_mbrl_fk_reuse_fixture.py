"""Shared trainer setup for internal rollout-execution comparisons."""
from dataclasses import replace

import torch

from holomotion.internal_tests._mbrl_accumulation_fixture import make_trainer, make_batch, NoDistributed


def setup_trainer(*, accumulation=1):
    torch.set_num_threads(1)
    trainer = make_trainer(accumulation=accumulation, critic=True, horizon=4, distributed=NoDistributed())
    trainer.config = replace(trainer.config, batched_rollout_values=True)
    return trainer
