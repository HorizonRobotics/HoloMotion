# Project HoloMotion
#
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.


import os
from collections.abc import Mapping
from typing import Any, Generator

import torch
import torch.nn as nn
from loguru import logger
from tabulate import tabulate
from tensordict import TensorDict, tensorclass


class EpisodeStatistics:
    """The PPO100-completed-episode buffers, shared with other collectors."""

    def __init__(self, num_envs, device):
        from collections import deque
        self.rewbuffer = deque(maxlen=100)
        self.lenbuffer = deque(maxlen=100)
        self.cur_reward_sum = torch.zeros(num_envs, dtype=torch.float, device=device)
        self.cur_episode_length = torch.zeros(num_envs, dtype=torch.float, device=device)

    def record(self, rewards, dones):
        self.cur_reward_sum += rewards
        self.cur_episode_length += 1

        done_ids = (dones > 0).nonzero(as_tuple=False)
        self.rewbuffer.extend(
            self.cur_reward_sum[done_ids][:, 0].cpu().numpy().tolist()
        )
        self.lenbuffer.extend(
            self.cur_episode_length[done_ids][:, 0].cpu().numpy().tolist()
        )
        self.cur_reward_sum[done_ids] = 0
        self.cur_episode_length[done_ids] = 0

    def means(self):
        import statistics
        return dict(ppo_mean_reward=statistics.mean(self.rewbuffer) if self.rewbuffer else None,
                    ppo_mean_episode_length=statistics.mean(self.lenbuffer) if self.lenbuffer else None,
                    ppo_recent_completed_episodes=len(self.rewbuffer))
