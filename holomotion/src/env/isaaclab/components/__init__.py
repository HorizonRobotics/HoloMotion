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


"""Load simulator components only when their public names are requested."""
from importlib import import_module

_EXPORTS = {'build_actions_config': ('holomotion.src.env.isaaclab.components.isaaclab_actions',
                          'build_actions_config'),
 'ActionsCfg': ('holomotion.src.env.isaaclab.components.isaaclab_actions', 'ActionsCfg'),
 'build_scene_config': ('holomotion.src.env.isaaclab.components.isaaclab_scene',
                        'build_scene_config'),
 'MotionTrackingSceneCfg': ('holomotion.src.env.isaaclab.components.isaaclab_scene',
                            'MotionTrackingSceneCfg'),
 'build_simulator_config': ('holomotion.src.env.isaaclab.components.isaaclab_simulator',
                            'build_simulator_config'),
 'build_motion_tracking_commands_config': ('holomotion.src.env.isaaclab.components.isaaclab_motion_tracking_command',
                                           'build_motion_tracking_commands_config'),
 'MoTrack_CommandsCfg': ('holomotion.src.env.isaaclab.components.isaaclab_motion_tracking_command',
                         'MoTrack_CommandsCfg'),
 'build_rewards_config': ('holomotion.src.env.isaaclab.components.isaaclab_rewards',
                          'build_rewards_config'),
 'RewardsCfg': ('holomotion.src.env.isaaclab.components.isaaclab_rewards', 'RewardsCfg'),
 'build_observations_config': ('holomotion.src.env.isaaclab.components.isaaclab_observation',
                               'build_observations_config'),
 'ObservationsCfg': ('holomotion.src.env.isaaclab.components.isaaclab_observation',
                     'ObservationsCfg'),
 'build_terminations_config': ('holomotion.src.env.isaaclab.components.isaaclab_termination',
                               'build_terminations_config'),
 'TerminationsCfg': ('holomotion.src.env.isaaclab.components.isaaclab_termination',
                     'TerminationsCfg'),
 'build_domain_rand_config': ('holomotion.src.env.isaaclab.components.isaaclab_domain_rand',
                              'build_domain_rand_config'),
 'EventsCfg': ('holomotion.src.env.isaaclab.components.isaaclab_domain_rand', 'EventsCfg'),
 'build_curriculum_config': ('holomotion.src.env.isaaclab.components.isaaclab_curriculum',
                             'build_curriculum_config'),
 'CurriculumCfg': ('holomotion.src.env.isaaclab.components.isaaclab_curriculum',
                   'CurriculumCfg'),
 'build_velocity_commands_config': ('holomotion.src.env.isaaclab.components.isaaclab_velocity_tracking_command',
                                    'build_velocity_commands_config'),
 'VelTrack_CommandsCfg': ('holomotion.src.env.isaaclab.components.isaaclab_velocity_tracking_command',
                          'VelTrack_CommandsCfg')}
__all__ = list(_EXPORTS)

def __getattr__(name):
    try:
        module, symbol = _EXPORTS[name]
    except KeyError:
        raise AttributeError(name) from None
    value = getattr(import_module(module), symbol)
    globals()[name] = value
    return value
