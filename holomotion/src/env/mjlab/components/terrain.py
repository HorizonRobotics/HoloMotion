# Project HoloMotion
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
"""Compose Holo rough settings into native mjlab terrain scaffolding.

Heightfields use mjlab's native interpolation/contact geometry, not PhysX mesh
equivalence. Noise quantization is intentionally retained (including a step
larger than the configured range); it must not be silently smoothed away.
"""

import numpy as np
import torch
from mjlab.terrains import HfRandomUniformTerrainCfg
from mjlab.terrains.terrain_entity import TerrainEntityCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg


class HoloRandomUniformTerrainCfg(HfRandomUniformTerrainCfg):
    """Keep native geometry; restore Holo's central +/-1 m spawn-height rule.

    Native generation normalizes the heightfield into its physical local frame.
    The spawn origin must use that same frame, rather than the noise midpoint.
    No extra random draws or geometry changes are introduced.
    """

    def function(self, difficulty, spec, rng):
        output = super().function(difficulty, spec, rng)
        geometry = output.geometries[0]
        field = geometry.hfield
        heights = np.asarray(field.userdata).reshape(field.nrow, field.ncol)
        window = []
        for size, count in zip(self.size, heights.shape):
            start = max(0, int((size * .5 - 1.) / self.horizontal_scale))
            stop = min(count, int((size * .5 + 1.) / self.horizontal_scale))
            if stop <= start:
                raise ValueError("Terrain central spawn-height window is empty")
            window.append(slice(start, stop))
        output.origin[2] = (
            np.max(heights[tuple(window)]) * field.size[2] + geometry.geom.pos[2]
        )
        return output


def terrain_cfg(config, *, seed):
    if config["terrain_type"] == "plane":
        return TerrainEntityCfg(terrain_type="plane")
    if config["terrain_type"] != "generator":
        raise ValueError("Only plane and generator terrain are supported")
    generator = config["generator"]
    patches = {}
    for name, params in generator["sub_terrains"].items():
        if params["type"] != "random_uniform":
            raise ValueError(f"Unsupported active terrain: {params['type']}")
        patches[name] = HoloRandomUniformTerrainCfg(
            proportion=params["proportion"], size=tuple(generator["size"]),
            noise_range=tuple(params["noise_range"]), noise_step=params["noise_step"],
            downsampled_scale=params["downsampled_scale"],
            horizontal_scale=generator["horizontal_scale"],
            vertical_scale=generator["vertical_scale"], scale_with_difficulty=False)
    return TerrainEntityCfg(terrain_type="generator",
        max_init_terrain_level=config.get("max_init_terrain_level"),
        terrain_generator=TerrainGeneratorCfg(seed=seed, curriculum=False,
            size=tuple(generator["size"]), num_rows=generator["num_rows"],
            num_cols=generator["num_cols"], border_width=generator["border_width"],
            difficulty_range=tuple(generator["difficulty_range"]),
            color_scheme=generator["color_scheme"], sub_terrains=patches))


def randomize_spawn_origins(origins, config):
    """One-time startup XY offsets, matching committed RandomSpawn importer.

    Heights retain Holo central-window origins; episode reset does not resample these
    offsets in the committed baseline. Mutates the scene-owned origins tensor.
    """
    if not config.get("random_spawn", False):
        return
    size = config["generator"]["size"]
    margin = max(0., float(config.get("random_spawn_margin", 0.)))
    if margin >= .5 * min(size):
        margin = 0.
    for axis in range(2):
        extent = size[axis] * .5 - margin
        origins[:, axis] += torch.empty_like(origins[:, axis]).uniform_(-extent, extent)
