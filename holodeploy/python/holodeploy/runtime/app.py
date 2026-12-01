"""Assemble a runnable system from a profile YAML (configs/profiles/*.yaml)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from holodeploy.collection.recorder import EpisodeRecorder
from holodeploy.commands.arbiter import CommandArbiter
from holodeploy.commands.source import CommandSource, create_source
from holodeploy.controllers.base import Controller, create_controller
from holodeploy.core.config import apply_overrides, expand_env, load_yaml
from holodeploy.hal.base import RobotInterface, create_hal
from holodeploy.robots.spec import RobotSpec, robot_from_dict
from holodeploy.runtime.loop import ControlLoop


@dataclass
class System:
    cfg: dict[str, Any]
    robot: RobotSpec
    hal: RobotInterface
    controller: Controller
    sources: dict[str, CommandSource]
    arbiter: CommandArbiter
    recorder: EpisodeRecorder | None
    loop: ControlLoop
    server: Any = None


def load_profile(path: str, overrides: list[str] | None = None) -> dict[str, Any]:
    cfg = apply_overrides(load_yaml(path), overrides or [])
    return expand_env(cfg)


def build_system(cfg: dict[str, Any], *, load_models: bool = True) -> System:
    robot = robot_from_dict(cfg["robot"])
    hal_cfg = dict(cfg.get("hal") or {"kind": robot.transport.get("kind", "mujoco")})
    kind = hal_cfg.pop("kind")
    hal = create_hal(kind, robot, **hal_cfg)
    controller = create_controller(robot, cfg["controller"])
    if load_models:
        controller.load()
    sources = {name: create_source(name, sc) for name, sc in (cfg.get("sources") or {}).items()}
    arbiter = CommandArbiter(cfg.get("arbiter") or {}, sources)
    rec_cfg = cfg.get("recording") or {}
    recorder = None
    if rec_cfg.get("enabled", False):
        info = controller.info
        recorder = EpisodeRecorder(
            rec_cfg.get("root", "~/holodeploy_data/episodes"),
            control_hz=info.control_hz,
            chunk_s=float(rec_cfg.get("chunk_s", 10.0)),
            base_meta={
                "task": rec_cfg.get("task", ""),
                "instruction": rec_cfg.get("instruction", ""),
                "operator": rec_cfg.get("operator", ""),
                "robot": robot.name,
                "profile": cfg.get("_source", ""),
                "controller": {
                    "name": info.name,
                    "kind": info.kind,
                    "model_files": info.model_files,
                    "model_sha256": info.model_sha256,
                },
            },
        )
    loop = ControlLoop(robot, hal, controller, sources, arbiter, recorder=recorder,
                       cfg=cfg.get("runtime") or {})
    system = System(cfg, robot, hal, controller, sources, arbiter, recorder, loop)
    srv_cfg = cfg.get("episode_server") or {}
    if srv_cfg.get("enabled", False):
        from holodeploy.collection.episode_server import EpisodeServer

        system.server = EpisodeServer(loop, host=srv_cfg.get("host", "0.0.0.0"),
                                      port=int(srv_cfg.get("port", 18080)),
                                      allow_motion_events=bool(srv_cfg.get("allow_motion_events",
                                                                           False)))
    return system


def run_system(system: System, duration_s: float | None = None) -> None:
    if system.server is not None:
        system.server.start()
    try:
        system.loop.run(duration_s)
    finally:
        if system.server is not None:
            system.server.stop()
