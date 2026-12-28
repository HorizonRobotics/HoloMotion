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



import sys
import threading

from loguru import logger
import mujoco
import numpy as np

pynput_kb = None
try:
    import pynput.keyboard as pynput_kb

    PYNPUT_AVAILABLE = True
except ImportError:
    PYNPUT_AVAILABLE = False
    if "headless" in sys.argv and "false" in sys.argv:
        logger.warning("pynput not available, keyboard control disabled")

class OffscreenRenderer:
    """Minimal offscreen renderer for MuJoCo frames."""

    def __init__(
        self,
        model,
        height: int,
        width: int,
        distance: float | None = None,
        azimuth: float | None = None,
        elevation: float | None = None,
    ):
        self.model = model
        self.height = height
        self.width = width

        self._overlay_callback = None

        self._gl_ctx = mujoco.GLContext(width, height)
        self._gl_ctx.make_current()

        self._scene = mujoco.MjvScene(model, maxgeom=1000)
        self._cam = mujoco.MjvCamera()
        self._opt = mujoco.MjvOption()
        mujoco.mjv_defaultFreeCamera(model, self._cam)
        self.set_align_view(
            distance=distance,
            azimuth=azimuth,
            elevation=elevation,
        )

        self._con = mujoco.MjrContext(
            model,
            mujoco.mjtFontScale.mjFONTSCALE_100,
        )
        self._rgb = np.zeros((height, width, 3), dtype=np.uint8)
        self._viewport = mujoco.MjrRect(0, 0, width, height)

    def set_overlay_callback(self, callback) -> None:
        """Register a callback to draw custom geoms into the scene each frame."""
        self._overlay_callback = callback

    def render(self, data) -> np.ndarray:
        mujoco.mjv_updateScene(
            self.model,
            data,
            self._opt,
            None,
            self._cam,
            mujoco.mjtCatBit.mjCAT_ALL.value,
            self._scene,
        )
        if self._overlay_callback is not None:
            self._overlay_callback(self._scene)
        mujoco.mjr_render(self._viewport, self._scene, self._con)
        mujoco.mjr_readPixels(self._rgb, None, self._viewport, self._con)
        return np.flipud(self._rgb)

    def set_align_view(
        self,
        lookat: np.ndarray | None = None,
        distance: float | None = None,
        azimuth: float | None = None,
        elevation: float | None = None,
    ):
        """Set camera to 'align' preset view (default azimuth=60, elevation=-20).

        Args:
            lookat: Optional lookat point [x, y, z]. If None, uses current lookat.
            distance: Optional camera distance from lookat point. If None, uses current distance.
        """
        self._cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        if azimuth is None:
            self._cam.azimuth = 60.0  # Side view (looking along Y-axis)
        else:
            self._cam.azimuth = float(azimuth)
        if elevation is None:
            self._cam.elevation = -20.0  # Slight downward angle
        else:
            self._cam.elevation = float(elevation)
        if lookat is not None:
            self._cam.lookat = np.asarray(lookat, dtype=np.float32)
        if distance is not None:
            self._cam.distance = float(distance)

    def close(self):
        self._gl_ctx.free()


class VelocityKeyboardHandler:
    """Keyboard handler for interactive velocity commands using WASD and JL keys."""

    def __init__(
        self,
        vx_increment: float = 0.1,
        vy_increment: float = 0.1,
        vyaw_increment: float = 0.05,
        vx_limits: tuple = (-0.5, 1.0),
        vy_limits: tuple = (-0.3, 0.3),
        vyaw_limits: tuple = (-0.5, 0.5),
    ):
        self.vx_increment = vx_increment
        self.vy_increment = vy_increment
        self.vyaw_increment = vyaw_increment

        # Velocity limits from training config
        self.vx_min, self.vx_max = vx_limits
        self.vy_min, self.vy_max = vy_limits
        self.vyaw_min, self.vyaw_max = vyaw_limits

        self.vx = 0.0
        self.vy = 0.0
        self.vyaw = 0.0

        self._listener = None
        self._lock = threading.Lock()

    def start_listener(self):
        """Start keyboard listener thread (requires pynput)."""
        if not PYNPUT_AVAILABLE:
            logger.warning("pynput not available, keyboard control disabled")
            return

        def on_press(key):
            try:
                if hasattr(key, "char") and key.char:
                    self._handle_key(key.char)
            except AttributeError:
                pass

        self._listener = pynput_kb.Listener(on_press=on_press)
        self._listener.start()
        logger.info(
            f"Keyboard listener started. Velocity limits: "
            f"vx=[{self.vx_min:.1f},{self.vx_max:.1f}], "
            f"vy=[{self.vy_min:.1f},{self.vy_max:.1f}], "
            f"vyaw=[{self.vyaw_min:.1f},{self.vyaw_max:.1f}]"
        )

    def stop_listener(self):
        """Stop keyboard listener thread."""
        if self._listener is not None:
            self._listener.stop()
            self._listener = None

    def get_velocity_command(self) -> np.ndarray:
        """Get velocity command [vx, vy, vyaw].

        Returns:
            Velocity command [vx, vy, vyaw]
        """
        with self._lock:
            return np.array([self.vx, self.vy, self.vyaw], dtype=np.float32)

    def _handle_key(self, char: str):
        """Handle keyboard press events."""
        with self._lock:
            # W/S for vx (forward/backward)
            if char in ["W", "w"]:
                self.vx = np.clip(
                    self.vx + self.vx_increment, self.vx_min, self.vx_max
                )
                logger.info(
                    f"[W] vx={self.vx:.2f}, vy={self.vy:.2f}, vyaw={self.vyaw:.2f}"
                )
            elif char in ["S", "s"]:
                self.vx = np.clip(
                    self.vx - self.vx_increment, self.vx_min, self.vx_max
                )
                logger.info(
                    f"[S] vx={self.vx:.2f}, vy={self.vy:.2f}, vyaw={self.vyaw:.2f}"
                )
            # A/D for vy (left/right)
            elif char in ["A", "a"]:
                self.vy = np.clip(
                    self.vy + self.vy_increment, self.vy_min, self.vy_max
                )
                logger.info(
                    f"[A] vx={self.vx:.2f}, vy={self.vy:.2f}, vyaw={self.vyaw:.2f}"
                )
            elif char in ["D", "d"]:
                self.vy = np.clip(
                    self.vy - self.vy_increment, self.vy_min, self.vy_max
                )
                logger.info(
                    f"[D] vx={self.vx:.2f}, vy={self.vy:.2f}, vyaw={self.vyaw:.2f}"
                )
            # J/L for vyaw (turn left/right)
            elif char in ["J", "j"]:
                self.vyaw = np.clip(
                    self.vyaw + self.vyaw_increment,
                    self.vyaw_min,
                    self.vyaw_max,
                )
                logger.info(
                    f"[J] vx={self.vx:.2f}, vy={self.vy:.2f}, vyaw={self.vyaw:.2f}"
                )
            elif char in ["L", "l"]:
                self.vyaw = np.clip(
                    self.vyaw - self.vyaw_increment,
                    self.vyaw_min,
                    self.vyaw_max,
                )
                logger.info(
                    f"[L] vx={self.vx:.2f}, vy={self.vy:.2f}, vyaw={self.vyaw:.2f}"
                )
            # Space to reset all
            elif char == " ":
                self.vx = 0.0
                self.vy = 0.0
                self.vyaw = 0.0
                logger.info("[Space] Command reset to zero")
            # X to stop (emergency brake)
            elif char in ["X", "x"]:
                self.vx = 0.0
                self.vy = 0.0
                self.vyaw = 0.0
                logger.info("[X] Emergency stop - all velocities set to zero")
