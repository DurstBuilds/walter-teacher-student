from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  wrap_to_pi,
)

if TYPE_CHECKING:
  import viser

  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer


class _LockedJoystickAxis:
  """Command axis held at zero when its trained range is unused."""

  def __init__(self) -> None:
    self.value = 0.0


# I/K step forward speed through back, stop, and forward. J/L do the same
# for yaw. The outer positions are half of the slider maximum.
# Viewer starting limits. Training ranges can be tighter than this.
_DEFAULT_AXIS_MAX = {"lin_vel_x": 2.0, "ang_vel_z": 4.0}
# Horizontal length of body +X. Below this the nose is near vertical and yaw
# is not a heading. The heading penalty uses the same gate.
HEADING_FLAT_MIN = 0.25
_AXIS_COMMAND_FRACTION = 0.5
_AXIS_HOTKEYS = (
  (0, "I", 1.0, "Forward"),
  (0, "K", -1.0, "Back"),
  (2, "J", 1.0, "Yaw left"),
  (2, "L", -1.0, "Yaw right"),
)


def _bind_axis_hotkeys(server, enabled, sliders: list) -> None:
  """Bind I/K/J/L to step forward speed and yaw through -1, 0, and 1."""
  for index, key, sign, label in _AXIS_HOTKEYS:
    slider = sliders[index]
    if isinstance(slider, _LockedJoystickAxis):
      continue
    _register_axis_hotkey(server, enabled, slider, key, sign, label)


def _register_axis_hotkey(server, enabled, slider, key: str, sign: float, label: str) -> None:
  """Register one press that enables the joystick and sets this axis."""
  command = server.gui.add_command(
    label,
    description=f"{key} steps this axis through negative, zero, and positive.",
    hotkey=key,
  )

  @command.on_trigger
  def _(_event, _slider=slider, _sign=sign) -> None:
    # Enable is what copies the sliders into the command. Without it, the
    # heading loop still owns yaw.
    enabled.value = True
    _slider.value = _step_axis(_slider, _sign)


def _step_axis(slider, direction: float) -> float:
  """Move one notch among negative, zero, and positive half-max."""
  level = _axis_level(slider)
  if float(slider.value) > level * 0.5:
    state = 1
  elif float(slider.value) < -level * 0.5:
    state = -1
  else:
    state = 0
  stepped = max(-1, min(1, state + int(direction)))
  return stepped * level


def _axis_level(slider) -> float:
  """Half the slider max, snapped to its step. This is the '1' position."""
  step = float(slider.step)
  return round((_AXIS_COMMAND_FRACTION * float(slider.max)) / step) * step


def _sample_range(
  rand: torch.Tensor,
  bounds: tuple[float, float],
  power: float,
) -> torch.Tensor:
  """Draw from ``bounds``. ``power`` below 1 bunches samples toward the top.

  A power of 1 is uniform. A power of 0.5 takes the square root of a unit
  uniform draw, so the density rises linearly and the top of the range is
  twice as likely as the midpoint.
  """
  low, high = bounds
  if high == low or power == 1.0:
    return rand.uniform_(low, high)
  unit = rand.uniform_(0.0, 1.0).pow_(power)
  return low + (high - low) * unit


def _sample_span(
  rand: torch.Tensor,
  low: torch.Tensor,
  high: torch.Tensor,
  power: float,
) -> torch.Tensor:
  """Scale one unit draw into a per-environment ``[low, high]``.

  ``power`` matches :func:`_sample_range`: 1 is uniform, and below 1 the
  density rises toward ``high``. A zero-width span returns ``low``.
  """
  unit = rand.uniform_(0.0, 1.0)
  if power != 1.0:
    unit = unit.pow_(power)
  return low + (high - low) * unit


def _capped_span(
  low: float,
  high: float,
  ceiling: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Intersect ``[low, high]`` with ``±ceiling`` for each environment.

  When a ceiling misses the global range, the sample collapses to the
  global endpoint closest to zero, then clamped into ``±ceiling``.
  """
  capped_high = torch.minimum(ceiling.new_full(ceiling.shape, high), ceiling)
  capped_low = torch.maximum(ceiling.new_full(ceiling.shape, low), -ceiling)
  overlap = capped_low <= capped_high
  # The global endpoint closest to zero, then pulled inside ±ceiling.
  closest = min(max(0.0, low), high)
  nearest = torch.minimum(
    torch.maximum(ceiling.new_full(ceiling.shape, closest), -ceiling),
    ceiling,
  )
  return (
    torch.where(overlap, capped_low, nearest),
    torch.where(overlap, capped_high, nearest),
  )


def _zero_yaw(
  command: torch.Tensor,
  env_ids: torch.Tensor,
  rand: torch.Tensor,
  probability: float,
) -> None:
  """Set yaw to 0 on a random fraction of ``env_ids``."""
  if probability <= 0.0:
    return
  zero = rand.uniform_(0.0, 1.0) <= probability
  command[env_ids[zero], 2] = 0.0


class UniformVelocityCommand(CommandTerm):
  cfg: UniformVelocityCommandCfg

  def __init__(self, cfg: UniformVelocityCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)

    if self.cfg.heading_command and self.cfg.ranges.heading is None:
      raise ValueError("heading_command=True but ranges.heading is set to None.")
    if self.cfg.ranges.heading and not self.cfg.heading_command:
      raise ValueError("ranges.heading is set but heading_command=False.")

    self.robot: Entity = env.scene[cfg.entity_name]

    self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)
    self.vel_command_w = torch.zeros(self.num_envs, 3, device=self.device)
    self.heading_target = torch.zeros(self.num_envs, device=self.device)
    self.heading_error = torch.zeros(self.num_envs, device=self.device)
    # Integrated yaw command. Rewards read it; the next command update writes it.
    self.heading_ref = torch.zeros(self.num_envs, device=self.device)
    self._heading_needs_reset = torch.ones(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self.is_heading_env = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self.is_standing_env = torch.zeros_like(self.is_heading_env)
    self.is_turning_stand_env = torch.zeros_like(self.is_heading_env)
    self._stand_yaw = torch.zeros(self.num_envs, device=self.device)
    self.is_world_env = torch.zeros_like(self.is_heading_env)
    self.is_forward_env = torch.zeros_like(self.is_heading_env)

    self.metrics["error_vel_xy"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_vel_yaw"] = torch.zeros(self.num_envs, device=self.device)

    ride_range = cfg.ranges.ride_height
    if ride_range is None:
      self.ride_height: torch.Tensor | None = None
      self._command_buf: torch.Tensor | None = None
    else:
      # Start at the top of the range. Most resamples stay there.
      self.ride_height = torch.full(
        (self.num_envs,), ride_range[1], device=self.device
      )
      self._command_buf = torch.zeros(self.num_envs, 4, device=self.device)

    # Filled on the first resample from the terrain ceilings and the grid.
    self._ceiling_ready = False
    self._ceiling_tensor: torch.Tensor | None = None
    self._yaw_ceiling_ready = False
    self._yaw_ceiling_tensor: torch.Tensor | None = None

    # Set by create_gui() when the viewer is active.
    self._joystick_enabled: viser.GuiCheckboxHandle | None = None
    self._joystick_sliders: list[viser.GuiSliderHandle] = []
    self._ride_height_slider: viser.GuiSliderHandle | None = None
    self._joystick_get_env_idx: Callable[[], int] | None = None

  @property
  def command(self) -> torch.Tensor:
    if self.ride_height is None or self._command_buf is None:
      return self.vel_command_b
    self._command_buf[:, :3] = self.vel_command_b
    self._command_buf[:, 3] = self.ride_height
    return self._command_buf

  def _update_metrics(self) -> None:
    max_command_time = self.cfg.resampling_time_range[1]
    max_command_step = max_command_time / self._env.step_dt
    self.metrics["error_vel_xy"] += (
      torch.norm(
        self.vel_command_b[:, :2] - self.robot.data.root_link_lin_vel_b[:, :2], dim=-1
      )
      / max_command_step
    )
    self.metrics["error_vel_yaw"] += (
      torch.abs(self.vel_command_b[:, 2] - self.robot.data.root_link_ang_vel_b[:, 2])
      / max_command_step
    )

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    r = torch.empty(len(env_ids), device=self.device)
    self._sample_forward(env_ids, r)
    self.vel_command_b[env_ids, 1] = r.uniform_(*self.cfg.ranges.lin_vel_y)
    self._sample_yaw(env_ids, r)
    _zero_yaw(self.vel_command_b, env_ids, r, self.cfg.zero_ang_vel_prob)
    if self.cfg.heading_command:
      assert self.cfg.ranges.heading is not None
      self.heading_target[env_ids] = r.uniform_(*self.cfg.ranges.heading)
      self.is_heading_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_heading_envs
    self.is_standing_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_standing_envs

    # Randomly assign world-frame envs.
    self.is_world_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_world_envs
    # Copy sampled velocities as world-frame reference for world envs.
    self.vel_command_w[env_ids] = self.vel_command_b[env_ids]

    # Forward-only envs: positive lin_vel_x, zero lateral and angular.
    self.is_forward_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_forward_envs
    fwd_ids = env_ids[self.is_forward_env[env_ids]]
    if len(fwd_ids) > 0:
      self.vel_command_b[fwd_ids, 0] = (
        self.vel_command_b[fwd_ids, 0].abs().clamp(min=0.3)
      )
      self.vel_command_b[fwd_ids, 1] = 0.0
      self.vel_command_b[fwd_ids, 2] = 0.0

    self._cap_forward(env_ids)
    self._resample_ride_height(env_ids, r)
    self._mark_standing_turns(env_ids, r)
    self._cap_yaw(env_ids)
    self._heading_needs_reset[env_ids] = True

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    extras = super().reset(env_ids)
    if self.cfg.init_velocity_prob > 0.0:
      assert isinstance(env_ids, torch.Tensor)
      r = torch.empty(len(env_ids), device=self.device)
      init_ids = env_ids[r.uniform_(0.0, 1.0) < self.cfg.init_velocity_prob]
      if len(init_ids) > 0:
        # Start these envs already moving at the commanded planar velocity.
        # Safe pre-forward: the body-frame write reads orientation from qpos.
        vel_b = torch.zeros(len(init_ids), 6, device=self.device)
        vel_b[:, :2] = self.vel_command_b[init_ids, :2]
        vel_b[:, 5] = self.vel_command_b[init_ids, 2]
        self.robot.write_root_link_velocity_b_to_sim(vel_b, env_ids=init_ids)
    return extras

  def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
    # Pure function of the current state; refreshing all envs is safe.
    del env_ids
    if self.cfg.heading_command:
      self.heading_error = wrap_to_pi(self.heading_target - self.robot.data.heading_w)
      heading_ids = self.is_heading_env.nonzero(as_tuple=False).flatten()
      self.vel_command_b[heading_ids, 2] = torch.clip(
        self.cfg.heading_control_stiffness * self.heading_error[heading_ids],
        min=self.cfg.ranges.ang_vel_z[0],
        max=self.cfg.ranges.ang_vel_z[1],
      )
    # World-frame envs: rotate world-frame linear vel into body frame.
    if self.is_world_env.any():
      w_ids = self.is_world_env.nonzero(as_tuple=False).flatten()
      heading = self.robot.data.heading_w[w_ids]
      cos_h = torch.cos(heading)
      sin_h = torch.sin(heading)
      vx_w = self.vel_command_w[w_ids, 0]
      vy_w = self.vel_command_w[w_ids, 1]
      self.vel_command_b[w_ids, 0] = cos_h * vx_w + sin_h * vy_w
      self.vel_command_b[w_ids, 1] = -sin_h * vx_w + cos_h * vy_w

    self._cap_forward(None)
    self._hold_standing()
    self._cap_yaw(None)

  def _mark_standing_turns(self, env_ids: torch.Tensor, rand: torch.Tensor) -> None:
    """Give a fraction of the new standing commands a yaw rate and no linear speed."""
    self.is_turning_stand_env[env_ids] = False
    fraction = self.cfg.standing_yaw_fraction
    if fraction <= 0.0:
      return
    turn = self.is_standing_env[env_ids] & (rand.uniform_(0.0, 1.0) <= fraction)
    turn_ids = env_ids[turn]
    if len(turn_ids) == 0:
      return
    yaw = self._draw_yaw(turn_ids)
    self.is_turning_stand_env[turn_ids] = True
    self._stand_yaw[turn_ids] = yaw
    self.vel_command_b[turn_ids, :2] = 0.0
    self.vel_command_b[turn_ids, 2] = yaw
    self.vel_command_w[turn_ids, :2] = 0.0

  def _hold_standing(self) -> None:
    """Zero standing commands. Turning stands keep the yaw drawn at resample."""
    standing = self.is_standing_env.nonzero(as_tuple=False).flatten()
    self.vel_command_b[standing, :] = 0.0
    self.vel_command_w[standing, :] = 0.0
    turning = self.is_turning_stand_env.nonzero(as_tuple=False).flatten()
    if len(turning) == 0:
      return
    yaw = self._stand_yaw[turning]
    self.vel_command_b[turning, 2] = yaw
    self.vel_command_w[turning, 2] = yaw

  def _sample_forward(self, env_ids: torch.Tensor, rand: torch.Tensor) -> None:
    """Draw forward speed. A terrain ceiling narrows the global range."""
    bounds = self._forward_bounds(env_ids)
    power = self.cfg.lin_vel_x_power
    if bounds is None:
      self.vel_command_b[env_ids, 0] = _sample_range(
        rand, self.cfg.ranges.lin_vel_x, power
      )
      return
    low, high = bounds
    self.vel_command_b[env_ids, 0] = _sample_span(rand, low, high, power)

  def _cap_forward(self, env_ids: torch.Tensor | None) -> None:
    """Pull the live forward command inside the current terrain ceiling."""
    bounds = self._forward_bounds(env_ids)
    if bounds is None:
      return
    low, high = bounds
    if env_ids is None:
      current = self.vel_command_b[:, 0]
      self.vel_command_b[:, 0] = torch.minimum(torch.maximum(current, low), high)
      return
    current = self.vel_command_b[env_ids, 0]
    self.vel_command_b[env_ids, 0] = torch.minimum(torch.maximum(current, low), high)

  def _forward_bounds(
    self, env_ids: torch.Tensor | None
  ) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Per-environment forward limits, or ``None`` when no ceiling applies."""
    table = self._ceiling_table()
    if table is None:
      return None
    terrain = getattr(self._env.scene, "terrain", None)
    types = getattr(terrain, "terrain_types", None)
    if types is None:
      return None
    picked = types if env_ids is None else types[env_ids]
    low, high = self.cfg.ranges.lin_vel_x
    return _capped_span(low, high, table[picked])

  def _ceiling_table(self) -> torch.Tensor | None:
    """Forward ceilings in sub-terrain order. ``None`` leaves the range alone."""
    if self._ceiling_ready:
      return self._ceiling_tensor
    self._ceiling_ready = True
    self._ceiling_tensor = self._build_ceiling_table(
      self.cfg.lin_vel_x_ceiling, self.cfg.ranges.lin_vel_x
    )
    return self._ceiling_tensor

  def _build_ceiling_table(
    self,
    ceilings: dict[str, float] | None,
    span: tuple[float, float],
  ) -> torch.Tensor | None:
    """One ceiling per generator column. Missing names use the global max."""
    if not ceilings:
      return None
    terrain = getattr(self._env.scene, "terrain", None)
    generator = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
    if generator is None:
      return None
    low, high = span
    fallback = max(abs(low), abs(high))
    values = [float(ceilings.get(name, fallback)) for name in generator.sub_terrains]
    return torch.tensor(values, device=self.device, dtype=self.vel_command_b.dtype)

  def _sample_yaw(self, env_ids: torch.Tensor, rand: torch.Tensor) -> None:
    """Draw yaw rate. A terrain ceiling narrows the global range."""
    bounds = self._yaw_bounds(env_ids)
    if bounds is None:
      self.vel_command_b[env_ids, 2] = rand.uniform_(*self.cfg.ranges.ang_vel_z)
      return
    low, high = bounds
    self.vel_command_b[env_ids, 2] = _sample_span(rand, low, high, 1.0)

  def _draw_yaw(self, env_ids: torch.Tensor) -> torch.Tensor:
    """Uniform yaw for a fresh draw, inside the terrain ceiling when one applies."""
    rand = torch.empty(len(env_ids), device=self.device)
    bounds = self._yaw_bounds(env_ids)
    if bounds is None:
      return rand.uniform_(*self.cfg.ranges.ang_vel_z)
    low, high = bounds
    return _sample_span(rand, low, high, 1.0)

  def _cap_yaw(self, env_ids: torch.Tensor | None) -> None:
    """Pull the live yaw command inside the current terrain ceiling."""
    bounds = self._yaw_bounds(env_ids)
    if bounds is None:
      return
    low, high = bounds
    if env_ids is None:
      current = self.vel_command_b[:, 2]
      self.vel_command_b[:, 2] = torch.minimum(torch.maximum(current, low), high)
      return
    current = self.vel_command_b[env_ids, 2]
    self.vel_command_b[env_ids, 2] = torch.minimum(torch.maximum(current, low), high)

  def _yaw_bounds(
    self, env_ids: torch.Tensor | None
  ) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Per-environment yaw limits, or ``None`` when no ceiling applies."""
    table = self._yaw_ceiling_table()
    if table is None:
      return None
    terrain = getattr(self._env.scene, "terrain", None)
    types = getattr(terrain, "terrain_types", None)
    if types is None:
      return None
    picked = types if env_ids is None else types[env_ids]
    low, high = self.cfg.ranges.ang_vel_z
    return _capped_span(low, high, table[picked])

  def _yaw_ceiling_table(self) -> torch.Tensor | None:
    """Yaw ceilings in sub-terrain order. ``None`` leaves the range alone."""
    if self._yaw_ceiling_ready:
      return self._yaw_ceiling_tensor
    self._yaw_ceiling_ready = True
    self._yaw_ceiling_tensor = self._build_ceiling_table(
      self.cfg.ang_vel_z_ceiling, self.cfg.ranges.ang_vel_z
    )
    return self._yaw_ceiling_tensor

  def _resample_ride_height(self, env_ids: torch.Tensor, rand: torch.Tensor) -> None:
    """Sample torso ride height. A fixed fraction is forced to the maximum."""
    if self.ride_height is None:
      return
    ride_range = self.cfg.ranges.ride_height
    assert ride_range is not None
    low, high = ride_range
    if high <= low:
      self.ride_height[env_ids] = high
      return
    self.ride_height[env_ids] = rand.uniform_(low, high)
    at_max = rand.uniform_(0.0, 1.0) <= self.cfg.rel_max_ride_height_envs
    self.ride_height[env_ids[at_max]] = high

  # GUI.

  def create_gui(
    self,
    name: str,
    server: viser.ViserServer,
    get_env_idx: Callable[[], int],
    on_change: Callable[[], None] | None = None,
    request_action: Callable[[str, Any], None] | None = None,
  ) -> None:
    """Twist joystick: body-frame velocity for the selected environment."""
    from viser import Icon

    ranges = self.cfg.ranges

    axes = [
      ("lin_vel_x", ranges.lin_vel_x[1]),
      ("lin_vel_y", ranges.lin_vel_y[1]),
      ("ang_vel_z", ranges.ang_vel_z[1]),
    ]
    sliders: list = []

    with server.gui.add_folder(name.capitalize()):
      enabled = server.gui.add_checkbox("Enable", initial_value=False)

      for label, max_val in axes:
        # A locked axis (for example lateral speed fixed at 0) cannot host a
        # slider: Viser requires the initial value to sit inside [min, max],
        # and the max-range slider starts at 0.1.
        if max_val < 0.1:
          sliders.append(_LockedJoystickAxis())
          continue
        limit = max(max_val, _DEFAULT_AXIS_MAX.get(label, max_val))
        max_input = server.gui.add_slider(
          f"Max {label}",
          initial_value=limit,
          step=0.1,
          min=0.1,
          max=10.0,
        )
        slider = server.gui.add_slider(
          label,
          min=-limit,
          max=limit,
          step=0.05,
          initial_value=0.0,
        )

        @max_input.on_update
        def _(_ev, _s=slider, _m=max_input) -> None:
          _s.min = -_m.value
          _s.max = _m.value

        sliders.append(slider)

      ride_slider = None
      if ranges.ride_height is not None:
        ride_low, ride_high = ranges.ride_height
        ride_slider = server.gui.add_slider(
          "ride_height",
          min=ride_low,
          max=ride_high,
          step=0.05,
          initial_value=ride_high,
        )

      zero_btn = server.gui.add_button("Zero", icon=Icon.SQUARE_X)

      @zero_btn.on_click
      def _(_) -> None:
        for s in sliders:
          s.value = 0.0
        # Zero clears velocity. Ride height 0 is a crouch, so return to full height.
        if ride_slider is not None and ranges.ride_height is not None:
          ride_slider.value = ranges.ride_height[1]

      server.gui.add_markdown(
        "Keys: **I**/**K** step forward speed and **J**/**L** step yaw "
        "through negative, stop, and positive (half of that axis max).\n\n"
        "With **Enable** checked, the sliders override the command for the "
        "selected environment. Leg pose and motors are on the **Actions** tab."
      )

    _bind_axis_hotkeys(server, enabled, sliders)

    self._joystick_enabled = enabled
    self._joystick_sliders = sliders
    self._ride_height_slider = ride_slider
    self._joystick_get_env_idx = get_env_idx

  def compute(
    self, dt: float | torch.Tensor, env_ids: torch.Tensor | None = None
  ) -> None:
    super().compute(dt, env_ids)
    self._apply_joystick()
    self._advance_heading_ref(dt, env_ids)

  def _apply_joystick(self) -> None:
    """Copy the viewer sliders into the selected environment's command."""
    if self._joystick_enabled is None or not self._joystick_enabled.value:
      return
    assert self._joystick_get_env_idx is not None
    idx = self._joystick_get_env_idx()
    for i, slider in enumerate(self._joystick_sliders):
      self.vel_command_b[idx, i] = slider.value
    if self._ride_height_slider is not None and self.ride_height is not None:
      self.ride_height[idx] = self._ride_height_slider.value

  def _advance_heading_ref(
    self,
    dt: float | torch.Tensor,
    env_ids: torch.Tensor | None,
  ) -> None:
    """Snap a new command to the current yaw, or integrate the yaw command.

    A resampled step is not also integrated. Near vertical the measured yaw
    is left unused, and the flag is cleared so a later upright pose does not
    adopt that swerve as the new reference.
    """
    ids: slice | torch.Tensor = slice(None) if env_ids is None else env_ids
    omega = self.vel_command_b[ids, 2]
    step = dt[ids] if isinstance(dt, torch.Tensor) else dt
    # A full-env index is a view of the flag buffer. Copy it before the clear.
    marked = self._heading_needs_reset[ids].clone()
    snap = marked & self._heading_is_usable()[ids]
    current = self.heading_ref[ids]
    advanced = wrap_to_pi(current + omega * step)
    updated = torch.where(
      snap,
      self.robot.data.heading_w[ids],
      torch.where(~marked, advanced, current),
    )
    self.heading_ref[ids] = updated
    self._heading_needs_reset[ids] = False

  def _heading_is_usable(self) -> torch.Tensor:
    """True when body +X is far enough from vertical to define yaw."""
    forward = quat_apply(
      self.robot.data.root_link_quat_w, self.robot.data.forward_vec_b
    )
    length = torch.linalg.vector_norm(forward[:, :2], dim=-1)
    return length >= HEADING_FLAT_MIN

  # Visualization.

  def _debug_vis_impl(self, visualizer: "DebugVisualizer") -> None:
    """Draw velocity arrows and the integrated heading reference."""
    env_indices = visualizer.get_env_indices(self.num_envs)
    if not env_indices:
      return

    cmds = self.command.cpu().numpy()
    headings = self.heading_ref.detach().cpu().numpy()
    base_pos_ws = self.robot.data.root_link_pos_w.cpu().numpy()
    base_quat_w = self.robot.data.root_link_quat_w
    base_mat_ws = matrix_from_quat(base_quat_w).cpu().numpy()
    lin_vel_bs = self.robot.data.root_link_lin_vel_b.cpu().numpy()
    ang_vel_bs = self.robot.data.root_link_ang_vel_b.cpu().numpy()

    scale = self.cfg.viz.scale
    z_offset = self.cfg.viz.z_offset

    for batch in env_indices:
      base_pos_w = base_pos_ws[batch]
      base_mat_w = base_mat_ws[batch]
      cmd = cmds[batch]
      lin_vel_b = lin_vel_bs[batch]
      ang_vel_b = ang_vel_bs[batch]

      # Skip if robot appears uninitialized (at origin).
      if np.linalg.norm(base_pos_w) < 1e-6:
        continue

      # Helper to transform local to world coordinates.
      def local_to_world(
        vec: np.ndarray, pos: np.ndarray = base_pos_w, mat: np.ndarray = base_mat_w
      ) -> np.ndarray:
        return pos + mat @ vec

      # Command linear velocity arrow (blue).
      cmd_lin_from = local_to_world(np.array([0, 0, z_offset]) * scale)
      cmd_lin_to = local_to_world(
        (np.array([0, 0, z_offset]) + np.array([cmd[0], cmd[1], 0])) * scale
      )
      visualizer.add_arrow(
        cmd_lin_from, cmd_lin_to, color=(0.2, 0.2, 0.6, 0.6), width=0.015
      )

      # Command angular velocity arrow (green).
      cmd_ang_from = cmd_lin_from
      cmd_ang_to = local_to_world(
        (np.array([0, 0, z_offset]) + np.array([0, 0, cmd[2]])) * scale
      )
      visualizer.add_arrow(
        cmd_ang_from, cmd_ang_to, color=(0.2, 0.6, 0.2, 0.6), width=0.015
      )

      # Actual linear velocity arrow (cyan).
      act_lin_from = local_to_world(np.array([0, 0, z_offset]) * scale)
      act_lin_to = local_to_world(
        (np.array([0, 0, z_offset]) + np.array([lin_vel_b[0], lin_vel_b[1], 0])) * scale
      )
      visualizer.add_arrow(
        act_lin_from, act_lin_to, color=(0.0, 0.6, 1.0, 0.7), width=0.015
      )

      # Actual angular velocity arrow (light green).
      act_ang_from = act_lin_from
      act_ang_to = local_to_world(
        (np.array([0, 0, z_offset]) + np.array([0, 0, ang_vel_b[2]])) * scale
      )
      visualizer.add_arrow(
        act_ang_from, act_ang_to, color=(0.0, 1.0, 0.4, 0.7), width=0.015
      )
      self._add_heading_arrow(
        visualizer, base_pos_w, float(headings[batch]), scale, z_offset
      )

  def _add_heading_arrow(
    self,
    visualizer: "DebugVisualizer",
    base_pos_w: np.ndarray,
    heading: float,
    scale: float,
    z_offset: float,
  ) -> None:
    """Draw the heading reference as a horizontal world arrow.

    Velocity arrows rotate with the body. This one stays on the reference
    yaw, so a swerve leaves it pointing the way the robot should face.
    """
    start = np.array([base_pos_w[0], base_pos_w[1], base_pos_w[2] + z_offset])
    direction = np.array([np.cos(heading), np.sin(heading), 0.0]) * scale
    visualizer.add_arrow(
      start, start + direction, color=(1.0, 0.55, 0.1, 0.9), width=0.02
    )


@dataclass(kw_only=True)
class UniformVelocityCommandCfg(CommandTermCfg):
  entity_name: str
  heading_command: bool = False
  heading_control_stiffness: float = 1.0
  rel_standing_envs: float = 0.0
  standing_yaw_fraction: float = 0.0
  """Share of standing commands that keep a yaw rate from ``ranges.ang_vel_z``.

  The rest are a full stop. This draw skips ``zero_ang_vel_prob``, so the
  turn is not cancelled. Linear velocity stays at zero either way."""
  rel_heading_envs: float = 1.0
  rel_world_envs: float = 0.0
  """Fraction of environments that use world-frame velocity commands.
  World-frame envs sample linear velocity in world frame and rotate to body
  frame each step, so the command direction stays fixed in the world."""
  rel_forward_envs: float = 0.0
  """Fraction of environments that receive forward-only commands (positive
  lin_vel_x, zero lin_vel_y and ang_vel_z). Increases training coverage for
  straight-line walking, which is important for stair climbing."""
  rel_max_ride_height_envs: float = 0.0
  """Fraction of resamples forced to the top of ``ranges.ride_height``.
  Ignored when ride height is disabled."""
  init_velocity_prob: float = 0.0
  """Probability that an env starts its episode already moving at its sampled
  planar command velocity. Applied on reset only."""
  lin_vel_x_power: float = 1.0
  """Exponent on a unit uniform draw before it is scaled into ``lin_vel_x``.
  1 is uniform. Below 1 the density rises toward the top of the range."""
  lin_vel_x_ceiling: dict[str, float] | None = None
  """Maximum |forward command| in m/s, keyed by sub-terrain name.

  The draw stays inside ``ranges.lin_vel_x``, then this ceiling cuts it.
  ``None``, an empty map, or a scene with no generator leaves the range
  alone. A name missing from the map uses the global max."""
  ang_vel_z_ceiling: dict[str, float] | None = None
  """Maximum |yaw command| in rad/s, keyed by sub-terrain name.

  The draw stays inside ``ranges.ang_vel_z``, then this ceiling cuts it.
  Standing turns use the same window. ``None``, an empty map, or a scene
  with no generator leaves the range alone. A name missing from the map
  uses the global max. A column change clamps the live yaw on the next step."""
  zero_ang_vel_prob: float = 0.0
  """Chance a resampled yaw rate is set to 0. Independent of standing.

  A full stop still zeros yaw. A standing turn draws a new yaw afterward."""

  @dataclass
  class Ranges:
    lin_vel_x: tuple[float, float]
    lin_vel_y: tuple[float, float]
    ang_vel_z: tuple[float, float]
    heading: tuple[float, float] | None = None
    ride_height: tuple[float, float] | None = None
    """Optional ``[min, max]`` torso ride-height command in ``[0, 1]``.
    When set, ``command`` is ``[vx, vy, yaw, ride_height]``."""

  ranges: Ranges

  @dataclass
  class VizCfg:
    z_offset: float = 0.2
    scale: float = 0.5

  viz: VizCfg = field(default_factory=VizCfg)

  def build(self, env: ManagerBasedRlEnv) -> UniformVelocityCommand:
    return UniformVelocityCommand(self, env)

  def __post_init__(self):
    if self.heading_command and self.ranges.heading is None:
      raise ValueError(
        "The velocity command has heading commands active (heading_command=True) but "
        "the `ranges.heading` parameter is set to None."
      )
