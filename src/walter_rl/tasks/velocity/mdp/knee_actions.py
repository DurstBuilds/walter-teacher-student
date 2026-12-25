"""Knee sin-pose and a shared tumble speed.

Each knee command is clamped to ``[0, 1]`` and lifts whichever wheel is
currently forward on that shin. The world shin angle is the hip joint plus
the signed knee joint. Both hinges rotate about torso +Y, so the angles
add. The front-left and back-right knee axes point along -Y, so a positive
joint angle is the opposite rotation on those two. Command 0 leaves the
wheel-pair axis horizontal. Command 1 lifts the forward wheel of every
shin. Wheel 1 starts at +X, so that lift is world angle ``-asin`` while
``cos`` of the shin is non-negative. After a half-turn tumble wheel 2 is
forward, and the same lift is ``π - asin``.

``knee_tumble`` is one extra action. Above its threshold every knee gets the
same joint speed, ``(raw - threshold) * scale`` rad/s, and the sin pose is
not applied. When the action falls back through the threshold, each knee
keeps turning forward at ``KNEE_TUMBLE_COAST_SPEED`` while its shin is still
short of the commanded angle by more than ``KNEE_TUMBLE_SETTLE_TOL``. The
commanded angle is the same forward-wheel lift as the sin pose, in the
same world sense on every shin. Reaching that window, passing the command,
or already sitting within the tolerance of the other half-turn horizontal
ends the coast and the sin pose locks. A late sample past the command does
not take another turn.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from mjlab.actuator.actuator import TransmissionType
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions.actions import BaseAction, BaseActionCfg, JointVelocityActionCfg

from walter_rl.assets.walter_fs.walter_constants import (
  KNEE_TUMBLE_COAST_SPEED,
  KNEE_TUMBLE_HYSTERESIS,
  KNEE_TUMBLE_SETTLE_TOL,
  KNEE_TUMBLE_THRESHOLD,
)

_KNEE_COUNT = 4
# These two joints are authored with axis -Y. Positive joint motion is then
# the same world rotation as a negative angle on the other knees.
_REVERSED_KNEE_CORNERS = frozenset({"fl", "br"})


def _approaching_command(shifted: torch.Tensor, tolerance: float) -> torch.Tensor:
  """True while a forward coast has not yet reached the commanded angle.

  ``shifted`` is ``wrap(shin - command)`` and increases as the shin turns
  forward. The acceptance window is ``tolerance`` wide on the near side of
  the command. Anywhere past the command is already an overshoot, so the
  coast ends and the sin pose locks instead of winding on. The same
  tolerance around the opposite half-turn pose also ends the coast: that
  release is already on the other stop, and another turn is not required.
  """
  distance = shifted.abs()
  near_half_turn = (math.pi - distance) <= tolerance
  short_of_command = shifted < -tolerance
  return short_of_command & ~near_half_turn


def _wrap_to_pi(angles: torch.Tensor) -> torch.Tensor:
  """Match ``wrap_to_pi`` without leaving the physics substep."""
  wrapped = (angles + torch.pi) % (2 * torch.pi)
  return torch.where((wrapped == 0) & (angles > 0), torch.pi, wrapped - torch.pi)


def _corner(name: str) -> str:
  """``fr`` from ``fr_knee`` or ``fr_hip``."""
  return name.split("_", 1)[0]


def knee_axis_signs(names: list[str] | tuple[str, ...], device: torch.device) -> torch.Tensor:
  """Joint-axis Y sign. Front-left and back-right are ``-1``."""
  signs = [
    -1.0 if _corner(name) in _REVERSED_KNEE_CORNERS else 1.0
    for name in names
  ]
  return torch.tensor(signs, device=device)


def nearest_knee_target(
  sin_cmd: torch.Tensor,
  hip: torch.Tensor,
  current: torch.Tensor,
  axis_sign: torch.Tensor | float = 1.0,
) -> torch.Tensor:
  """Knee position nearest ``current`` that lifts the current forward wheel.

  World shin angle is ``hip + axis_sign * knee``. ``axis_sign`` is the joint
  axis Y component, ``-1`` where the axis is -Y. The target stays in the
  current half turn, plus whole turns, so a tumble is not unwound.
  """
  return _knee_target_from_asin(torch.asin(sin_cmd), hip, current, axis_sign)


def commanded_world_shin(
  asin: torch.Tensor,
  hip: torch.Tensor,
  knee: torch.Tensor,
  axis_sign: torch.Tensor | float,
) -> torch.Tensor:
  """World shin angle that lifts the current forward wheel by ``asin``.

  Wheel 1 sits at +X, so it is forward while ``cos`` of the world shin is
  non-negative. The lift is then ``-asin``. After a half turn wheel 2 is
  forward, wheel-2 height follows ``sin``, and the same lift is ``π - asin``.
  """
  world = hip + axis_sign * knee
  return torch.where(torch.cos(world) >= 0.0, -asin, math.pi - asin)


def _knee_target_from_asin(
  asin: torch.Tensor,
  hip: torch.Tensor,
  current: torch.Tensor,
  axis_sign: torch.Tensor | float,
) -> torch.Tensor:
  """Nearest knee angle for the forward-wheel lift in the current half turn."""
  world = commanded_world_shin(asin, hip, current, axis_sign)
  target = axis_sign * (world - hip)
  return current + _wrap_to_pi(target - current)


@dataclass(kw_only=True)
class AbsoluteKneeSinActionCfg(BaseActionCfg):
  """Four knee commands. Each raw value is clipped to ``[0, 1]`` and lifts the forward wheel."""

  hip_actuator_names: tuple[str, ...] = (r".*_hip",)

  def __post_init__(self) -> None:
    self.transmission_type = TransmissionType.JOINT

  def build(self, env: ManagerBasedRlEnv) -> AbsoluteKneeSinAction:
    return AbsoluteKneeSinAction(self, env)


class AbsoluteKneeSinAction(BaseAction):
  """Map each knee command onto the forward-wheel lift in the current half turn."""

  cfg: AbsoluteKneeSinActionCfg

  def __init__(self, cfg: AbsoluteKneeSinActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    self._hip_ids = _paired_hip_ids(self, cfg.hip_actuator_names)
    self._axis_signs = knee_axis_signs(list(self._target_names), self.device)
    self._store_asin()

  def process_actions(self, actions: torch.Tensor) -> None:
    """Scale, clamp to ``[0, 1]``, and store ``asin`` of that lift command."""
    super().process_actions(actions)
    self._processed_actions = self._processed_actions.clamp(0.0, 1.0)
    self._store_asin()

  def apply_actions(self) -> None:
    """Hold the sin pose. Knee speed cancels the hip so the shin does not lag."""
    joints = self._entity.data.joint_pos
    hip = joints[:, self._hip_ids]
    current = joints[:, self._target_ids]
    target = _knee_target_from_asin(self._asin, hip, current, self._axis_signs)
    self._entity.set_joint_position_target(target, joint_ids=self._target_ids)
    # World shin angle is hip + axis_sign * knee, so the knee rate that holds
    # it is -axis_sign * hip_vel. A zero speed target makes damping fight that.
    hip_vel = self._entity.data.joint_vel[:, self._hip_ids]
    self._entity.set_joint_velocity_target(
      -self._axis_signs * hip_vel, joint_ids=self._target_ids
    )

  def _store_asin(self) -> None:
    """Keep ``asin`` of the clamped command for this policy step."""
    self._asin = torch.asin(self._processed_actions)


def _paired_hip_ids(action: BaseAction, patterns: tuple[str, ...]) -> torch.Tensor:
  """Hip joint ids in the same corner order as the knee targets."""
  hip_ids, hip_names = action._entity.find_joints_by_actuator_names(patterns)
  by_corner = {_corner(name): index for name, index in zip(hip_names, hip_ids, strict=True)}
  ordered = []
  for name in action._target_names:
    corner = _corner(name)
    if corner not in by_corner:
      raise ValueError(f"Knee {name} has no matching hip.")
    ordered.append(by_corner[corner])
  if len(ordered) != _KNEE_COUNT:
    raise ValueError(f"Expected {_KNEE_COUNT} knees, found {action._target_names}.")
  return torch.tensor(ordered, device=action.device, dtype=torch.long)


@dataclass(kw_only=True)
class KneeTumbleActionCfg(JointVelocityActionCfg):
  """One raw action. Above ``threshold``, every knee spins at the excess times ``scale``.

  Falling back through the threshold coasts each knee forward until it is
  within ``settle_tolerance`` of its commanded angle. Past that angle, and
  within the same tolerance of that angle plus 180°, the coast ends and the
  sin pose locks. ``hysteresis`` remains for older callers and does not
  change that coast.
  """

  threshold: float = KNEE_TUMBLE_THRESHOLD
  hysteresis: float = KNEE_TUMBLE_HYSTERESIS
  coast_speed: float = KNEE_TUMBLE_COAST_SPEED
  settle_tolerance: float = KNEE_TUMBLE_SETTLE_TOL
  hip_actuator_names: tuple[str, ...] = (r".*_hip",)

  def __post_init__(self) -> None:
    super().__post_init__()
    if not 0.0 <= self.hysteresis < self.threshold:
      raise ValueError(
        f"Tumble hysteresis must be in [0, {self.threshold}), got {self.hysteresis}."
      )
    if not 0.0 <= self.settle_tolerance < math.pi / 2.0:
      raise ValueError(
        "Tumble settle tolerance must be in [0, π/2) so the command and "
        f"the half-turn window stay apart, got {self.settle_tolerance}."
      )

  def build(self, env: ManagerBasedRlEnv) -> KneeTumbleAction:
    return KneeTumbleAction(self, env)


class KneeTumbleAction(BaseAction):
  """Broadcast one speed onto all four knees once the raw action trips."""

  cfg: KneeTumbleActionCfg

  def __init__(self, cfg: KneeTumbleActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    if self._action_dim != _KNEE_COUNT:
      raise ValueError(f"Expected {_KNEE_COUNT} knees, found {self._target_names}.")
    self._knee_ids = self._target_ids
    self._action_dim = 1
    self._raw_actions = torch.zeros(self.num_envs, 1, device=self.device)
    self._processed_actions = torch.zeros_like(self._raw_actions)
    self._scale = float(cfg.scale) if isinstance(cfg.scale, (float, int)) else 1.0
    if cfg.use_default_offset:
      raise ValueError("Knee tumble does not use a default offset.")
    self._offset = float(cfg.offset) if isinstance(cfg.offset, (float, int)) else 0.0
    self._hip_ids = _paired_hip_ids(self, cfg.hip_actuator_names)
    self._axis_signs = knee_axis_signs(list(self._target_names), self.device)
    self._coast_speed = float(cfg.coast_speed)
    self._settle_tol = float(cfg.settle_tolerance)
    self._fast = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self._coasting = torch.zeros(
      self.num_envs, _KNEE_COUNT, dtype=torch.bool, device=self.device
    )
    self._latch_open = True
    self._latched_fast = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self._latched_spin = torch.zeros(
      self.num_envs, _KNEE_COUNT, device=self.device
    )
    self._pose: AbsoluteKneeSinAction | None = None

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    """Clear the tumble latch so a reset cannot keep the knees spinning."""
    super().reset(env_ids)
    if env_ids is None:
      env_ids = slice(None)
    self._fast[env_ids] = False
    self._coasting[env_ids] = False

  def process_actions(self, actions: torch.Tensor) -> None:
    """Scale the tumble command and open the once-per-step latch."""
    super().process_actions(actions)
    self._latch_open = True

  def apply_actions(self) -> None:
    """Spin while the action is above the threshold, then coast into the pose.

    Inside the settle window, or once the shin passes the command, the knee
    target is the sin pose again and the tumble speed is cleared.

    The masks cover every environment. Writing them all avoids a host sync
    on ``any()`` inside the physics substep. Fast and spin are latched on
    the first substep of the policy step.
    """
    joints = self._entity.data.joint_pos
    fast = self._latched_step()
    self._update_coast(fast, joints)
    active = fast.unsqueeze(-1) | self._coasting
    current = joints[:, self._knee_ids]
    pose = self._entity.data.joint_pos_target[:, self._knee_ids]
    held = self._entity.data.joint_vel_target[:, self._knee_ids]
    self._entity.set_joint_position_target(
      torch.where(active, current, pose), joint_ids=self._knee_ids
    )
    self._entity.set_joint_velocity_target(
      torch.where(active, self._latched_spin, held), joint_ids=self._knee_ids
    )
    self._fast = fast

  @property
  def _engaged(self) -> torch.Tensor:
    """True while the fast spin is on or any knee is still coasting."""
    return self._fast | self._coasting.any(dim=-1)

  @property
  def _speed_cmd(self) -> torch.Tensor:
    """Fast excess speed, else the coast speed while any knee is finishing."""
    return self._shared_speed(self._fast)

  def _latched_step(self) -> torch.Tensor:
    """Fast and spin for this policy step, computed once."""
    if not self._latch_open:
      return self._latched_fast
    fast = self._raw_actions[:, 0] > self.cfg.threshold
    self._latched_fast = fast
    self._latched_spin = self._spin_speed(fast)
    return fast

  def _update_coast(self, fast: torch.Tensor, joints: torch.Tensor) -> None:
    """Coast forward after the fast spin, then lock the pose near the command.

    Entry is only possible on the first substep: later substeps already
    stored this step's fast bit, so the falling edge is gone. Each substep
    drops any knee that has reached the settle window or passed the command.
    The command is the forward-wheel lift for the shin half turn the knee
    is in now, so a stop after 180° still settles on a lifted front wheel.
    """
    hip = joints[:, self._hip_ids]
    knee = joints[:, self._knee_ids]
    shin = _wrap_to_pi(hip + self._axis_signs * knee)
    target = commanded_world_shin(
      self._pose_term()._asin, hip, knee, self._axis_signs
    )
    shifted = _wrap_to_pi(shin - target)
    enter = self._fast & ~fast
    self._coasting = self._coasting | enter.unsqueeze(-1)
    self._coasting = self._coasting & _approaching_command(shifted, self._settle_tol)
    self._coasting = self._coasting & ~fast.unsqueeze(-1)
    self._latch_open = False

  def _pose_term(self) -> AbsoluteKneeSinAction:
    """The sin pose that supplies each knee's commanded angle."""
    if self._pose is not None:
      return self._pose
    manager = self._env.action_manager
    for name in manager.active_terms:
      term = manager.get_term(name)
      if isinstance(term, AbsoluteKneeSinAction):
        self._pose = term
        return term
    raise RuntimeError("Knee tumble coast needs the knee sin pose.")

  def _spin_speed(self, fast: torch.Tensor) -> torch.Tensor:
    """Fast excess speed, or the coast speed on knees still finishing a turn."""
    excess = (self._raw_actions[:, 0] - self.cfg.threshold).clamp(min=0.0)
    fast_speed = (excess * self._scale).unsqueeze(-1).expand(-1, _KNEE_COUNT)
    coast = torch.full_like(fast_speed, self._coast_speed)
    world = torch.where(fast.unsqueeze(-1), fast_speed, coast)
    return self._axis_signs * world

  def _shared_speed(self, fast: torch.Tensor) -> torch.Tensor:
    """One rad/s readout: the fast spin, else the coast speed while any knee finishes."""
    excess = (self._raw_actions[:, 0] - self.cfg.threshold).clamp(min=0.0)
    coasting = self._coasting.any(dim=-1)
    coast = torch.full_like(excess, self._coast_speed)
    stopped = torch.zeros_like(excess)
    return torch.where(fast, excess * self._scale, torch.where(coasting, coast, stopped))


class EqualKneeTumbleActionCfg(KneeTumbleActionCfg):
  """Same tumble command as :class:`KneeTumbleActionCfg`, tracked as one angle.

  Above the threshold the four shins share a world angle that advances at
  the excess speed. Position control holds them on that angle, so a knee
  that falls behind is pulled back into line instead of keeping its own speed.
  """

  def build(self, env: ManagerBasedRlEnv) -> EqualKneeTumbleAction:
    return EqualKneeTumbleAction(self, env)


class EqualKneeTumbleAction(KneeTumbleAction):
  """Spin all four knees by advancing one shared shin angle."""

  cfg: EqualKneeTumbleActionCfg

  def __init__(self, cfg: EqualKneeTumbleActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self._shared_angle = torch.zeros(self.num_envs, device=self.device)
    self._physics_dt = float(env.physics_dt)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    """Drop the shared angle so a new episode does not inherit a spin."""
    super().reset(env_ids)
    if env_ids is None:
      env_ids = slice(None)
    self._shared_angle[env_ids] = 0.0

  def apply_actions(self) -> None:
    """Advance the shared angle, then let the velocity tumble write the coast.

    The fast branch overwrites that write. Each shin is commanded to the
    shared angle, with a knee rate that keeps the angle moving at the excess
    speed while the hip moves.
    """
    joints = self._entity.data.joint_pos
    fast = self._latched_step()
    self._advance_shared_angle(fast, joints)
    super().apply_actions()
    self._write_shared_targets(fast, joints)

  def _advance_shared_angle(self, fast: torch.Tensor, joints: torch.Tensor) -> None:
    """Seed the angle from the shins when the spin starts, then integrate it."""
    shin = _wrap_to_pi(
      joints[:, self._hip_ids] + self._axis_signs * joints[:, self._knee_ids]
    )
    mean = torch.atan2(shin.sin().mean(dim=-1), shin.cos().mean(dim=-1))
    rising = fast & ~self._fast
    self._shared_angle = torch.where(rising, mean, self._shared_angle)
    omega = (self._raw_actions[:, 0] - self.cfg.threshold).clamp(min=0.0) * self._scale
    step = torch.where(fast, omega * self._physics_dt, torch.zeros_like(omega))
    self._shared_angle = self._shared_angle + step

  def _write_shared_targets(self, fast: torch.Tensor, joints: torch.Tensor) -> None:
    """Hold every shin on the shared angle while the fast spin is on."""
    current = joints[:, self._knee_ids]
    hip = joints[:, self._hip_ids]
    primary = self._axis_signs * (self._shared_angle.unsqueeze(-1) - hip)
    synced = current + _wrap_to_pi(primary - current)
    hip_vel = self._entity.data.joint_vel[:, self._hip_ids]
    omega = (self._raw_actions[:, 0] - self.cfg.threshold).clamp(min=0.0) * self._scale
    rate = self._axis_signs * (omega.unsqueeze(-1) - hip_vel)
    fast_col = fast.unsqueeze(-1)
    pose = self._entity.data.joint_pos_target[:, self._knee_ids]
    held = self._entity.data.joint_vel_target[:, self._knee_ids]
    self._entity.set_joint_position_target(
      torch.where(fast_col, synced, pose), joint_ids=self._knee_ids
    )
    self._entity.set_joint_velocity_target(
      torch.where(fast_col, rate, held), joint_ids=self._knee_ids
    )
