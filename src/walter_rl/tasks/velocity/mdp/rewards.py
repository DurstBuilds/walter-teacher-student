"""Reward terms used by the privileged teacher."""

from __future__ import annotations

import math

import torch

from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor, GridPatternCfg
from mjlab.tasks.velocity.mdp.velocity_command import (
  HEADING_FLAT_MIN as _HEADING_FLAT_MIN,
)
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, wrap_to_pi

from walter_rl.assets.walter_fs.walter_constants import KNEE_TUMBLE_THRESHOLD
from walter_rl.tasks.velocity.mdp.knee_actions import knee_axis_signs
from walter_rl.tasks.velocity.mdp.observations import (
  motor_torques,
  wheel_contact_flags,
)

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")
_BODY_FORWARD: dict[tuple[str, torch.dtype], torch.Tensor] = {}
# Fallback when a contact sensor reports a hit but no force history.
_TORSO_TOUCH_N = 1.0

# Positive mechanical work only. Regeneration is not credited.
_GRAVITY_MPS2 = 9.81
_COT_SPEED_FLOOR_MPS = 0.1
_WHEEL_RADIUS_M = 0.11
_ACTUATED_JOINT_PATTERNS = (r".*_hip", r".*_knee", r".*_axle[12]", "waist")
_WHEEL_JOINT_PATTERN = r".*_axle[12]"
_WHEEL_CONTACT_ATTR = "wheel_contact"
# Stairs, the terrace, barriers, and both speed-bump columns. Flat, waves, rough, and cubes pay nothing.
_CLIMB_COLUMNS = frozenset({
  "speed_bump_round",
  "speed_bump_square",
  "barriers",
  "pyramid_stairs",
  "pyramid_stairs_inv",
  "terrace_stairs",
})
# Climb progress pays on bumps, barriers, inverse stairs (tumbling up), the
# terrace, and the cube field. Pyramid stairs are a descent, so driving down
# them pays nothing. Flat, waves, and rough do not.
_PROGRESS_COLUMNS = (_CLIMB_COLUMNS - {"pyramid_stairs"}) | {"random_grid"}
# Wave crests look tall in the scan. Flat tumble ignores the scan on this column.
_WAVE_COLUMNS = frozenset({"wave"})
_WAVE_TYPES_ATTR = "_flat_tumble_wave_flags"
_TUMBLE_ACTION = "knee_tumble"
_KNEE_VEL_ACTION = "knee_vel"
_WHEEL_ACTION = "wheel_vel"
_TUMBLE_INDEX_ATTR = "_tumble_climb_action_index"
_KNEE_VEL_SPAN_ATTR = "_knee_vel_action_span"
_KNEE_VEL_SIGNS_ATTR = "_knee_vel_axis_signs"
_FORWARD_PAIRS_ATTR = "_forward_step_pairs"
# One grid cell, plus half a cell of float slack. Two cells do not pair.
_FORWARD_PAIR_SLACK = 1.5
_CLIMB_TYPES_ATTR = "_tumble_climb_type_flags"
_PROGRESS_TYPES_ATTR = "_climb_progress_type_flags"
# Commands inside this band count as a full stop for the stand-still penalty.
_STAND_COMMAND_EPS = 1e-4
# Forward command above this, with body speed below the cap, counts as stuck.
_STUCK_COMMAND_MIN = 0.2
_STUCK_SPEED_MAX = 0.1
# Forward command above this, and body speed below the stall, counts as stuck.
TUMBLE_CLIMB_COMMAND_MIN = 0.2
TUMBLE_CLIMB_STALL_SPEED = 0.15
# Raw tumble action stops growing here. Past this the bonus is flat.
PREDICTIVE_TUMBLE_ACTION_CAP = 2.0
# Forward command at or above this, with an upward step in the scan.
PREDICTIVE_TUMBLE_COMMAND_MIN = 0.2
# Upward step, in wheel radii, that opens the predictive tumble bonus.
PREDICTIVE_TUMBLE_STEP_RADII = 2.0 / 3.0
# ``1 - exp(-forward / this)`` is about 0.63 here and about 0.92 at 1 m/s.
CLIMB_PROGRESS_SPEED = 0.4
# rad/s of the wheel velocity command. ``1 - exp(-mean(command²) / this²)``
# is about 0.63 at this RMS command.
TUMBLE_WHEEL_SPEED_STD = 10.0
# One wheel radius. The height scan must see at least this much rise.
CLIMB_PROGRESS_MIN_HEIGHT = _WHEEL_RADIUS_M
# Nose-up pitch inside this angle is free. π/6 rad is 30 degrees.
BACKWARD_PITCH_DEADZONE = math.pi / 6
_PROGRESS_SCAN = "privileged_height_scan"
# Wheel planform in the back_torso frame. That frame is the yaw-aligned scan,
# so these offsets are the rays that pass under the robot. Rear axle is
# 0.115 m behind the origin, front axle is 0.645 m ahead, and the outer wheel
# face is 0.295 m plus the 0.05 m half-width. The body boxes sit inside this.
_ROBOT_X_MIN = -0.115 - _WHEEL_RADIUS_M
_ROBOT_X_MAX = 0.645 + _WHEEL_RADIUS_M
_ROBOT_Y_HALF = 0.345
_NEAR_ROBOT_ATTR = "_climb_near_robot_masks"
_NEAR_PAIRS_ATTR = "_climb_near_forward_pairs"
# Flat tumble keeps the near-robot window and adds this many cells forward.
_FLAT_TUMBLE_FORWARD_CELLS = 3
_FLAT_TUMBLE_RAY_ATTR = "_flat_tumble_ray_masks"

# Front then rear, left then right. Positive angle is toward body −X.
_HIP_STANCE_NAMES = ("fl_hip", "fr_hip", "bl_hip", "br_hip")
_HIP_STANCE_IDS = "_hip_stance_ids"
_KNEE_STANCE_NAMES = ("fl_knee", "fr_knee", "bl_knee", "br_knee")
_KNEE_STANCE_IDS = "_knee_stance_ids"
_KNEE_AXIS_SIGNS = "_knee_axis_signs"


def root_yaw(quat: torch.Tensor) -> torch.Tensor:
  """Yaw of a wxyz quaternion, in radians.

  This is the upright-body yaw. Once the torso pitches past vertical the
  same formula jumps by half a turn, so callers gate on uprightness.
  """
  qw, qx, qy, qz = quat.unbind(dim=-1)
  return torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def track_body_forward(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward ground speed along the integrated heading matching the command.

  The reference integrates the commanded yaw rate and resets to the robot's
  yaw when a new command is sampled. A swerve off that heading drops the
  kernel until the robot turns back. Lateral and vertical velocity are left
  out. With no heading reference, speed along the body heading is used.
  """
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  along = _reference_forward_speed(env, command_name, asset_cfg)
  error = torch.square(command[:, 0] - along)
  return torch.exp(-error / std**2)


def track_yaw_rate(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward body yaw rate matching the commanded yaw rate.

  Roll and pitch rate are left out.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  error = torch.square(command[:, 2] - asset.data.root_link_ang_vel_b[:, 2])
  return torch.exp(-error / std**2)


def heading_error(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """``1 - cos`` of the wrapped error from the integrated heading.

  Zero when the robot faces the reference, and 2 when it faces the opposite
  way. The reference integrates the commanded yaw rate and resets to the
  actual yaw when a new command is sampled. Near vertical the yaw is
  undefined and the term is 0. A missing reference returns 0. The reward
  weight supplies the sign.
  """
  heading = _scored_heading(env, command_name)
  if heading is None:
    return torch.zeros(env.num_envs, device=env.device)
  yaw = env.scene[asset_cfg.name].data.heading_w
  penalty = 1.0 - torch.cos(wrap_to_pi(yaw - heading))
  usable = _body_heading_usable(env, asset_cfg)
  return torch.where(usable, penalty, torch.zeros_like(penalty))


def combined_tracking(
  env: ManagerBasedRlEnv,
  lin_std: float,
  ang_std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Bonus for matching forward speed and yaw rate together.

  Product of the forward and yaw kernels. Forward speed is ground speed
  along the integrated heading. Either miss drives the return toward zero,
  including a stopped body under a forward command with a matched yaw rate.
  A correct standstill still returns 1.
  """
  forward = track_body_forward(env, lin_std, command_name, asset_cfg)
  yaw = track_yaw_rate(env, ang_std, command_name, asset_cfg)
  return forward * yaw


def actual_linear_velocity(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Body-frame forward root speed in m/s.

  This is the component ``stuck`` compares to the forward command. Forward
  tracking uses ground speed along the heading reference instead.
  """
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.root_link_lin_vel_b[:, 0]


def actual_yaw_rate(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Body-frame yaw rate in rad/s.

  Same component as ``track_yaw_rate`` compares to the twist command.
  """
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.root_link_ang_vel_b[:, 2]


def tumble_climb(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_min: float = TUMBLE_CLIMB_COMMAND_MIN,
  stall_speed: float = TUMBLE_CLIMB_STALL_SPEED,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Capped raw tumble action while a forward command is stalled on a climb.

  Stairs, the terrace, barriers, and both speed-bump columns qualify. The return is the raw tumble
  action, limited to the tumble threshold, so the bonus grows until the
  knees are about to spin and then stops. A negative action still counts:
  that is what walks the mean up from the dead zone. Flat ground, waves, a
  moving robot, and a command that is not forward all return 0.
  """
  raw = _tumble_raw(env)
  if raw is None:
    return torch.zeros(env.num_envs, device=env.device)
  active = _climb_stall(env, command_name, command_min, stall_speed, asset_cfg)
  capped = torch.clamp(raw, max=_tumble_threshold(env))
  return torch.where(active, capped, torch.zeros_like(capped))


def predictive_tumble(
  env: ManagerBasedRlEnv,
  command_name: str,
  step_radii: float = PREDICTIVE_TUMBLE_STEP_RADII,
  command_min: float = PREDICTIVE_TUMBLE_COMMAND_MIN,
  action_cap: float = PREDICTIVE_TUMBLE_ACTION_CAP,
  sensor_name: str = _PROGRESS_SCAN,
) -> torch.Tensor:
  """Capped forward tumble on an upward step.

  With a tumble action, the return is that raw action, capped at
  ``action_cap``, minus the knee tumble threshold. It is 0 at the threshold,
  positive above it, and negative below it. On the 10-D controller each knee
  velocity is signed so a forward tumble is positive, capped, and averaged.
  That mean is 0 at zero, positive for a forward tumble, and negative for an
  anti-tumble. Front-left and back-right need a negative joint action.
  Growth stops at ``action_cap``. The term is 0 unless the forward command
  is at least ``command_min`` and some forward-adjacent ray pair ahead of
  the torso rises by at least ``step_radii`` wheel radii. A downward step
  does not count, and a step already behind the torso does not either, so
  descending stairs stay at 0. A missing scan, a missing command, and a
  controller with neither ``knee_tumble`` nor ``knee_vel`` return 0.
  """
  signal = _predictive_tumble_signal(env, action_cap)
  command = env.command_manager.get_command(command_name)
  if signal is None or command is None:
    return torch.zeros(env.num_envs, device=env.device)
  min_jump = float(step_radii) * _WHEEL_RADIUS_M
  rising = _scan_has_upward_step(env, sensor_name, min_jump)
  moving = command[:, 0] >= command_min
  return torch.where(rising & moving, signal, torch.zeros_like(signal))


def climb_progress(
  env: ManagerBasedRlEnv,
  command_name: str,
  speed: float = CLIMB_PROGRESS_SPEED,
  min_height: float = CLIMB_PROGRESS_MIN_HEIGHT,
  sensor_name: str = _PROGRESS_SCAN,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Saturating forward speed while tumbling on an obstacle.

  The raw speed is ground speed along the integrated heading reference, in
  m/s, and ignores backward motion. Vertical speed is left out. The return is
  ``1 - exp(-raw / speed)``, so it rises through about 0.6 at ``speed`` and
  ceilings just under 1. Faster tumbling then adds almost nothing. The
  reward weight scales that ceiling. The reference holds when yaw is
  uncommanded, so a swerve off that heading does not count. The forward
  command must be positive. The raw tumble action must be above the knee
  tumble threshold installed on ``knee_tumble``, which the Simulation tab
  writes. Coasting after the action falls through that threshold does not
  count. The column must be a speed bump, a barrier, inverse stairs, the terrace,
  or the cube field.
  Pyramid stairs, which the robot drives down, return 0. An upward step counts
  only when a forward-adjacent ray pair under the robot, or one scan cell
  outside that planform, rises by at least ``min_height``, one wheel radius
  by default. A drop in that window returns 0, and a stair still farther
  ahead does not count. Flat, waves, rough, a short rise, a missing scan, and
  a controller without ``knee_tumble`` return 0.
  """
  raw = _tumble_raw(env)
  on_obstacle = _obstacle_columns(env)
  command = env.command_manager.get_command(command_name)
  if raw is None or on_obstacle is None or command is None:
    return torch.zeros(env.num_envs, device=env.device)
  spinning = raw > _tumble_threshold(env)
  rising = _scan_has_near_upward_step(env, sensor_name, min_height)
  forward = torch.clamp(
    _reference_forward_speed(env, command_name, asset_cfg), min=0.0
  )
  shaped = 1.0 - torch.exp(-forward / speed)
  moving = spinning & on_obstacle & (command[:, 0] > 0.0) & rising
  return torch.where(moving, shaped, torch.zeros_like(shaped))


def flat_tumble(
  env: ManagerBasedRlEnv,
  min_height: float = CLIMB_PROGRESS_MIN_HEIGHT,
  sensor_name: str = _PROGRESS_SCAN,
) -> torch.Tensor:
  """Absolute tumble action above the spin threshold on short scans, and on waves.

  The threshold is the one installed on ``knee_tumble``, which the Simulation
  tab writes. At or below it the knees are not spinning, so the term is 0.
  Every other column looks at hits under the robot, one scan cell outside
  that planform, and three scan cells farther forward. The scan must not
  contain a surface at least ``min_height`` above its lowest hit there. A
  stair beyond that window does not count. A missing scan counts as no tall
  object. The wave column ignores that scan, so a crest still pays the
  absolute tumble action. A tall object in the window on any other column
  returns 0. A missing ``knee_tumble`` term returns 0. The reward weight
  supplies the sign.
  """
  raw = _tumble_raw(env)
  if raw is None:
    return torch.zeros(env.num_envs, device=env.device)
  tall = _scan_sees_tall_object_for_flat_tumble(env, sensor_name, min_height)
  spinning = raw > _tumble_threshold(env)
  active = spinning & (_wave_columns(env) | ~tall)
  return torch.where(active, raw.abs(), torch.zeros_like(raw))


def tumble_wheel_speed(
  env: ManagerBasedRlEnv,
  std: float = TUMBLE_WHEEL_SPEED_STD,
) -> torch.Tensor:
  """``1 - exp(-mean(command²) / std²)`` while the tumble action is spinning.

  The command is the processed wheel action in rad/s: the left and right
  velocity targets, not the measured axle rate. The mean is over those two
  sides. The return is 0 when both commands are 0 and rises toward 1 as they
  leave 0. It is 0 when the raw tumble action is at or below the tumble
  threshold. A missing tumble action, including the 10-D controller, and a
  missing wheel action return 0. The reward weight supplies the sign.
  """
  raw = _tumble_raw(env)
  commanded = _wheel_command(env)
  if raw is None or commanded is None:
    return torch.zeros(env.num_envs, device=env.device)
  mean_sq = torch.mean(torch.square(commanded), dim=-1)
  shaped = 1.0 - torch.exp(-mean_sq / std**2)
  active = raw > _tumble_threshold(env)
  return torch.where(active, shaped, torch.zeros_like(shaped))


def tumble_switch(env: ManagerBasedRlEnv) -> torch.Tensor:
  """1 when the raw tumble action crosses the spin threshold.

  The previous and current actions sit on opposite sides of
  the tumble threshold. Staying above or below returns 0, so a noisy
  action that crosses every step pays every step and a committed switch
  pays once. A controller without ``knee_tumble`` returns 0. The reward
  weight supplies the sign.
  """
  raw = _tumble_raw(env)
  if raw is None:
    return torch.zeros(env.num_envs, device=env.device)
  prev = env.action_manager.prev_action[:, _tumble_column(env)]
  threshold = _tumble_threshold(env)
  crossed = (raw > threshold) != (prev > threshold)
  return crossed.to(dtype=raw.dtype)


def stuck(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """1 when a forward command is met by almost no forward speed.

  The command must be above 0.2 m/s and body-frame forward speed below
  0.1 m/s. Backward speed counts as stuck. A missing command returns 0.
  The reward weight supplies the sign.
  """
  command = env.command_manager.get_command(command_name)
  if command is None:
    return torch.zeros(env.num_envs, device=env.device)
  forward = actual_linear_velocity(env)
  active = (command[:, 0] > _STUCK_COMMAND_MIN) & (forward < _STUCK_SPEED_MAX)
  return active.to(dtype=forward.dtype)


def reverse_hacking(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Ground speed along the heading that opposes the forward command, in m/s.

  A forward command returns the backward component. A reverse command
  returns the forward component. Speed with the command, a command inside
  the stand-still band, and a missing command return 0. The reward weight
  supplies the sign.
  """
  command = env.command_manager.get_command(command_name)
  if command is None:
    return torch.zeros(env.num_envs, device=env.device)
  along = _reference_forward_speed(env, command_name, asset_cfg)
  asked = command[:, 0]
  opposing = torch.relu(-torch.sign(asked) * along)
  commanded = asked.abs() > _STAND_COMMAND_EPS
  return torch.where(commanded, opposing, torch.zeros_like(opposing))


def stand_still(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Sum of absolute raw actions while linear and yaw commands are zero.

  A yaw-in-place command, any linear command, a missing command, and an
  empty action vector return 0. The reward weight supplies the sign.
  """
  command = env.command_manager.get_command(command_name)
  action = env.action_manager.action
  if command is None or action.numel() == 0:
    return torch.zeros(env.num_envs, device=env.device)
  stopped = command.abs().amax(dim=-1) <= _STAND_COMMAND_EPS
  magnitude = action.abs().sum(dim=-1)
  return torch.where(stopped, magnitude, torch.zeros_like(magnitude))


def action_rate_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Sum of squared changes in the raw action, excluding knee tumble.

  The change is the policy output before per-term scale. The tumble column
  is left to ``tumble_action_rate_l2``. With no ``knee_tumble`` term,
  including the 10-D controller, every column counts. The reward weight
  supplies the sign.
  """
  squared = torch.square(env.action_manager.action - env.action_manager.prev_action)
  index = _tumble_column(env)
  if index < 0:
    return squared.sum(dim=1)
  kept = torch.cat((squared[:, :index], squared[:, index + 1 :]), dim=1)
  return kept.sum(dim=1)


def tumble_action_rate_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Squared change in the raw knee-tumble action.

  The change is the policy output before per-term scale. A controller
  without ``knee_tumble``, including the 10-D controller, returns 0.
  The reward weight supplies the sign.
  """
  index = _tumble_column(env)
  if index < 0:
    return torch.zeros(env.num_envs, device=env.device)
  change = (
    env.action_manager.action[:, index] - env.action_manager.prev_action[:, index]
  )
  return torch.square(change)


def limb_torque_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Mean squared motor torque, each divided by its rated torque.

  Hips, knees, and wheels all count. The 12-D scheme also counts the waist,
  scaled by its effort limit. The value is near 1 when every motor sits at
  its continuous rating. The reward weight supplies the sign.
  """
  rated = motor_torques(env, asset_cfg)
  return torch.mean(torch.square(rated), dim=-1)


def torso_contact_flag(
  env: ManagerBasedRlEnv,
  sensor_name: str = "torso_ground_touch",
  force_ref: float = 25.0,
) -> torch.Tensor:
  """Torso contact penalty in ``[0, 1]`` from peak force.

  ``min(1, (F / force_ref)²)``. Light touches stay small; at ``F >= force_ref``
  the magnitude is capped so the term cannot dominate training. The peak is over
  bump geoms and physics substeps in the policy step. The reward weight supplies
  the sign.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  force = _peak_torso_contact_force(sensor)
  normalized = force / force_ref
  return torch.clamp(torch.square(normalized), max=1.0)


def wheel_wheel_collision(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Count wheel pairs that are touching.

  Each ``wheel_pair_*`` sensor watches one unordered pair. The count is the
  penalty signal; the reward weight supplies the sign.
  """
  sensors = _wheel_pair_sensors(env)
  if not sensors:
    return torch.zeros(env.num_envs, device=env.device)
  found = torch.stack([_pair_found(sensor) for sensor in sensors])
  # Each sensor contributes 0 or 1, so the sum is an exact pair count.
  return (found > 0).any(dim=-1).float().sum(dim=0)


def _wheel_pair_sensors(env: ManagerBasedRlEnv) -> tuple:
  """Contact sensors named ``wheel_pair_*``, resolved once."""
  cached = getattr(env, "_wheel_pair_sensors", None)
  if cached is not None:
    return cached
  # MuJoCo also registers each contact channel as a builtin sensor whose
  # name starts with the same prefix. Only the contact sensors count pairs.
  sensors = tuple(
    sensor
    for name, sensor in env.scene.sensors.items()
    if name.startswith("wheel_pair_") and isinstance(sensor, ContactSensor)
  )
  env._wheel_pair_sensors = sensors
  return sensors


def _pair_found(sensor: ContactSensor) -> torch.Tensor:
  """``found`` for one pair. Missing data is a sensor setup error."""
  found = sensor.data.found
  assert found is not None
  return found


def nominal_ride_height(
  env: ManagerBasedRlEnv,
  std: float,
  target_height: float,
  sensor_name: str | None = None,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward the zero-hinge stance. The kernel is 1 at ``target_height``.

  That height is the torso origin with the hips straight down and the wheels
  horizontal: wheel radius plus the leg drop. The twist command is not read.
  """
  clearance = _torso_clearance(env, sensor_name, asset_cfg)
  return _ride_height_kernel(clearance, target_height, std)


def mechanical_power(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Positive mechanical power of the actuated joints, in watts.

  Each hip, knee, wheel, and the waist contributes ``max(tau * qdot, 0)``.
  A locked waist has no actuator force, so it adds nothing. Negative power
  is regeneration and is dropped, so braking does not reduce the cost.
  """
  asset: Entity = env.scene[asset_cfg.name]
  tau, qdot = _actuated_effort(asset)
  return torch.relu(tau * qdot).sum(dim=-1)


def cost_of_transport_metric(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Positive dimensionless cost of transport.

  ``P_mech / (m g max(||v_cmd_xy||, 0.1))``. Speed is the commanded
  planar twist, so stalling or speeding up cannot shrink the cost.
  ``m`` is the sum of the robot's current body masses.
  """
  power = mechanical_power(env, asset_cfg)
  return power / _transport_denominator(env, command_name, asset_cfg)


def cost_of_transport(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Positive cost of transport. The weight carries the sign.

  ``P_mech / (m g max(||v_cmd_xy||, 0.1))``. A negative weight penalizes
  this magnitude, the same way the other penalty weights do.
  """
  return cost_of_transport_metric(env, command_name, asset_cfg)


def wheel_slip(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  contact_attr: str = _WHEEL_CONTACT_ATTR,
) -> torch.Tensor:
  """Mean absolute slip of wheels on the ground, in m/s.

  One wheel's slip is ``|qdot * 0.11 - v_x|``, with ``v_x`` the body
  forward speed. ``env.wheel_contact``, when set, is a ``(num_envs,)`` or
  ``(num_envs, n_wheels)`` mask and drops wheels that are not in contact.
  Columns follow axle joint order. With no mask, every wheel counts.
  The reward weight is applied outside; a negative weight penalizes this
  non-negative magnitude. No contacting wheel returns 0.
  """
  asset: Entity = env.scene[asset_cfg.name]
  slip = _wheel_tangential_slip(asset)
  mask = _wheel_contact_mask(env, slip, contact_attr)
  if mask is None:
    return slip.mean(dim=-1)
  return _masked_slip(slip, mask)


def orientation_error(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Distance from a level torso. Zero is perfect, and upside down is 2.

  Projected gravity is about ``(0, 0, -1)`` when the body is upright. The
  return is ``1 + g_z``, half the squared distance from that pose, so a
  small tilt costs about half the tilt angle squared. The reward weight
  supplies the sign.
  """
  gravity_b = _body_projected_gravity(env, asset_cfg)
  return gravity_b[:, 2] + 1.0


def wheel_contact_fraction(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Share of wheels on the ground. All eight in contact returns 1."""
  return wheel_contact_flags(env, asset_cfg).mean(dim=-1)


def body_ang_vel_xy_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Squared roll and pitch rate of the root, in (rad/s)^2.

  The rates are body-frame, so yaw rate is left out and a heading change
  does not mix into this term. The reward weight is applied outside.
  """
  asset: Entity = env.scene[asset_cfg.name]
  rate = asset.data.root_link_ang_vel_b[:, :2]
  return torch.sum(torch.square(rate), dim=-1)


def body_roll_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Squared roll from upright, in rad². Level is zero.

  Roll is taken on the named body. With no body set, the root is used.
  """
  gravity_b = _body_projected_gravity(env, asset_cfg)
  return torch.square(_torso_roll(gravity_b))


def backward_pitch(
  env: ManagerBasedRlEnv,
  deadzone: float = BACKWARD_PITCH_DEADZONE,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Squared nose-up pitch past ``deadzone``, in rad².

  Pitch is ``atan2(-g_x, -g_z)`` on the selected body. Nose-up is positive
  and nose-down is negative, so a forward dip returns 0. Nose-up pitch
  inside the deadzone also returns 0. The penalty stays on only while the
  knees are tumbling on a climb column. Flat, wave, rough, and the cube
  field return 0. A missing tumble action, including the 10-D controller,
  or a missing terrain grid returns 0. The reward weight supplies the sign.
  """
  gravity_b = _body_projected_gravity(env, asset_cfg)
  pitch = torch.atan2(-gravity_b[:, 0], -gravity_b[:, 2])
  excess = torch.relu(pitch - deadzone)
  return _only_while_tumbling_on_climb(env, torch.square(excess))


def hip_inward(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Mean squared inward hip angle, in rad². Outward and vertical are 0.

  Front inward is a positive hip angle. Rear inward is a negative hip
  angle. The reward weight supplies the sign.
  """
  return _hip_inward(_hip_stance_angles(env, asset_cfg))


def hip_pose(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Mean squared hip angle from the T-pose, in rad².

  Zero is each thigh hanging straight down. The return is 0 while the
  tumble action is above the spin threshold, on every terrain. A missing
  tumble action, including the 10-D controller, keeps the penalty. The
  Terrain tab can multiply the result by a per-column reward scale. The
  reward weight supplies the sign.
  """
  penalty = torch.mean(torch.square(_hip_stance_angles(env, asset_cfg)), dim=-1)
  return _zero_while_tumbling(env, penalty)


def shin_level(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Mean squared shin tilt from horizontal, in rad².

  The world angle is ``hip + axis_sign * knee``. Front-left and back-right
  knee axes point along −Y, so those knees use ``axis_sign`` −1. Squaring
  that angle treats a half turn as a full miss, but the wheels are only
  swapped: the shin is parallel to the ground at both 0 and π. The tilt is
  ``asin(sin(angle))``, folded into ``[-π/2, π/2]``, so both poses are 0
  and a vertical shin is the peak. A knee that cancels its hip stays at 0
  at any hip angle. The return is 0 while the tumble action is above the
  spin threshold. A missing tumble action, including the 10-D controller,
  keeps the penalty. The Terrain tab can multiply the result by a
  per-column reward scale. The reward weight supplies the sign.
  """
  angle = _world_shin_angles(env, asset_cfg)
  tilt = torch.asin(torch.sin(angle).clamp(-1.0, 1.0))
  penalty = torch.mean(torch.square(tilt), dim=-1)
  return _zero_while_tumbling(env, penalty)


class TerrainScaledReward:
  """Multiply one reward by the current terrain column's scale.

  ``terrain_scale`` is a column-name map passed in the term params. A
  missing map, or a missing terrain grid, leaves the reward unchanged. A
  column absent from the map uses 0.
  """

  def __init__(self, func):
    self.func = func

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    terrain_scale: dict[str, float] | None = None,
    **kwargs,
  ) -> torch.Tensor:
    value = self.func(env, **kwargs)
    return _multiply_terrain_scale(env, value, terrain_scale)

  def reset(self, env_ids=None) -> None:
    """Forward a reset to the wrapped term when it keeps state."""
    reset = getattr(self.func, "reset", None)
    if callable(reset):
      reset(env_ids=env_ids)


def wrap_terrain_scale(func):
  """Wrap ``func`` once so a ``terrain_scale`` param can multiply its return."""
  if isinstance(func, TerrainScaledReward):
    return func
  return TerrainScaledReward(func)


def unwrap_terrain_scale(func):
  """Return the reward callable inside a terrain-scale wrapper."""
  if isinstance(func, TerrainScaledReward):
    return func.func
  return func


def _multiply_terrain_scale(
  env: ManagerBasedRlEnv,
  value: torch.Tensor,
  terrain_scale: dict[str, float] | None,
) -> torch.Tensor:
  """Scale ``value`` by the column map. A missing grid leaves it unchanged."""
  scales = _column_terrain_scales(env, terrain_scale)
  if scales is None:
    return value
  return value * scales[env.scene.terrain.terrain_types]


def _column_terrain_scales(
  env: ManagerBasedRlEnv,
  terrain_scale: dict[str, float] | None,
) -> torch.Tensor | None:
  """One scale per sub-terrain, in generator order. None when the grid is missing."""
  if not terrain_scale:
    return None
  terrain = getattr(env.scene, "terrain", None)
  generator = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
  if terrain is None or generator is None or not hasattr(terrain, "terrain_types"):
    return None
  names = tuple(generator.sub_terrains)
  return torch.tensor(
    [float(terrain_scale.get(name, 0.0)) for name in names],
    device=terrain.terrain_types.device,
    dtype=torch.float32,
  )


def _zero_while_tumbling(
  env: ManagerBasedRlEnv,
  penalty: torch.Tensor,
) -> torch.Tensor:
  """Zero the penalty while the tumble action is above the spin threshold.

  A missing tumble action, including the 10-D controller, keeps it.
  """
  raw = _tumble_raw(env)
  if raw is None:
    return penalty
  spinning = raw > _tumble_threshold(env)
  return torch.where(spinning, torch.zeros_like(penalty), penalty)


def _only_while_tumbling_on_climb(
  env: ManagerBasedRlEnv,
  penalty: torch.Tensor,
) -> torch.Tensor:
  """Keep the penalty only while tumbling on a climb column.

  Flat, wave, rough, and the cube field return 0. A missing tumble action
  or a missing terrain grid also returns 0.
  """
  active = _tumbling_on_climb_mask(env)
  if active is None:
    return torch.zeros_like(penalty)
  return torch.where(active, penalty, torch.zeros_like(penalty))


def _tumbling_on_climb_mask(env: ManagerBasedRlEnv) -> torch.Tensor | None:
  """True while tumbling on a climb column.

  None when the tumble action or the terrain grid is missing, so callers
  can keep their own fallback.
  """
  raw = _tumble_raw(env)
  flags = _climb_type_flags(env)
  if raw is None or flags is None:
    return None
  on_climb = flags[env.scene.terrain.terrain_types]
  spinning = raw > _tumble_threshold(env)
  return spinning & on_climb


def _peak_torso_contact_force(sensor: ContactSensor) -> torch.Tensor:
  """Largest net contact-force magnitude on the torso sensor this step, in N."""
  data = sensor.data
  if data.force_history is not None:
    magnitude = torch.linalg.vector_norm(data.force_history, dim=-1)
    return magnitude.amax(dim=(1, 2))
  if data.force is not None:
    magnitude = torch.linalg.vector_norm(data.force, dim=-1)
    return magnitude.amax(dim=1)
  assert data.found is not None
  touching = data.found > 0
  if not touching.any():
    return torch.zeros(touching.shape[0], device=touching.device, dtype=torch.float32)
  return touching.any(dim=-1).float() * _TORSO_TOUCH_N


def _ride_height_kernel(
  clearance: torch.Tensor,
  target: float | torch.Tensor,
  std: float,
) -> torch.Tensor:
  """Gaussian on torso clearance error. Perfect match returns 1."""
  return torch.exp(-torch.square(clearance - target) / std**2)


def _torso_clearance(
  env: ManagerBasedRlEnv,
  sensor_name: str | None,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Return height of the torso origin above the ground under the body."""
  scanned = _scan_clearance(env, sensor_name)
  if scanned is not None:
    return scanned
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.root_link_pos_w[:, 2]


def _scan_clearance(
  env: ManagerBasedRlEnv, sensor_name: str | None
) -> torch.Tensor | None:
  """Mean hit clearance, ignoring rays that miss."""
  if sensor_name is None or sensor_name not in env.scene.sensors:
    return None
  sensor = env.scene[sensor_name]
  distances = sensor.data.distances
  frame_z = sensor.data.frame_pos_w[:, 0, 2]
  clearance = frame_z.unsqueeze(-1) - sensor.data.hit_pos_w[..., 2]
  valid = distances >= 0
  clearance = torch.where(valid, clearance, torch.zeros_like(clearance))
  count = valid.sum(dim=-1).clamp(min=1).to(clearance.dtype)
  mean = clearance.sum(dim=-1) / count
  return torch.nan_to_num(mean, nan=0.0, posinf=0.0, neginf=0.0)


def _torso_roll(gravity_b: torch.Tensor) -> torch.Tensor:
  """Roll from upright, in radians. Positive when the left side is down."""
  return torch.atan2(gravity_b[:, 1], -gravity_b[:, 2])


def _hip_stance_angles(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Hip angles in ``fl, fr, bl, br`` order, shape ``(num_envs, 4)``."""
  asset: Entity = env.scene[asset_cfg.name]
  joint_ids = getattr(env, _HIP_STANCE_IDS, None)
  if not isinstance(joint_ids, torch.Tensor):
    found, names = asset.find_joints(_HIP_STANCE_NAMES, preserve_order=True)
    if tuple(names) != _HIP_STANCE_NAMES:
      raise ValueError(f"Hip stance joints resolved to {names}, not {_HIP_STANCE_NAMES}.")
    joint_ids = torch.tensor(found, device=env.device, dtype=torch.long)
    setattr(env, _HIP_STANCE_IDS, joint_ids)
  return asset.data.joint_pos[:, joint_ids]


def _world_shin_angles(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """World shin angle per corner, ``hip + axis_sign * knee``, in radians."""
  hip = _hip_stance_angles(env, asset_cfg)
  knee = _knee_stance_angles(env, asset_cfg)
  return hip + _knee_axis_signs(env) * knee


def _knee_stance_angles(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Knee angles in ``fl, fr, bl, br`` order, shape ``(num_envs, 4)``."""
  asset: Entity = env.scene[asset_cfg.name]
  joint_ids = getattr(env, _KNEE_STANCE_IDS, None)
  if not isinstance(joint_ids, torch.Tensor):
    found, names = asset.find_joints(_KNEE_STANCE_NAMES, preserve_order=True)
    if tuple(names) != _KNEE_STANCE_NAMES:
      raise ValueError(f"Knee stance joints resolved to {names}, not {_KNEE_STANCE_NAMES}.")
    joint_ids = torch.tensor(found, device=env.device, dtype=torch.long)
    setattr(env, _KNEE_STANCE_IDS, joint_ids)
  return asset.data.joint_pos[:, joint_ids]


def _knee_axis_signs(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Y-axis sign of each knee, in the same corner order as the hip angles."""
  signs = getattr(env, _KNEE_AXIS_SIGNS, None)
  if isinstance(signs, torch.Tensor):
    return signs
  signs = knee_axis_signs(_KNEE_STANCE_NAMES, env.device)
  setattr(env, _KNEE_AXIS_SIGNS, signs)
  return signs


def _hip_inward(angles: torch.Tensor) -> torch.Tensor:
  """Mean squared tuck. Front inward is positive; rear inward is negative."""
  front = torch.relu(angles[:, 0:2])
  rear = torch.relu(-angles[:, 2:4])
  tucked = torch.cat((front, rear), dim=-1)
  return torch.mean(torch.square(tucked), dim=-1)


def _actuated_effort(asset: Entity) -> tuple[torch.Tensor, torch.Tensor]:
  """Joint-space actuator force and velocity for hips, knees, wheels, and the waist."""
  joint_ids = _cached_joint_ids(asset, _ACTUATED_JOINT_PATTERNS, "_actuated_joint_ids")
  return (
    asset.data.qfrc_actuator[:, joint_ids],
    asset.data.joint_vel[:, joint_ids],
  )


def _cached_joint_ids(
  asset: Entity,
  patterns: str | tuple[str, ...],
  attr: str,
) -> torch.Tensor:
  """Device joint index. A Python list index copies through the host."""
  cached = getattr(asset, attr, None)
  if isinstance(cached, torch.Tensor):
    return cached
  found, _names = asset.find_joints(patterns)
  cached = torch.tensor(found, device=asset.data.joint_vel.device, dtype=torch.long)
  setattr(asset, attr, cached)
  return cached


def _transport_denominator(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Mass times gravity times the floored commanded planar speed."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  speed = torch.linalg.vector_norm(command[:, :2], dim=-1)
  speed = torch.clamp(speed, min=_COT_SPEED_FLOOR_MPS)
  return _robot_mass(env, asset) * _GRAVITY_MPS2 * speed


def _robot_mass(env: ManagerBasedRlEnv, asset: Entity) -> torch.Tensor:
  """Current total mass of the robot, summed over its bodies."""
  masses = env.sim.model.body_mass[:, asset.indexing.body_ids]
  return masses.sum(dim=-1)


def _wheel_command(env: ManagerBasedRlEnv) -> torch.Tensor | None:
  """Processed wheel velocity targets in rad/s, or None when ``wheel_vel`` is absent."""
  manager = getattr(env, "action_manager", None)
  terms = getattr(manager, "active_terms", ())
  if manager is None or _WHEEL_ACTION not in terms:
    return None
  commanded = getattr(manager.get_term(_WHEEL_ACTION), "_processed_actions", None)
  if not isinstance(commanded, torch.Tensor) or commanded.ndim != 2:
    return None
  if commanded.shape[0] != env.num_envs or commanded.shape[1] == 0:
    return None
  return commanded


def _wheel_tangential_slip(asset: Entity) -> torch.Tensor:
  """``|omega * R - v_body_x|`` for each axle.

  Every axle uses the same sign. Positive rate is the forward command on
  both sides, so the residual is not flipped per wheel.
  """
  joint_ids = _cached_joint_ids(asset, _WHEEL_JOINT_PATTERN, "_wheel_joint_ids")
  omega = asset.data.joint_vel[:, joint_ids]
  forward = asset.data.root_link_lin_vel_b[:, :1]
  return (omega * _WHEEL_RADIUS_M - forward).abs()


def _wheel_contact_mask(
  env: ManagerBasedRlEnv,
  slip: torch.Tensor,
  contact_attr: str,
) -> torch.Tensor | None:
  """Per-wheel contact, or None when every wheel should count.

  A missing attribute or an unexpected shape keeps every wheel. The mask
  is moved onto the slip device.
  """
  flag = getattr(env, contact_attr, None)
  if not isinstance(flag, torch.Tensor):
    return None
  flag = flag.to(device=slip.device)
  if flag.shape == slip.shape:
    return flag > 0
  if flag.ndim == 1 and flag.shape[0] == slip.shape[0]:
    return (flag > 0).unsqueeze(-1).expand_as(slip)
  return None


def _tumble_threshold(env: ManagerBasedRlEnv) -> float:
  """Spin threshold on the installed tumble term.

  A missing term, including the 10-D controller, returns the code default.
  Rewards that already returned 0 for a missing term never read this.
  """
  manager = getattr(env, "action_manager", None)
  terms = getattr(manager, "active_terms", ())
  if manager is None or _TUMBLE_ACTION not in terms:
    return KNEE_TUMBLE_THRESHOLD
  return float(manager.get_term(_TUMBLE_ACTION).cfg.threshold)


def _tumble_raw(env: ManagerBasedRlEnv) -> torch.Tensor | None:
  """The knee-tumble scalar from the raw policy output, or None when absent."""
  index = _tumble_column(env)
  if index < 0:
    return None
  return env.action_manager.action[:, index]


def _predictive_tumble_signal(
  env: ManagerBasedRlEnv,
  action_cap: float,
) -> torch.Tensor | None:
  """Capped forward tumble, or None when neither action exists.

  The tumble column is capped and then shifted down by the spin threshold.
  Knee velocity is not shifted: each raw action is multiplied by its
  joint-axis sign, capped, and averaged. A positive world spin is
  ``axis_sign * joint_rate``, so front-left and back-right count a negative
  action as forward. The mean is 0 at zero, positive for a forward tumble,
  and negative for an anti-tumble.
  """
  raw = _tumble_raw(env)
  cap = float(action_cap)
  if raw is not None:
    return torch.clamp(raw, max=cap) - _tumble_threshold(env)
  knees = _knee_vel_raw(env)
  if knees is None:
    return None
  signed = knees * _knee_vel_axis_signs(env)
  return torch.clamp(signed, max=cap).mean(dim=-1)


def _knee_vel_raw(env: ManagerBasedRlEnv) -> torch.Tensor | None:
  """Raw ``knee_vel`` columns, or None when that term is absent."""
  span = _knee_vel_span(env)
  if span is None:
    return None
  start, width = span
  return env.action_manager.action[:, start : start + width]


def _knee_vel_span(env: ManagerBasedRlEnv) -> tuple[int, int] | None:
  """Start and width of ``knee_vel`` in the flat action, cached on the env."""
  cached = getattr(env, _KNEE_VEL_SPAN_ATTR, None)
  if cached is None:
    cached = _find_knee_vel_span(env)
    setattr(env, _KNEE_VEL_SPAN_ATTR, cached if cached is not None else ())
  if not cached:
    return None
  return cached


def _find_knee_vel_span(env: ManagerBasedRlEnv) -> tuple[int, int] | None:
  """Start and width of ``knee_vel``, or None when the term is absent."""
  manager = env.action_manager
  cursor = 0
  for name in manager.active_terms:
    term = manager.get_term(name)
    if name == _KNEE_VEL_ACTION:
      return cursor, term.action_dim
    cursor += term.action_dim
  return None


def _knee_vel_axis_signs(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Joint-axis Y sign for each ``knee_vel`` column, in that term's order."""
  signs = getattr(env, _KNEE_VEL_SIGNS_ATTR, None)
  if isinstance(signs, torch.Tensor):
    return signs
  names = env.action_manager.get_term(_KNEE_VEL_ACTION).target_names
  signs = knee_axis_signs(names, env.device)
  setattr(env, _KNEE_VEL_SIGNS_ATTR, signs)
  return signs


def _tumble_column(env: ManagerBasedRlEnv) -> int:
  """Column of ``knee_tumble`` in the flat action, or -1 when that term is absent."""
  index = getattr(env, _TUMBLE_INDEX_ATTR, None)
  if index is None:
    index = _tumble_action_index(env)
    setattr(env, _TUMBLE_INDEX_ATTR, index)
  return index


def _tumble_action_index(env: ManagerBasedRlEnv) -> int:
  """Column of ``knee_tumble`` in the flat action vector, or -1."""
  manager = env.action_manager
  cursor = 0
  for name in manager.active_terms:
    if name == _TUMBLE_ACTION:
      return cursor
    cursor += manager.get_term(name).action_dim
  return -1


def _climb_stall(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_min: float,
  stall_speed: float,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """True on a climb column when the forward command is unmet and slow."""
  flags = _climb_type_flags(env)
  command = env.command_manager.get_command(command_name)
  if flags is None or command is None:
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  on_climb = flags[env.scene.terrain.terrain_types]
  forward = env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, 0]
  asked = command[:, 0] > command_min
  return on_climb & asked & (forward < stall_speed)


def _climb_type_flags(env: ManagerBasedRlEnv) -> torch.Tensor | None:
  """Bool per terrain column. None when the scene has no generated columns."""
  return _named_column_flags(env, _CLIMB_COLUMNS, _CLIMB_TYPES_ATTR)


def _scan_sees_tall_object_for_flat_tumble(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  min_height: float,
) -> torch.Tensor:
  """True when the flat-tumble window contains a tall hit.

  The window is the climb-progress planform plus three scan cells forward.
  A missing scan, or a scan that is not a grid, is false.
  """
  mask = _flat_tumble_ray_mask(env, sensor_name)
  if mask is None:
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  return _span_is_tall(env, sensor_name, min_height, mask)


def _flat_tumble_ray_mask(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor | None:
  """Near-robot rays plus three cells farther forward. Cached per sensor."""
  cache = getattr(env, _FLAT_TUMBLE_RAY_ATTR, None)
  if not isinstance(cache, dict):
    cache = {}
    setattr(env, _FLAT_TUMBLE_RAY_ATTR, cache)
  if sensor_name not in cache:
    cache[sensor_name] = _robot_ray_mask(
      env, sensor_name, forward_cells=_FLAT_TUMBLE_FORWARD_CELLS
    )
  return cache[sensor_name]


def _scan_has_near_upward_step(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  min_height: float,
) -> torch.Tensor:
  """True when a near-robot forward pair rises by at least ``min_height``.

  The pair is the same forward-adjacent test as predictive tumble, limited
  to rays under the robot or one cell outside that planform. A drop returns
  false. A missing scan, or a scan that is not a grid, is false.
  """
  measured = _scan_hits(env, sensor_name)
  pairs = _near_forward_pairs(env, sensor_name)
  if measured is None or pairs is None:
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  height, valid = measured
  rise = _max_upward_step(height, valid, pairs)
  if min_height <= 0.0:
    return rise > 0.0
  return rise >= min_height


def _near_forward_pairs(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor | None:
  """Forward pairs with both rays in the near-robot window. Cached per sensor."""
  cache = getattr(env, _NEAR_PAIRS_ATTR, None)
  if not isinstance(cache, dict):
    cache = {}
    setattr(env, _NEAR_PAIRS_ATTR, cache)
  if sensor_name not in cache:
    cache[sensor_name] = _pairs_inside_mask(
      _cached_forward_pairs(env, sensor_name),
      _near_robot_ray_mask(env, sensor_name),
    )
  return cache[sensor_name]


def _pairs_inside_mask(
  pairs: torch.Tensor | None,
  mask: torch.Tensor | None,
) -> torch.Tensor | None:
  """Keep pairs whose rear and front rays are both inside ``mask``."""
  if pairs is None or mask is None:
    return None
  inside = mask[pairs[:, 0]] & mask[pairs[:, 1]]
  if not bool(inside.any()):
    return None
  return pairs[inside]


def _span_is_tall(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  min_height: float,
  ray_mask: torch.Tensor | None,
) -> torch.Tensor:
  """True when the kept hits span at least ``min_height``."""
  measured = _scan_height_span(env, sensor_name, ray_mask)
  if measured is None:
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  span, hit = measured
  return hit & (span >= min_height)


def _scan_height_span(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  ray_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
  """Vertical span of valid hits, and whether any kept ray hit.

  None when the sensor is missing. Misses are dropped: a miss reports the
  ray origin on the torso and would look like a tall object. ``ray_mask``
  drops every other ray before the span is measured.
  """
  if sensor_name not in env.scene.sensors:
    return None
  data = env.scene[sensor_name].data
  distances = data.distances
  hit_pos = data.hit_pos_w
  if distances is None or hit_pos is None or distances.numel() == 0:
    return None
  valid = distances.reshape(env.num_envs, -1) >= 0
  if ray_mask is not None:
    valid = valid & ray_mask
  height = hit_pos[..., 2].reshape(env.num_envs, -1)
  lowest = torch.where(valid, height, torch.full_like(height, float("inf"))).amin(-1)
  highest = torch.where(valid, height, torch.full_like(height, float("-inf"))).amax(-1)
  span = highest - lowest
  hit = valid.any(-1) & torch.isfinite(span)
  return span, hit


def _near_robot_ray_mask(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor | None:
  """Rays under the robot planform, plus one grid cell outside it.

  None when the sensor is missing or is not a grid. Cached per sensor.
  """
  cache = getattr(env, _NEAR_ROBOT_ATTR, None)
  if not isinstance(cache, dict):
    cache = {}
    setattr(env, _NEAR_ROBOT_ATTR, cache)
  if sensor_name not in cache:
    cache[sensor_name] = _robot_ray_mask(env, sensor_name)
  return cache[sensor_name]


def _robot_ray_mask(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  forward_cells: int = 0,
) -> torch.Tensor | None:
  """Bool over rays inside the planform expanded by one resolution.

  ``forward_cells`` adds that many extra resolutions past the forward edge.
  """
  if sensor_name not in env.scene.sensors:
    return None
  sensor = env.scene[sensor_name]
  pattern = getattr(sensor.cfg, "pattern", None)
  if not isinstance(pattern, GridPatternCfg) or pattern.resolution <= 0.0:
    return None
  offsets, _directions = pattern.generate_rays(None, str(env.device))
  if sensor.num_rays != offsets.shape[0]:
    return None
  margin = float(pattern.resolution)
  x = offsets[:, 0]
  y = offsets[:, 1]
  near = (
    (x >= _ROBOT_X_MIN - margin)
    & (x <= _ROBOT_X_MAX + margin * (1 + forward_cells))
    & (y.abs() <= _ROBOT_Y_HALF + margin)
  )
  if not bool(near.any()):
    return None
  return near


def _scan_has_upward_step(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  min_jump: float,
) -> torch.Tensor:
  """True when a forward-adjacent ray pair rises by at least ``min_jump``.

  A threshold of 0 means any upward step. Flat ground, where the rise is 0,
  stays off.
  """
  rise = _max_forward_rise(env, sensor_name)
  if rise is None:
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  if min_jump <= 0.0:
    return rise > 0.0
  return rise >= min_jump


def _max_forward_rise(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor | None:
  """Largest upward step between forward-adjacent hits, in meters.

  None when the scan or its forward pairs are missing. Misses are dropped.
  A miss reports the ray origin and would look like a step.
  """
  measured = _scan_hits(env, sensor_name)
  pairs = _cached_forward_pairs(env, sensor_name)
  if measured is None or pairs is None:
    return None
  height, valid = measured
  return _max_upward_step(height, valid, pairs)


def _scan_hits(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> tuple[torch.Tensor, torch.Tensor] | None:
  """World-z of each hit, and whether that ray hit. None when the scan is missing."""
  if sensor_name not in env.scene.sensors:
    return None
  data = env.scene[sensor_name].data
  distances = data.distances
  hit_pos = data.hit_pos_w
  if distances is None or hit_pos is None or distances.numel() == 0:
    return None
  height = hit_pos[..., 2].reshape(env.num_envs, -1)
  valid = distances.reshape(env.num_envs, -1) >= 0
  return height, valid


def _cached_forward_pairs(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor | None:
  """(rear, front) ray indices along body +x, computed once per sensor."""
  cache = getattr(env, _FORWARD_PAIRS_ATTR, None)
  if not isinstance(cache, dict):
    cache = {}
    setattr(env, _FORWARD_PAIRS_ATTR, cache)
  if sensor_name not in cache:
    cache[sensor_name] = _forward_pairs(env, sensor_name)
  return cache[sensor_name]


def _forward_pairs(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor | None:
  """Forward-adjacent pairs for a grid scan, or None when it is not one."""
  if sensor_name not in env.scene.sensors:
    return None
  sensor = env.scene[sensor_name]
  pattern = getattr(sensor.cfg, "pattern", None)
  if not isinstance(pattern, GridPatternCfg) or pattern.resolution <= 0.0:
    return None
  offsets, _directions = pattern.generate_rays(None, str(env.device))
  if sensor.num_rays != offsets.shape[0]:
    return None
  return _adjacent_forward_pairs(offsets, float(pattern.resolution))


def _adjacent_forward_pairs(
  offsets: torch.Tensor,
  resolution: float,
) -> torch.Tensor | None:
  """(rear, front) indices one cell apart along +x on the same lateral line."""
  x = offsets[:, 0]
  y = offsets[:, 1]
  # Shift off a half-step so a row that lands on n.5 still stays one row.
  y_bin = torch.round(y / resolution + 0.25).to(dtype=torch.long)
  limit = resolution * _FORWARD_PAIR_SLACK
  chunks: list[torch.Tensor] = []
  for row in torch.unique(y_bin):
    chunk = _row_forward_pairs(x, y_bin, row, limit)
    if chunk is not None:
      chunks.append(chunk)
  if not chunks:
    return None
  pairs = torch.cat(chunks, dim=0)
  # A rise behind the torso is a step already passed. Counting it would
  # keep paying while the scan ahead is descending.
  ahead = x[pairs[:, 1]] >= 0.0
  if not bool(ahead.any()):
    return None
  return pairs[ahead]


def _row_forward_pairs(
  x: torch.Tensor,
  y_bin: torch.Tensor,
  row: torch.Tensor,
  limit: float,
) -> torch.Tensor | None:
  """Neighbor pairs in one lateral row, ordered from rear to front."""
  idx = torch.nonzero(y_bin == row, as_tuple=False).flatten()
  if idx.numel() < 2:
    return None
  idx = idx[torch.argsort(x[idx])]
  dx = x[idx[1:]] - x[idx[:-1]]
  keep = (dx > 0) & (dx <= limit)
  paired = torch.stack((idx[:-1][keep], idx[1:][keep]), dim=1)
  if paired.shape[0] == 0:
    return None
  return paired


def _max_upward_step(
  height: torch.Tensor,
  valid: torch.Tensor,
  pairs: torch.Tensor,
) -> torch.Tensor:
  """Largest rise from the rear ray to the front ray of each pair.

  Invalid hits contribute 0. The rise is clamped at 0, so a drop elsewhere
  in the scan does not hide an upward step.
  """
  rear = pairs[:, 0]
  front = pairs[:, 1]
  rise = height[:, front] - height[:, rear]
  both = valid[:, rear] & valid[:, front]
  rise = torch.where(both, rise, torch.zeros_like(rise))
  return rise.clamp(min=0).amax(dim=-1)


def _wave_columns(env: ManagerBasedRlEnv) -> torch.Tensor:
  """True on the wave column. False when the terrain grid is missing."""
  flags = _named_column_flags(env, _WAVE_COLUMNS, _WAVE_TYPES_ATTR)
  if flags is None:
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  return flags[env.scene.terrain.terrain_types]


def _obstacle_columns(env: ManagerBasedRlEnv) -> torch.Tensor | None:
  """True on a bump, barrier, inverse-stair, terrace, or cube column.

  Pyramid stairs are a descent and stay false. None when the grid is missing.
  """
  flags = _named_column_flags(env, _PROGRESS_COLUMNS, _PROGRESS_TYPES_ATTR)
  if flags is None:
    return None
  return flags[env.scene.terrain.terrain_types]


def _scored_heading(
  env: ManagerBasedRlEnv,
  command_name: str,
) -> torch.Tensor | None:
  """Heading the robot should have reached by the end of this step.

  The stored reference is the value at the start of the step. The command
  update after the reward stores this same advance, except when a new
  command was sampled, which snaps the reference instead.
  """
  term = env.command_manager.get_term(command_name)
  ref = getattr(term, "heading_ref", None)
  command = getattr(term, "vel_command_b", None)
  if ref is None or command is None:
    return None
  return ref + command[:, 2] * env.step_dt


def _reference_forward_speed(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Ground speed along the integrated heading, in m/s.

  Falls back to the body heading when the command has no reference.
  """
  heading = _scored_heading(env, command_name)
  if heading is None:
    return _heading_forward_speed(env, asset_cfg)
  velocity = env.scene[asset_cfg.name].data.root_link_lin_vel_w[:, :2]
  return torch.cos(heading) * velocity[:, 0] + torch.sin(heading) * velocity[:, 1]


def _body_heading_usable(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """True when body +X is far enough from vertical to define yaw."""
  flat = _body_forward_flat(env, asset_cfg)
  return torch.linalg.vector_norm(flat, dim=-1) >= _HEADING_FLAT_MIN


def _body_forward_flat(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Body +X projected onto the ground. Shape ``(num_envs, 2)``."""
  asset: Entity = env.scene[asset_cfg.name]
  quat = asset.data.root_link_quat_w
  body_x = _body_forward_row(quat).expand(quat.shape[0], 3)
  return quat_apply(quat, body_x.contiguous())[:, :2]


def _heading_forward_speed(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Horizontal speed along the current body forward axis, in m/s.

  Used when the command has no heading reference. The axis is projected onto
  the ground so a pitched climb still counts as forward. Near vertical the
  projection flips, and those steps contribute 0.
  """
  flat = _body_forward_flat(env, asset_cfg)
  length = torch.linalg.vector_norm(flat, dim=-1, keepdim=True)
  direction = flat / length.clamp(min=1e-6)
  velocity = env.scene[asset_cfg.name].data.root_link_lin_vel_w[:, :2]
  along = (direction * velocity).sum(dim=-1)
  usable = length.squeeze(-1) >= _HEADING_FLAT_MIN
  return torch.where(usable, along, torch.zeros_like(along))


def _body_forward_row(quat: torch.Tensor) -> torch.Tensor:
  """Unit body +X, cached so the step does not copy a host vector each time."""
  key = (str(quat.device), quat.dtype)
  cached = _BODY_FORWARD.get(key)
  if cached is not None:
    return cached
  cached = torch.zeros(3, device=quat.device, dtype=quat.dtype)
  cached[0] = 1.0
  _BODY_FORWARD[key] = cached
  return cached


def _named_column_flags(
  env: ManagerBasedRlEnv,
  columns: frozenset[str],
  attr: str,
) -> torch.Tensor | None:
  """Bool per sub-terrain, cached on ``env``. None when the grid is missing."""
  if hasattr(env, attr):
    return getattr(env, attr)
  flags = _column_flags(env, columns)
  setattr(env, attr, flags)
  return flags


def _column_flags(env: ManagerBasedRlEnv, columns: frozenset[str]) -> torch.Tensor | None:
  """One bool per sub-terrain name. None when the grid is missing."""
  terrain = getattr(env.scene, "terrain", None)
  generator = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
  if terrain is None or generator is None or not hasattr(terrain, "terrain_types"):
    return None
  names = tuple(generator.sub_terrains)
  return torch.tensor(
    [name in columns for name in names],
    device=terrain.terrain_types.device,
    dtype=torch.bool,
  )


def _masked_slip(slip: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
  """Mean slip over contacting wheels. No contact returns 0."""
  counted = torch.where(mask, slip, torch.zeros_like(slip))
  count = mask.sum(dim=-1)
  mean = counted.sum(dim=-1) / count.clamp(min=1).to(dtype=slip.dtype)
  return torch.where(count > 0, mean, torch.zeros_like(mean))


def _body_projected_gravity(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Gravity in the named body frame. The root is used when no body is set."""
  asset: Entity = env.scene[asset_cfg.name]
  quat = _body_quat_w(asset, asset_cfg)
  return quat_apply_inverse(quat, asset.data.gravity_vec_w)


def _body_quat_w(asset: Entity, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """World quaternion of one named body, or the root quaternion.

  A one-element body list is indexed with that Python int. Indexing with the
  list itself copies through the host and stalls the step.
  """
  body_ids = asset_cfg.body_ids
  if isinstance(body_ids, slice) or len(body_ids) == 0:
    return asset.data.root_link_quat_w
  if len(body_ids) == 1:
    return asset.data.body_link_quat_w[:, body_ids[0], :]
  return asset.data.body_link_quat_w[:, body_ids, :].squeeze(1)
