"""Reward terms used by the privileged teacher."""

from __future__ import annotations

import torch

from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse

from walter_rl.assets.walter_fs.walter_constants import KNEE_TUMBLE_THRESHOLD
from walter_rl.tasks.velocity.mdp.observations import (
  motor_torques,
  wheel_contact_flags,
)

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")
# Fallback when a contact sensor reports a hit but no force history.
_TORSO_TOUCH_N = 1.0

# Positive mechanical work only. Regeneration is not credited.
_GRAVITY_MPS2 = 9.81
_COT_SPEED_FLOOR_MPS = 0.1
_WHEEL_RADIUS_M = 0.11
_ACTUATED_JOINT_PATTERNS = (r".*_hip", r".*_knee", r".*_axle[12]")
_WHEEL_JOINT_PATTERN = r".*_axle[12]"
_WHEEL_CONTACT_ATTR = "wheel_contact"
# Stairs and both speed-bump columns. Flat, waves, rough, and cubes pay nothing.
_CLIMB_COLUMNS = frozenset({
  "speed_bump_round",
  "speed_bump_square",
  "pyramid_stairs",
  "pyramid_stairs_inv",
})
_TUMBLE_ACTION = "knee_tumble"
_TUMBLE_INDEX_ATTR = "_tumble_climb_action_index"
_CLIMB_TYPES_ATTR = "_tumble_climb_type_flags"
# Forward command above this, and body speed below the stall, counts as stuck.
TUMBLE_CLIMB_COMMAND_MIN = 0.2
TUMBLE_CLIMB_STALL_SPEED = 0.15

# Front then rear, left then right. Positive angle is toward body −X.
_HIP_STANCE_NAMES = ("fl_hip", "fr_hip", "bl_hip", "br_hip")
_HIP_STANCE_IDS = "_hip_stance_ids"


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
  """Reward body-frame forward speed matching the commanded speed.

  Lateral and vertical velocity are left out. A climb or a turn moves the
  root off the forward axis without missing this term.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  error = torch.square(command[:, 0] - asset.data.root_link_lin_vel_b[:, 0])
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


def actual_linear_velocity(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Body-frame forward root speed in m/s.

  Same component as ``track_body_forward`` compares to the twist command.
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

  Stairs and both speed-bump columns qualify. The return is the raw tumble
  action, limited to ``KNEE_TUMBLE_THRESHOLD``, so the bonus grows until the
  knees are about to spin and then stops. A negative action still counts:
  that is what walks the mean up from the dead zone. Flat ground, waves, a
  moving robot, and a command that is not forward all return 0.
  """
  raw = _tumble_raw(env)
  if raw is None:
    return torch.zeros(env.num_envs, device=env.device)
  active = _climb_stall(env, command_name, command_min, stall_speed, asset_cfg)
  capped = torch.clamp(raw, max=KNEE_TUMBLE_THRESHOLD)
  return torch.where(active, capped, torch.zeros_like(capped))


def limb_torque_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Mean squared motor torque, each divided by its rated torque.

  Hips, knees, and wheels all count. The value is near 1 when every motor
  sits at its continuous rating. The reward weight supplies the sign.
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
  total: torch.Tensor | None = None
  for name, sensor in env.scene.sensors.items():
    # MuJoCo also registers each contact channel as a builtin sensor whose
    # name starts with the same prefix. Only the contact sensors count pairs.
    if not name.startswith("wheel_pair_") or not isinstance(sensor, ContactSensor):
      continue
    found = sensor.data.found
    assert found is not None
    hits = (found > 0).any(dim=-1).float()
    total = hits if total is None else total + hits
  if total is None:
    return torch.zeros(env.num_envs, device=env.device)
  return total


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

  Each hip, knee, and wheel contributes ``max(tau * qdot, 0)``. The
  locked waist is not included. Negative power is regeneration and is
  dropped, so braking does not reduce the cost.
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
  """Negative cost of transport. The schedule weight is applied outside.

  ``r = -P_mech / (m g max(||v_cmd_xy||, 0.1))``. The curriculum writes a
  non-negative weight, so this return stays a penalty.
  """
  return -cost_of_transport_metric(env, command_name, asset_cfg)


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
  """Squared roll from upright, in rad². Level is zero."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.square(_torso_roll(asset.data.projected_gravity_b))


def hip_inward(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Mean squared inward hip angle, in rad². Outward and vertical are 0."""
  return _hip_inward(_hip_stance_angles(env, asset_cfg))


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


def _hip_inward(angles: torch.Tensor) -> torch.Tensor:
  """Mean squared tuck. Front inward is positive; rear inward is negative."""
  front = torch.relu(angles[:, 0:2])
  rear = torch.relu(-angles[:, 2:4])
  tucked = torch.cat((front, rear), dim=-1)
  return torch.mean(torch.square(tucked), dim=-1)


def _actuated_effort(asset: Entity) -> tuple[torch.Tensor, torch.Tensor]:
  """Joint-space actuator force and velocity for hips, knees, and wheels."""
  joint_ids, _names = asset.find_joints(_ACTUATED_JOINT_PATTERNS)
  return (
    asset.data.qfrc_actuator[:, joint_ids],
    asset.data.joint_vel[:, joint_ids],
  )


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


def _wheel_tangential_slip(asset: Entity) -> torch.Tensor:
  """``|omega * R - v_body_x|`` for each axle.

  Every axle uses the same sign. Positive rate is the forward command on
  both sides, so the residual is not flipped per wheel.
  """
  joint_ids, _names = asset.find_joints(_WHEEL_JOINT_PATTERN)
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


def _tumble_raw(env: ManagerBasedRlEnv) -> torch.Tensor | None:
  """The knee-tumble scalar from the raw policy output, or None when absent."""
  index = getattr(env, _TUMBLE_INDEX_ATTR, None)
  if index is None:
    index = _tumble_action_index(env)
    setattr(env, _TUMBLE_INDEX_ATTR, index)
  if index < 0:
    return None
  return env.action_manager.action[:, index]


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
  if hasattr(env, _CLIMB_TYPES_ATTR):
    return getattr(env, _CLIMB_TYPES_ATTR)
  flags = _climb_flags_from_scene(env)
  setattr(env, _CLIMB_TYPES_ATTR, flags)
  return flags


def _climb_flags_from_scene(env: ManagerBasedRlEnv) -> torch.Tensor | None:
  """One bool per sub-terrain name. None when the grid is missing."""
  terrain = getattr(env.scene, "terrain", None)
  generator = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
  if terrain is None or generator is None or not hasattr(terrain, "terrain_types"):
    return None
  names = tuple(generator.sub_terrains)
  return torch.tensor(
    [name in _CLIMB_COLUMNS for name in names],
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
  """World quaternion of one named body, or the root quaternion."""
  body_ids = asset_cfg.body_ids
  if isinstance(body_ids, slice) or len(body_ids) == 0:
    return asset.data.root_link_quat_w
  return asset.data.body_link_quat_w[:, body_ids, :].squeeze(1)
