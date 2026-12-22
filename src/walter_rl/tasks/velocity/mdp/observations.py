"""WaLTER-specific observation terms."""

from __future__ import annotations

import torch

from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.observations import builtin_sensor, height_scan, joint_vel_rel
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.mdp.velocity_command import HEADING_FLAT_MIN
from mjlab.utils.lab_api.math import quat_apply, wrap_to_pi

from walter_rl.assets.motor_models import get_motor
from walter_rl.assets.walter_fs.waist import WAIST_EFFORT_LIMIT

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")
_BODY_X: dict[tuple[str, torch.dtype], torch.Tensor] = {}
_HIP_RATED_TORQUE_NM = get_motor("ak70_10_kv100").rated_torque_nm
_KNEE_RATED_TORQUE_NM = get_motor("ak80_64_kv80").rated_torque_nm
_WHEEL_RATED_TORQUE_NM = get_motor("ak10_9_v2_kv60").rated_torque_nm
_TORQUE_SCALE_ATTR = "_motor_torque_obs_scale"


def heading_sincos(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Sine and cosine of the error from the integrated heading.

  Columns are ``(sin e, cos e)``. Aligned is ``(0, 1)``. The stored reference
  is already the heading for this observation, because the command update
  runs before observations are read. Near vertical, and a command with no
  reference, return ``(0, 1)`` so a flipped yaw is not an input.
  """
  aligned = _aligned_heading(env)
  ref = _stored_heading_ref(env, command_name)
  if ref is None:
    return aligned
  yaw = env.scene[asset_cfg.name].data.heading_w
  error = wrap_to_pi(yaw - ref)
  encoded = torch.stack((torch.sin(error), torch.cos(error)), dim=-1)
  usable = _heading_axis_usable(env, asset_cfg) & torch.isfinite(error)
  return torch.where(usable.unsqueeze(-1), encoded, aligned)


def finite_projected_gravity(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Projected gravity with non-finite samples replaced by zero.

  A named body uses that link's frame. With no body set, the reading is the
  root, which is the rear torso.
  """
  from walter_rl.tasks.velocity.mdp.rewards import _body_projected_gravity

  gravity = _body_projected_gravity(env, asset_cfg)
  return torch.nan_to_num(gravity, nan=0.0, posinf=0.0, neginf=0.0)


def finite_joint_pos_rel(
  env: ManagerBasedRlEnv,
  biased: bool = False,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Relative joint position with non-finite samples replaced by zero."""
  from mjlab.envs.mdp.observations import joint_pos_rel

  position = joint_pos_rel(env, biased=biased, asset_cfg=asset_cfg)
  return torch.nan_to_num(position, nan=0.0, posinf=0.0, neginf=0.0)


def finite_builtin_sensor(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """IMU reading with non-finite samples replaced by zero."""
  return torch.nan_to_num(builtin_sensor(env, sensor_name), nan=0.0, posinf=0.0, neginf=0.0)


def finite_joint_vel_rel(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Joint velocity with non-finite samples clamped to a bounded range."""
  velocity = joint_vel_rel(env, asset_cfg=asset_cfg)
  return torch.nan_to_num(velocity, nan=0.0, posinf=40.0, neginf=-40.0)


def clipped_height_scan(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  clip_m: float = 1.0,
) -> torch.Tensor:
  """Height of each ray in meters, clipped to about ±``clip_m``.

  ``height_scan`` reports the sensor frame's clearance above the hit. A
  missed ray would otherwise come back as the full ray length and dominate
  the privileged vector, so those samples are clipped with the rest.
  """
  heights = height_scan(env, sensor_name=sensor_name)
  limit = abs(float(clip_m))
  finite = torch.nan_to_num(heights, nan=0.0, posinf=limit, neginf=-limit)
  return finite.clamp(-limit, limit)


def non_finite_root(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Terminate environments whose root state has left the finite range.

  A blown-up contact solve otherwise poisons the whole rollout with NaNs.
  Resetting those environments keeps training alive.
  """
  asset: Entity = env.scene[asset_cfg.name]
  pose_ok = torch.isfinite(asset.data.root_link_pos_w).all(dim=-1)
  vel_ok = torch.isfinite(asset.data.root_link_lin_vel_w).all(dim=-1)
  return ~(pose_ok & vel_ok)


# Skip the same two post-reset steps as ``terrain_edge_reached``. The root
# pose can still be the pre-reset position on those steps.
_TILE_EDGE_SETTLE_STEPS = 2


def left_spawn_tile(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """True once the root leaves the tile selected at the last reset.

  Tumble rewards and the curriculum read that spawn column. They do not
  follow the body onto a neighbor, so this ends the episode before the
  height scan and the reward describe different ground. A plane has no tiles.
  """
  corners = _spawn_tile_corners(env)
  if corners is None:
    return torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
  asset: Entity = env.scene[asset_cfg.name]
  root = asset.data.root_link_pos_w[:, :2]
  x0, y0, x1, y1 = corners
  outside = (root[:, 0] < x0) | (root[:, 0] > x1) | (root[:, 1] < y0) | (root[:, 1] > y1)
  settled = env.episode_length_buf > _TILE_EDGE_SETTLE_STEPS
  return outside & settled


def _spawn_tile_corners(
  env: ManagerBasedRlEnv,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
  """World-frame min and max corners of each env's spawn tile.

  The corner matches ``TerrainGenerator._get_sub_terrain_position``: row
  steps along x, column steps along y, and the grid is centered on the origin.
  """
  terrain = getattr(env.scene, "terrain", None)
  generator = getattr(getattr(terrain, "cfg", None), "terrain_generator", None)
  origins = getattr(terrain, "terrain_origins", None)
  levels = getattr(terrain, "terrain_levels", None)
  kinds = getattr(terrain, "terrain_types", None)
  if terrain is None or generator is None or origins is None:
    return None
  if terrain.cfg.terrain_type != "generator":
    return None
  if not isinstance(levels, torch.Tensor) or not isinstance(kinds, torch.Tensor):
    return None
  num_rows, num_cols = origins.shape[:2]
  size_x, size_y = float(generator.size[0]), float(generator.size[1])
  row = levels.to(dtype=origins.dtype)
  col = kinds.to(dtype=origins.dtype)
  x0 = -num_rows * size_x * 0.5 + row * size_x
  y0 = -num_cols * size_y * 0.5 + col * size_y
  return x0, y0, x0 + size_x, y0 + size_y


def joint_pos_sincos(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Sine and cosine of selected joint positions.

  Continuous knees can wind through full turns. Encoding the angle this way
  keeps the observation bounded while still telling the policy which way the
  leg is pointing.
  """
  asset: Entity = env.scene[asset_cfg.name]
  joint_pos = asset.data.joint_pos[:, _joint_index(asset_cfg, asset.data.joint_pos.device)]
  return torch.nan_to_num(
    torch.cat((torch.sin(joint_pos), torch.cos(joint_pos)), dim=-1),
    nan=0.0,
    posinf=0.0,
    neginf=0.0,
  )


def _aligned_heading(env: ManagerBasedRlEnv) -> torch.Tensor:
  """``(sin, cos)`` of a zero heading error."""
  aligned = torch.zeros(env.num_envs, 2, device=env.device)
  aligned[:, 1] = 1.0
  return aligned


def _stored_heading_ref(
  env: ManagerBasedRlEnv,
  command_name: str,
) -> torch.Tensor | None:
  """Heading reference after the command update, or None when unset."""
  term = env.command_manager.get_term(command_name)
  ref = getattr(term, "heading_ref", None)
  if ref is None:
    return None
  return ref


def _heading_axis_usable(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """True when body +X is far enough from vertical to define yaw."""
  asset: Entity = env.scene[asset_cfg.name]
  quat = asset.data.root_link_quat_w
  body_x = _body_x_row(quat).expand(quat.shape[0], 3)
  flat = quat_apply(quat, body_x.contiguous())[:, :2]
  return torch.linalg.vector_norm(flat, dim=-1) >= HEADING_FLAT_MIN


def _body_x_row(quat: torch.Tensor) -> torch.Tensor:
  """Unit body +X, cached so the step does not copy a host vector each time."""
  key = (str(quat.device), quat.dtype)
  cached = _BODY_X.get(key)
  if cached is not None:
    return cached
  cached = torch.zeros(3, device=quat.device, dtype=quat.dtype)
  cached[0] = 1.0
  _BODY_X[key] = cached
  return cached


def _joint_index(asset_cfg: SceneEntityCfg, device: torch.device) -> torch.Tensor | slice:
  """Joint ids as a device index. A Python list index copies through the host."""
  ids = asset_cfg.joint_ids
  if isinstance(ids, slice):
    return ids
  cached = getattr(asset_cfg, "_joint_index", None)
  if isinstance(cached, torch.Tensor) and cached.device == device:
    return cached
  cached = torch.tensor(ids, device=device, dtype=torch.long)
  asset_cfg._joint_index = cached
  return cached


def motor_torques(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Actuator forces scaled by each motor's rated torque.

  ``actuator_force`` is one scalar per hip, knee, and wheel. The 12-D
  scheme adds the waist. Dividing by the CubeMars rated torque, or by the
  waist effort limit, keeps the observation near ``[-1, 1]``.
  """
  asset: Entity = env.scene[asset_cfg.name]
  force = asset.data.actuator_force
  scale = _rated_torque_scale(env, asset, force)
  return torch.nan_to_num(force / scale, nan=0.0, posinf=1.0, neginf=-1.0)


def _rated_torque_scale(
  env: ManagerBasedRlEnv,
  asset: Entity,
  force: torch.Tensor,
) -> torch.Tensor:
  """Rated torque for each actuator, cached on the environment."""
  scale = getattr(env, _TORQUE_SCALE_ATTR, None)
  if isinstance(scale, torch.Tensor) and scale.shape[-1] == force.shape[-1]:
    return scale
  values = [_rated_torque_for_actuator(name) for name in asset.actuator_names]
  scale = torch.tensor(values, device=force.device, dtype=force.dtype)
  setattr(env, _TORQUE_SCALE_ATTR, scale)
  return scale


def _rated_torque_for_actuator(name: str) -> float:
  """Datasheet rated torque for a hip, knee, or wheel actuator name.

  Wheel motors are named after the axle joint (``fr_axle1``), not ``wheel``.
  """
  lowered = name.lower()
  if lowered == "waist":
    return WAIST_EFFORT_LIMIT
  if "wheel" in lowered or "axle" in lowered:
    return _WHEEL_RATED_TORQUE_NM
  if "knee" in lowered or "shin" in lowered:
    return _KNEE_RATED_TORQUE_NM
  return _HIP_RATED_TORQUE_NM


# Sliding coefficient on the wheel collision geoms. Matches
# walter_constants._WHEEL_FRICTION[0]; axes 1 and 2 are torsional and rolling.
_NOMINAL_WHEEL_SLIDING_FRICTION = 1.0
# env_cfgs._ROBOT_MASS_KG. Duplicated so observation terms do not import the
# task config (that module imports this one).
_NOMINAL_ROBOT_MASS_KG = 101.46
_ROBOT_WEIGHT_N = _NOMINAL_ROBOT_MASS_KG * 9.81
# Half-range of the velocity scene's base COM randomization, in meters.
_COM_OFFSET_SCALE_M = 0.025
_WHEEL_COUNT = 8
_TORSO_BODY_NAME = "back_torso"
_WHEEL_GEOM_NAMES = (
  "fr_wheel1_col",
  "fr_wheel2_col",
  "fl_wheel1_col",
  "fl_wheel2_col",
  "br_wheel1_col",
  "br_wheel2_col",
  "bl_wheel1_col",
  "bl_wheel2_col",
)
# Integrator installs one ContactSensor per wheel, primary = the geom above,
# secondary = terrain, fields = ("found", "force").
_WHEEL_GROUND_SENSOR_NAMES = tuple(f"wheel_ground_{index}" for index in range(_WHEEL_COUNT))
_PHYSICS_COLUMNS = (
  "friction",
  "mass_scale",
  "com_x",
  "com_y",
  "com_z",
  "effort_scale",
)


def wheel_contact_flags(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """1 when a wheel touches the ground, else 0. Shape ``(num_envs, 8)``.

  Column ``i`` is contact sensor ``wheel_ground_i``. The geom order is
  ``fr_wheel1_col``, ``fr_wheel2_col``, ``fl_wheel1_col``, ``fl_wheel2_col``,
  ``br_wheel1_col``, ``br_wheel2_col``, ``bl_wheel1_col``, ``bl_wheel2_col``.

  Each sensor is a ``ContactSensor`` with fields ``found`` and ``force``.
  ``found > 0`` means that wheel is in contact. When any of the eight
  sensors is missing, the flags come from MuJoCo contacts instead: a wheel
  counts when the other geom is not part of the robot, so wheel-to-wheel
  hits are left out.
  """
  flags, _forces = _wheel_ground(env, asset_cfg)
  return flags


def wheel_contact_force(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Normal force of each wheel divided by the documented robot weight.

  Shape is ``(num_envs, 8)``, same wheel order as ``wheel_contact_flags``.
  The denominator is ``101.46 * 9.81`` newtons (``_ROBOT_MASS_KG`` times
  gravity), so a mass change does not rescale this channel.

  In the contact frame, ``force[..., 0]`` is the normal and its absolute
  value is used. ``reduce="netforce"`` or ``global_frame=True`` stores the
  wrench in the world frame; the ground reaction is then the upward ``+z``
  component. The contact fallback uses the absolute constraint force at
  ``contact.efc_address[:, 0]``.
  """
  _flags, forces = _wheel_ground(env, asset_cfg)
  return forces


def physics_parameters(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Privileged physics vector, shape ``(num_envs, 6)``.

  Columns, in order: friction, mass_scale, com_x, com_y, com_z, effort_scale.

  ``friction`` is the mean sliding friction of the eight wheel collision
  geoms divided by 1.0, the MJCF sliding coefficient. ``mass_scale`` is the
  live ``back_torso`` mass in kilograms divided by 101.46
  (``env_cfgs._ROBOT_MASS_KG``). At the compiled model that is the torso
  link's share of the robot, not 1; a later scale on that body multiplies
  the channel. ``com_*`` is ``back_torso``'s center-of-mass offset from the
  compiled ``body_ipos``, in meters, divided by 0.025. ``effort_scale`` is
  0 until a reset event stores it.

  Friction, mass, and the COM offset are read from the live model on every
  call, so reset-mode domain randomization shows up without a further edit.
  Effort is read from ``env.physics_param_raw`` when that is a
  ``(num_envs,)`` tensor or column 5 of a ``(num_envs, 6)`` tensor, then
  from ``env.extras["physics_param_raw"]`` or ``env.extras["effort_scale"]``.
  """
  asset: Entity = env.scene[asset_cfg.name]
  com = _com_offset(env, asset)
  effort = _effort_scale(env)
  stacked = torch.stack(
    (
      _wheel_sliding_friction(env, asset),
      _torso_mass_scale(env, asset),
      com[:, 0],
      com[:, 1],
      com[:, 2],
      effort,
    ),
    dim=-1,
  )
  return torch.nan_to_num(stacked, nan=0.0, posinf=0.0, neginf=0.0)


def _wheel_ground(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Flags and weight-normalized normals, each ``(num_envs, 8)``.

  The eight sensors are read together. The result is reused while each
  sensor still returns the same ``data`` object mjlab cached for this step.
  """
  sensors = _wheel_ground_sensors(env)
  if sensors is None:
    asset: Entity = env.scene[asset_cfg.name]
    return _wheel_ground_from_contacts(env, asset)
  identity = tuple(id(sensor.data) for sensor in sensors)
  cached = getattr(env, "_wheel_ground_cache", None)
  if cached is not None and cached[0] == identity:
    return cached[1], cached[2]
  reading = _wheel_ground_from_sensors(sensors)
  env._wheel_ground_cache = (identity, reading[0], reading[1])
  return reading


def _wheel_ground_sensors(env: ManagerBasedRlEnv) -> list | None:
  """The eight ``wheel_ground_*`` sensors, or None when one is absent."""
  cached = getattr(env, "_wheel_ground_sensors", None)
  if cached is not None or getattr(env, "_wheel_ground_sensors_missing", False):
    return cached
  found = _lookup_wheel_ground_sensors(env)
  if found is None:
    env._wheel_ground_sensors_missing = True
    return None
  _require_shared_contact_frame(found)
  env._wheel_ground_sensors = found
  return found


def _lookup_wheel_ground_sensors(env: ManagerBasedRlEnv) -> list | None:
  """Resolve ``wheel_ground_0`` through ``wheel_ground_7``, or None."""
  sensors = env.scene.sensors
  found = []
  for name in _WHEEL_GROUND_SENSOR_NAMES:
    sensor = sensors.get(name) if hasattr(sensors, "get") else None
    if sensor is None:
      return None
    found.append(sensor)
  return found


def _require_shared_contact_frame(sensors: list) -> None:
  """The batched normal is only meaningful when every sensor uses one frame."""
  reduce, frame = _contact_frame(sensors[0])
  for sensor in sensors[1:]:
    other_reduce, other_frame = _contact_frame(sensor)
    if other_reduce == reduce and other_frame == frame:
      continue
    raise ValueError(
      "wheel_ground sensors must share reduce and global_frame, "
      f"got {reduce!r}/{frame} and {other_reduce!r}/{other_frame}."
    )


def _contact_frame(sensor: object) -> tuple[object, bool]:
  """``reduce`` mode and whether the wrench is stored in the world frame."""
  cfg = getattr(sensor, "cfg", None)
  return getattr(cfg, "reduce", "maxforce"), bool(getattr(cfg, "global_frame", False))


def _wheel_ground_from_sensors(
  sensors: list,
) -> tuple[torch.Tensor, torch.Tensor]:
  """One flag and one normal load per wheel, stacked on the wheel axis."""
  found, force = _stacked_contact(sensors)
  active = found > 0
  normal = _contact_normal(sensors[0], force) * active.to(dtype=force.dtype)
  flags = active.any(dim=-1).to(dtype=torch.float32)
  forces = normal.sum(dim=-1) / _ROBOT_WEIGHT_N
  return _finite(flags), _finite(forces)


def _stacked_contact(sensors: list) -> tuple[torch.Tensor, torch.Tensor]:
  """``found`` and ``force`` as ``(num_envs, 8, slots, ...)``."""
  founds = []
  forces = []
  for sensor in sensors:
    found, force = _slot_found_and_force(sensor)
    founds.append(found)
    forces.append(force)
  return torch.stack(founds, dim=1), torch.stack(forces, dim=1)


def _slot_found_and_force(sensor: object) -> tuple[torch.Tensor, torch.Tensor]:
  """Restore the slot axis the per-sensor loop used to unsqueeze."""
  data = sensor.data
  found = data.found
  force = data.force
  if found is None or force is None:
    name = getattr(getattr(sensor, "cfg", None), "name", sensor)
    raise ValueError(
      f"Contact sensor {name!r} must publish fields 'found' and 'force'."
    )
  if found.ndim == 1:
    found = found.unsqueeze(-1)
  if force.ndim == 2:
    force = force.unsqueeze(1)
  return found, force


def _contact_normal(sensor: object, force: torch.Tensor) -> torch.Tensor:
  """Normal load from a contact-frame or world-frame force."""
  cfg = getattr(sensor, "cfg", None)
  reduce = getattr(cfg, "reduce", "maxforce")
  global_frame = bool(getattr(cfg, "global_frame", False))
  # netforce and global_frame are world-frame wrenches. The ground pushes up.
  if reduce == "netforce" or global_frame:
    return force[..., 2].clamp_min(0.0)
  return force[..., 0].abs()


def _wheel_ground_from_contacts(
  env: ManagerBasedRlEnv,
  asset: Entity,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Flags and normals from ``data.contact`` when sensors are not installed."""
  data = env.sim.data
  nacon = _contact_count(data)
  zeros = torch.zeros(env.num_envs, _WHEEL_COUNT, device=env.device)
  if nacon <= 0:
    return zeros, zeros.clone()
  geom = data.contact.geom[:nacon].to(device=env.device).long()
  worlds = data.contact.worldid[:nacon].to(device=env.device).long()
  normal = _constraint_normal(data, nacon, worlds, env.device)
  flags, forces = _scatter_wheel_contacts(env, asset, geom, worlds, normal)
  return _finite(flags), _finite(forces / _ROBOT_WEIGHT_N)


def _contact_count(data: object) -> int:
  """Number of live contacts in the shared MuJoCo contact buffer."""
  count = data.nacon
  if isinstance(count, torch.Tensor):
    return int(count.reshape(-1)[0].item())
  return int(count)


def _constraint_normal(
  data: object,
  nacon: int,
  worlds: torch.Tensor,
  device: torch.device | str,
) -> torch.Tensor:
  """Absolute normal constraint force for each live contact."""
  address = data.contact.efc_address
  column = address[:nacon, 0] if address.ndim >= 2 else address[:nacon]
  column = column.to(device=device).long()
  worlds = worlds.to(device=device).long()
  normal = torch.zeros(nacon, device=device, dtype=torch.float32)
  force = data.efc.force
  in_range = (
    (column >= 0)
    & (worlds >= 0)
    & (worlds < force.shape[0])
    & (column < force.shape[1])
  )
  if int(in_range.sum()) == 0:
    return normal
  picked = force[worlds[in_range], column[in_range]]
  normal[in_range] = picked.abs().to(dtype=torch.float32)
  return normal


def _scatter_wheel_contacts(
  env: ManagerBasedRlEnv,
  asset: Entity,
  geom: torch.Tensor,
  worlds: torch.Tensor,
  normal: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Add each wheel-ground contact into that wheel's flag and force column."""
  wheel_ids = _wheel_geom_id_list(env, asset)
  nonrobot = _nonrobot_geom_mask(env, asset)
  g0 = geom[:, 0]
  g1 = geom[:, 1]
  limit = nonrobot.numel()
  valid = (g0 >= 0) & (g1 >= 0) & (g0 < limit) & (g1 < limit)
  valid = valid & (worlds >= 0) & (worlds < env.num_envs)
  # Wheel-wheel pairs are both on the robot, so neither side is ground.
  ground0 = valid & nonrobot[g0.clamp(0, limit - 1)]
  ground1 = valid & nonrobot[g1.clamp(0, limit - 1)]
  flags = torch.zeros(env.num_envs, _WHEEL_COUNT, device=env.device)
  forces = torch.zeros(env.num_envs, _WHEEL_COUNT, device=env.device)
  for index, wheel_id in enumerate(wheel_ids):
    match = ((g0 == wheel_id) & ground1) | ((g1 == wheel_id) & ground0)
    hit_worlds = worlds[match]
    flags[hit_worlds, index] = 1.0
    forces[:, index].index_add_(0, hit_worlds, normal[match])
  return flags, forces


def _wheel_sliding_friction(env: ManagerBasedRlEnv, asset: Entity) -> torch.Tensor:
  """Mean wheel sliding friction divided by the nominal value of 1."""
  ids = _wheel_geom_ids(env, asset)
  friction = _with_world(env.sim.model.geom_friction, env.num_envs)
  sliding = friction[:, ids, 0].mean(dim=-1)
  return sliding / _NOMINAL_WHEEL_SLIDING_FRICTION


def _torso_mass_scale(env: ManagerBasedRlEnv, asset: Entity) -> torch.Tensor:
  """Live ``back_torso`` mass divided by the 101.46 kg robot mass."""
  torso = _torso_body_id(env, asset)
  mass = _with_world(env.sim.model.body_mass, env.num_envs)
  return mass[:, torso] / _NOMINAL_ROBOT_MASS_KG


def _com_offset(env: ManagerBasedRlEnv, asset: Entity) -> torch.Tensor:
  """``back_torso`` COM delta from the compiled pose, divided by 0.025 m."""
  torso = _torso_body_id(env, asset)
  ipos = _with_world(env.sim.model.body_ipos, env.num_envs)
  live = ipos[:, torso, :]
  default = _default_body_ipos(env, torso, live)
  return (live - default) / _COM_OFFSET_SCALE_M


def _effort_scale(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Stored motor effort scale, or zeros when domain randomization has not written it."""
  for store in _effort_stores(env):
    column = _effort_column(store, env.num_envs)
    if column is not None:
      return column.to(device=env.device, dtype=torch.float32).reshape(env.num_envs)
  return torch.zeros(env.num_envs, device=env.device)


def _effort_stores(env: ManagerBasedRlEnv):
  """Attribute first, then the extras keys a reset event is expected to fill."""
  raw = getattr(env, "physics_param_raw", None)
  if raw is not None:
    yield raw
  extras = getattr(env, "extras", None)
  if not isinstance(extras, dict):
    return
  for key in ("physics_param_raw", "effort_scale"):
    value = extras.get(key)
    if value is not None:
      yield value


def _effort_column(store: object, num_envs: int) -> torch.Tensor | None:
  """Pull the effort channel out of a tensor or a dict that holds one."""
  if isinstance(store, dict):
    store = store.get("effort_scale")
  if not isinstance(store, torch.Tensor):
    return None
  if store.ndim == 1 and store.shape[0] == num_envs:
    return store
  if store.ndim == 2 and store.shape[0] == num_envs and store.shape[1] == 1:
    return store[:, 0]
  if store.ndim == 2 and store.shape[0] == num_envs and store.shape[1] >= 6:
    return store[:, _PHYSICS_COLUMNS.index("effort_scale")]
  return None


def _with_world(field: torch.Tensor, num_envs: int) -> torch.Tensor:
  """Give a model field a world axis.

  Unexpanded MuJoCo Warp fields keep a leading size of 1 and share one
  value across environments. Domain randomization replaces that array with
  a real per-environment copy. Both shapes are read here so a later reset
  event shows up without another change to this function.
  """
  if field.ndim >= 2 and field.shape[0] in (1, num_envs):
    if field.shape[0] == num_envs:
      return field
    return field.expand(num_envs, *field.shape[1:])
  return field.unsqueeze(0).expand(num_envs, *field.shape)


def _default_body_ipos(
  env: ManagerBasedRlEnv,
  torso: int,
  live: torch.Tensor,
) -> torch.Tensor:
  """Compiled COM of ``back_torso``, broadcast to the live tensor."""
  default = env.sim.get_default_field("body_ipos")
  default = default.to(device=live.device, dtype=live.dtype)
  if default.ndim == live.ndim and default.shape[0] == live.shape[0]:
    return default[:, torso]
  return default[torso]


def _wheel_geom_ids(env: ManagerBasedRlEnv, asset: Entity) -> torch.Tensor:
  """Global geom ids of the eight wheel collision geoms, in sensor order."""
  cached = getattr(env, "_privileged_wheel_geom_ids", None)
  if isinstance(cached, torch.Tensor) and cached.numel() == _WHEEL_COUNT:
    return cached
  local, names = asset.find_geoms(_WHEEL_GEOM_NAMES, preserve_order=True)
  if len(local) != _WHEEL_COUNT:
    raise ValueError(
      f"Expected {_WHEEL_COUNT} wheel geoms {_WHEEL_GEOM_NAMES}, found {names}."
    )
  ids = asset.indexing.geom_ids[local].to(device=env.device, dtype=torch.long)
  setattr(env, "_privileged_wheel_geom_ids", ids)
  return ids


def _wheel_geom_id_list(env: ManagerBasedRlEnv, asset: Entity) -> tuple[int, ...]:
  """Python ids for the wheel geoms, cached so the contact loop does not sync."""
  cached = getattr(env, "_privileged_wheel_geom_id_list", None)
  if isinstance(cached, tuple) and len(cached) == _WHEEL_COUNT:
    return cached
  values = tuple(int(geom_id) for geom_id in _wheel_geom_ids(env, asset).tolist())
  setattr(env, "_privileged_wheel_geom_id_list", values)
  return values


def _torso_body_id(env: ManagerBasedRlEnv, asset: Entity) -> int:
  """Global body id of ``back_torso``."""
  cached = getattr(env, "_privileged_torso_body_id", None)
  if isinstance(cached, int):
    return cached
  local, names = asset.find_bodies((_TORSO_BODY_NAME,), preserve_order=True)
  if len(local) != 1:
    raise ValueError(f"Expected one {_TORSO_BODY_NAME!r} body, found {names}.")
  body_id = int(asset.indexing.body_ids[local[0]].item())
  setattr(env, "_privileged_torso_body_id", body_id)
  return body_id


def _nonrobot_geom_mask(env: ManagerBasedRlEnv, asset: Entity) -> torch.Tensor:
  """True for geom ids that do not belong to the robot."""
  cached = getattr(env, "_privileged_nonrobot_geoms", None)
  if isinstance(cached, torch.Tensor):
    return cached
  ngeom = int(_with_world(env.sim.model.geom_friction, env.num_envs).shape[1])
  is_robot = torch.zeros(ngeom, dtype=torch.bool, device=env.device)
  robot_ids = asset.indexing.geom_ids.to(device=env.device, dtype=torch.long)
  is_robot[robot_ids] = True
  mask = ~is_robot
  setattr(env, "_privileged_nonrobot_geoms", mask)
  return mask


def _finite(values: torch.Tensor) -> torch.Tensor:
  """Replace NaN and inf so one bad contact cannot poison the rollout."""
  return torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
