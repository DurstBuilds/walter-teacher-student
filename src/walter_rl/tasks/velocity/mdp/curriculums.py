"""WaLTER terrain curriculum helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco
import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

from walter_rl.tasks.velocity.mdp.rewards import root_yaw
from walter_rl.tasks.velocity.mdp.teacher_schedule import (
  DEFAULT_KNOTS,
  DEFAULT_SPEED_BUMP_UNLOCK,
  PHASE_A_END,
  STEPS_PER_ITER,
  knot_value,
  learning_iteration,
  schedule_phase,
  terrain_columns_unlocked,
)

_COT_TARGET = "rewards.cost_of_transport.weight"
_REWARD_PARAM_KEYS = (
  "std",
  "lin_std",
  "ang_std",
  "target_height",
  "force_ref",
  "speed",
  "min_height",
  "deadzone",
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_SCENE_CFG = SceneEntityCfg("robot")
_MIN_CMD_SPEED = 0.1


def terrain_levels_along_spawn(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_SCENE_CFG,
  promote_distance_m: float | None = None,
  demote_fraction: float = 0.25,
) -> dict[str, torch.Tensor]:
  """Promote by travel along the spawn yaw, not by distance in any direction.

  Isotropic distance promotes a robot that yaws off the stairs and drives
  to the cell border. Progress here is world displacement projected onto the
  yaw latched at the start of the episode.
  """
  asset: Entity = env.scene[asset_cfg.name]
  terrain = env.scene.terrain
  assert terrain is not None
  terrain_generator = terrain.cfg.terrain_generator
  assert terrain_generator is not None
  command = env.command_manager.get_command(command_name)
  assert command is not None

  along = _progress_along_spawn(env, env_ids, asset)
  cmd_speed = command[env_ids, 0].abs()
  has_cmd = cmd_speed > _MIN_CMD_SPEED
  # None keeps the historical quarter-tile rule when no overlay is applied.
  if promote_distance_m is None:
    promote_dist = terrain_generator.size[0] / 4
  else:
    promote_dist = float(promote_distance_m)
  move_up = has_cmd & (along > promote_dist)
  move_down = has_cmd & (
    along < cmd_speed * env.max_episode_length_s * demote_fraction
  )
  move_down = move_down & ~move_up
  if env.common_step_counter == 0 or not hasattr(env, "spawn_yaw_w"):
    move_up = torch.zeros_like(move_up)
    move_down = torch.zeros_like(move_down)
  terrain.update_env_origins(env_ids, move_up, move_down)
  return _level_stats(env)


def _progress_along_spawn(env, env_ids: torch.Tensor, asset: Entity) -> torch.Tensor:
  """Meters traveled from the cell origin along the latched spawn yaw."""
  delta = asset.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2]
  yaw = getattr(env, "spawn_yaw_w", None)
  valid = getattr(env, "_spawn_yaw_valid", None)
  if yaw is None or valid is None:
    return torch.zeros(env_ids.shape[0], device=env.device)
  heading = yaw[env_ids]
  along = torch.cos(heading) * delta[:, 0] + torch.sin(heading) * delta[:, 1]
  return torch.where(valid[env_ids], along, torch.zeros_like(along))


def _level_stats(env) -> dict[str, torch.Tensor]:
  """Mean terrain level, overall and per sub-terrain column."""
  terrain = env.scene.terrain
  levels = terrain.terrain_levels.float()
  result: dict[str, torch.Tensor] = {
    "mean": torch.mean(levels),
    "max": torch.max(levels),
  }
  generator = terrain.cfg.terrain_generator
  if generator is None or terrain.terrain_origins is None:
    return result
  names = list(generator.sub_terrains.keys())
  if terrain.terrain_origins.shape[1] != len(names):
    return result
  for index, name in enumerate(names):
    mask = terrain.terrain_types == index
    if mask.any():
      result[name] = torch.mean(levels[mask])
  return result


_BUMP_COLUMNS = ("speed_bump_round", "speed_bump_square", "barriers")
_EASY_COLUMNS = ("flat", "wave")
_FACE_COLUMNS = _BUMP_COLUMNS + (
  "pyramid_stairs",
  "pyramid_stairs_inv",
  "terrace_stairs",
)
_PHASE_CODE = {"A": 0.0, "B": 1.0, "C": 2.0, "D": 3.0}
_ASSIGNED_TYPES = "_teacher_assigned_types"
_TERRAIN_GATE_RESTORED = "_teacher_terrain_gate_restored"
_BUMP_GATE_RESTORED = "_teacher_bump_gate_restored"
_BUMP_CROSSED = "_bump_crossed"
_ON_BUMP = "_on_bump_column"
_BUMP_WORLD_X = "_bump_center_world_x"
_IDENTITY_QUAT = (1.0, 0.0, 0.0, 0.0)


def terrain_levels_with_bump_gate(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_SCENE_CFG,
  promote_distance_m: float | None = None,
  demote_fraction: float = 0.25,
) -> dict[str, torch.Tensor]:
  """Promote with ``terrain_levels_along_spawn``, except ungated bump columns.

  Non-bump columns keep the distance rule. A bump column may move up only
  after the body has passed a recorded bump center on the tile it is leaving.
  Demotions are unchanged.
  """
  env_ids = _env_ids(env, env_ids)
  terrain = env.scene.terrain
  assert terrain is not None
  crossed = _crossed_bump(env, env_ids)
  _remember_crossing(env, env_ids, crossed)
  before = terrain.terrain_levels[env_ids].clone()
  old_origins = terrain.env_origins[env_ids].clone()
  old_types = terrain.terrain_types[env_ids].clone()
  terrain_levels_along_spawn(
    env,
    env_ids,
    command_name=command_name,
    asset_cfg=asset_cfg,
    promote_distance_m=promote_distance_m,
    demote_fraction=demote_fraction,
  )
  _revert_ungated_promotions(
    terrain, env_ids, before, old_origins, old_types, crossed
  )
  return _level_stats(env)


def gate_phase_a_columns(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  unlock_iteration: int = PHASE_A_END,
  speed_bump_unlock_iteration: int = DEFAULT_SPEED_BUMP_UNLOCK,
  steps_per_iter: int = STEPS_PER_ITER,
) -> dict[str, float]:
  """Keep resets on flat and wave until obstacle and bump gates open.

  The assigned column is stashed on the first call. Phase A overwrites the
  live type, which would otherwise throw away stairs and bumps. At
  ``unlock_iteration`` every non-bump column returns once at row 0. Speed
  bumps return at ``speed_bump_unlock_iteration``. Either gate may come first.
  Until its gate opens, that assignment keeps training on flat or wave.
  """
  env_ids = _env_ids(env, env_ids)
  terrain = env.scene.terrain
  if terrain is None or terrain.terrain_origins is None:
    return {"unlocked": 0.0, "bump_unlocked": 0.0}
  _stash_assigned_types(env, terrain)
  iteration = learning_iteration(int(env.common_step_counter), steps_per_iter)
  terrain_open = terrain_columns_unlocked(iteration, unlock_iteration)
  bump_open = terrain_columns_unlocked(iteration, speed_bump_unlock_iteration)
  if terrain_open:
    _restore_terrain_gate_columns(env, terrain, env_ids)
  if bump_open:
    _restore_bump_gate_columns(env, terrain, env_ids)
  if not terrain_open:
    _force_gated_obstacle_columns(env, terrain, env_ids)
  if not bump_open:
    _force_gated_bump_columns(env, terrain, env_ids)
  return {"unlocked": float(terrain_open), "bump_unlocked": float(bump_open)}


def log_teacher_schedule(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  ramps: list | None = None,
  knots: list | None = None,
  steps_per_iter: int = STEPS_PER_ITER,
) -> dict[str, float]:
  """Scheduled reward values, phase, column mix, crossings, and rollovers.

  Phase is encoded ``A=0``, ``B=1``, ``C=2``, ``D=3``. Column fractions are
  over every environment. Knee speed and bump crossings use the episode
  that just ended. ``knots`` alone is treated as a cost-of-transport ramp.
  """
  env_ids = _env_ids(env, env_ids)
  schedule = _normalize_ramps(ramps, knots)
  write_scheduled_params(
    env, env_ids, ramps=schedule, steps_per_iter=steps_per_iter
  )
  iteration = learning_iteration(int(env.common_step_counter), steps_per_iter)
  phase_knots = schedule[0]["knots"] if schedule else list(DEFAULT_KNOTS)
  result = {
    "phase": _PHASE_CODE[schedule_phase(iteration, phase_knots)],
    "bump_crossings": _crossing_rate(env, env_ids),
    "rollover": _rollover_rate(env, env_ids),
  }
  for ramp in schedule:
    target = str(ramp["target"])
    if not target.startswith("rewards."):
      continue
    result[_ramp_log_key(target)] = float(
      knot_value(iteration, ramp["knots"])
    )
  result.update(_column_population(env))
  return result


def write_scheduled_params(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None = None,
  ramps: list | None = None,
  knots: list | None = None,
  steps_per_iter: int = STEPS_PER_ITER,
) -> None:
  """Write scheduled reward weights and params for this learning iteration.

  ``knots`` alone is treated as a cost-of-transport ramp for older configs.
  """
  del env_ids
  iteration = learning_iteration(int(env.common_step_counter), steps_per_iter)
  for ramp in _normalize_ramps(ramps, knots):
    target = str(ramp["target"])
    if not target.startswith("rewards."):
      continue
    value = float(knot_value(iteration, ramp["knots"]))
    _write_reward_target(env, target, value)


def write_cot_weight(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None = None,
  ramps: list | None = None,
  knots: list | None = None,
  steps_per_iter: int = STEPS_PER_ITER,
) -> None:
  """Compatibility alias for :func:`write_scheduled_params`."""
  write_scheduled_params(
    env,
    env_ids,
    ramps=ramps,
    knots=knots,
    steps_per_iter=steps_per_iter,
  )


def _normalize_ramps(ramps: list | None, knots: list | None) -> list[dict]:
  """Prefer ``ramps``; fall back to a single CoT ramp from ``knots``."""
  if ramps is not None:
    return list(ramps)
  if knots is not None:
    return [{"target": _COT_TARGET, "knots": knots}]
  return [{"target": _COT_TARGET, "knots": list(DEFAULT_KNOTS)}]


def _ramp_log_key(target: str) -> str:
  """TensorBoard key for one scheduled reward target."""
  if target == _COT_TARGET:
    return "cot_weight"
  return target.replace(".", "_")


def _write_reward_target(env: ManagerBasedRlEnv, target: str, value: float) -> None:
  """Set one reward weight or scalar param from a dotted target id."""
  parts = target.split(".")
  if len(parts) != 3 or parts[0] != "rewards":
    return
  _name, term_name, key = parts
  term = env.reward_manager.get_term_cfg(term_name)
  if key == "weight":
    term.weight = value
    return
  if key in _REWARD_PARAM_KEYS:
    term.params[key] = value


def face_tile_forward(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  asset_cfg: SceneEntityCfg = _DEFAULT_SCENE_CFG,
) -> None:
  """Aim bump, stair, and terrace spawns along tile +x.

  ``reset_base`` draws yaw from a full turn. Tiles are axis-aligned, so yaw
  0 is the tile +x that meets the bumps, barriers, stairs, and terrace head-on.
  Flat and wave keep the sampled yaw.
  """
  env_ids = _env_ids(env, env_ids)
  picked = _column_members(env, env_ids, _FACE_COLUMNS)
  if not bool(picked.any()):
    return
  asset: Entity = env.scene[asset_cfg.name]
  ids = env_ids[picked]
  qadr = asset.data.indexing.free_joint_q_adr
  pose = asset.data.data.qpos[ids][:, qadr].clone()
  pose[:, 3:7] = pose.new_tensor(_IDENTITY_QUAT)
  asset.write_root_link_pose_to_sim(pose, env_ids=ids)


def latch_spawn_yaw(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  asset_cfg: SceneEntityCfg = _DEFAULT_SCENE_CFG,
) -> None:
  """Record the yaw just written, for ``terrain_levels_along_spawn``.

  The distance curriculum reads ``spawn_yaw_w`` at the next reset, before
  this event runs again, so the value here is the heading of the episode
  that is about to start.
  """
  env_ids = _env_ids(env, env_ids)
  asset: Entity = env.scene[asset_cfg.name]
  qadr = asset.data.indexing.free_joint_q_adr
  quat = asset.data.data.qpos[env_ids][:, qadr[3:7]]
  yaw = root_yaw(quat)
  stored = getattr(env, "spawn_yaw_w", None)
  valid = getattr(env, "_spawn_yaw_valid", None)
  if not isinstance(stored, torch.Tensor) or stored.shape[0] != env.num_envs:
    stored = torch.zeros(env.num_envs, device=env.device)
    valid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    env.spawn_yaw_w = stored
    env._spawn_yaw_valid = valid
  stored[env_ids] = yaw
  valid[env_ids] = True


def envs_past_bump(env: ManagerBasedRlEnv) -> torch.Tensor:
  """True where the body is past a recorded center on its current bump tile."""
  return _crossed_bump(env, _env_ids(env, None))


def _env_ids(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor | slice | None
) -> torch.Tensor:
  """Concrete env indices. Curriculum may pass a slice on a full reset."""
  if isinstance(env_ids, torch.Tensor):
    return env_ids.to(device=env.device, dtype=torch.long)
  return torch.arange(env.num_envs, device=env.device, dtype=torch.long)


def _remember_crossing(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  crossed: torch.Tensor,
) -> None:
  """Keep the pre-gate bump mask. Phase A rewrites the live column."""
  on_bump = _column_members(env, env_ids, _BUMP_COLUMNS)
  crossed_all = getattr(env, _BUMP_CROSSED, None)
  on_all = getattr(env, _ON_BUMP, None)
  if not isinstance(crossed_all, torch.Tensor) or crossed_all.shape[0] != env.num_envs:
    crossed_all = torch.zeros(env.num_envs, device=env.device)
    on_all = torch.zeros(env.num_envs, device=env.device)
    setattr(env, _BUMP_CROSSED, crossed_all)
    setattr(env, _ON_BUMP, on_all)
  crossed_all[env_ids] = crossed.float()
  on_all[env_ids] = on_bump.float()


def _revert_ungated_promotions(
  terrain,
  env_ids: torch.Tensor,
  before: torch.Tensor,
  old_origins: torch.Tensor,
  old_types: torch.Tensor,
  crossed: torch.Tensor,
) -> None:
  """Put bump envs back when they moved up without passing a center."""
  after = terrain.terrain_levels[env_ids]
  changed = after != before
  demoted = after == (before - 1)
  promoted = changed & ~demoted
  on_bump = _types_in(terrain, old_types, _BUMP_COLUMNS)
  illegal = on_bump & promoted & ~crossed
  if not bool(illegal.any()):
    return
  terrain.terrain_levels[env_ids[illegal]] = before[illegal]
  terrain.env_origins[env_ids[illegal]] = old_origins[illegal]


def _stash_assigned_types(env: ManagerBasedRlEnv, terrain) -> None:
  """Remember the startup column. Later phase-A writes must not replace it."""
  if getattr(env, _ASSIGNED_TYPES, None) is not None:
    return
  setattr(env, _ASSIGNED_TYPES, terrain.terrain_types.clone())


def _restore_terrain_gate_columns(env, terrain, env_ids: torch.Tensor) -> None:
  """Return non-bump envs to their stashed column the first time that gate opens."""
  assigned = getattr(env, _ASSIGNED_TYPES, None)
  if not isinstance(assigned, torch.Tensor):
    return
  restored = _gate_restored_mask(env, _TERRAIN_GATE_RESTORED)
  pending = ~restored[env_ids]
  if not bool(pending.any()):
    return
  ids = env_ids[pending]
  is_bump = _types_in(terrain, assigned[ids], _BUMP_COLUMNS)
  restore_ids = ids[~is_bump]
  if restore_ids.numel() == 0:
    return
  _apply_column_restore(terrain, restore_ids, assigned, zero_obstacle_levels=True)
  restored[restore_ids] = True


def _restore_bump_gate_columns(env, terrain, env_ids: torch.Tensor) -> None:
  """Return bump-assigned envs to their column at row 0 once the bump gate opens."""
  assigned = getattr(env, _ASSIGNED_TYPES, None)
  if not isinstance(assigned, torch.Tensor):
    return
  restored = _gate_restored_mask(env, _BUMP_GATE_RESTORED)
  pending = ~restored[env_ids]
  if not bool(pending.any()):
    return
  ids = env_ids[pending]
  is_bump = _types_in(terrain, assigned[ids], _BUMP_COLUMNS)
  restore_ids = ids[is_bump]
  if restore_ids.numel() == 0:
    return
  terrain.terrain_levels[restore_ids] = 0
  _apply_column_restore(terrain, restore_ids, assigned, zero_obstacle_levels=False)
  restored[restore_ids] = True


def _force_gated_obstacle_columns(env, terrain, env_ids: torch.Tensor) -> None:
  """Keep non-bump assignments on flat or wave while the terrain gate stays closed."""
  assigned = getattr(env, _ASSIGNED_TYPES, None)
  if not isinstance(assigned, torch.Tensor):
    _force_easy_columns(terrain, env_ids)
    return
  restored = _gate_restored_mask(env, _TERRAIN_GATE_RESTORED)
  is_bump = _types_in(terrain, assigned[env_ids], _BUMP_COLUMNS)
  pending = ~restored[env_ids] & ~is_bump
  if not bool(pending.any()):
    return
  ids = env_ids[pending]
  _force_easy_columns(terrain, ids)


def _force_gated_bump_columns(env, terrain, env_ids: torch.Tensor) -> None:
  """Keep bump assignments on flat or wave while the bump gate stays closed."""
  assigned = getattr(env, _ASSIGNED_TYPES, None)
  if not isinstance(assigned, torch.Tensor):
    _force_easy_columns(terrain, env_ids)
    return
  restored = _gate_restored_mask(env, _BUMP_GATE_RESTORED)
  is_bump = _types_in(terrain, assigned[env_ids], _BUMP_COLUMNS)
  pending = is_bump & ~restored[env_ids]
  if not bool(pending.any()):
    return
  ids = env_ids[pending]
  _force_easy_columns(terrain, ids)


def _gate_restored_mask(env, attr: str) -> torch.Tensor:
  """Per-env bool mask: this column gate has already run for that env."""
  restored = getattr(env, attr, None)
  if not isinstance(restored, torch.Tensor) or restored.shape[0] != env.num_envs:
    restored = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    setattr(env, attr, restored)
  return restored


def _apply_column_restore(
  terrain,
  ids: torch.Tensor,
  assigned: torch.Tensor,
  *,
  zero_obstacle_levels: bool,
) -> None:
  """Put envs on their stashed column and refresh spawn origins."""
  terrain.terrain_types[ids] = assigned[ids]
  if zero_obstacle_levels:
    on_obstacle = _types_in(terrain, assigned[ids], _EASY_COLUMNS)
    obstacle_ids = ids[~on_obstacle]
    if obstacle_ids.numel() > 0:
      terrain.terrain_levels[obstacle_ids] = 0
  levels = terrain.terrain_levels[ids]
  terrain.env_origins[ids] = terrain.terrain_origins[levels, terrain.terrain_types[ids]]


def _force_easy_columns(terrain, env_ids: torch.Tensor) -> None:
  """Send a reset to flat or wave, keeping a type that is already one of those."""
  names = list(terrain.cfg.terrain_generator.sub_terrains)
  flat = names.index(_EASY_COLUMNS[0])
  wave = names.index(_EASY_COLUMNS[1])
  current = terrain.terrain_types[env_ids]
  keep = (current == flat) | (current == wave)
  parity = torch.where((env_ids % 2) == 0, flat, wave).to(dtype=current.dtype)
  terrain.terrain_types[env_ids] = torch.where(keep, current, parity)
  levels = terrain.terrain_levels[env_ids]
  terrain.env_origins[env_ids] = terrain.terrain_origins[
    levels, terrain.terrain_types[env_ids]
  ]


def _crossed_bump(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> torch.Tensor:
  """True when travel along the spawn yaw passes one recorded center."""
  terrain = env.scene.terrain
  crossed = torch.zeros(env_ids.shape[0], dtype=torch.bool, device=env.device)
  if terrain is None or terrain.env_origins is None:
    return crossed
  cache = _bump_center_world_x(env)
  asset: Entity = env.scene["robot"]
  pos = asset.data.root_link_pos_w[env_ids, :2]
  heading = _spawn_heading(env, env_ids)
  origins = terrain.env_origins[env_ids]
  delta = pos - origins[:, :2]
  along = torch.cos(heading) * delta[:, 0] + torch.sin(heading) * delta[:, 1]
  levels = terrain.terrain_levels[env_ids].detach().cpu().tolist()
  kinds = terrain.terrain_types[env_ids].detach().cpu().tolist()
  origin_x = origins[:, 0]
  for index, (level, kind) in enumerate(zip(levels, kinds)):
    centers = cache.get((int(kind), int(level)))
    if centers is None or centers.numel() == 0:
      continue
    center_along = torch.cos(heading[index]) * (centers - origin_x[index])
    crossed[index] = bool((along[index] > center_along).any())
  return crossed


def _bump_center_world_x(env: ManagerBasedRlEnv) -> dict[tuple[int, int], torch.Tensor]:
  """World-x of each recorded center, keyed by ``(column, row)``."""
  cached = getattr(env, _BUMP_WORLD_X, None)
  if cached is not None:
    return cached
  cached = {}
  terrain = env.scene.terrain
  generator = None if terrain is None else terrain.cfg.terrain_generator
  if generator is None:
    setattr(env, _BUMP_WORLD_X, cached)
    return cached
  model = env.sim.mj_model
  expected = False
  for column, sub in enumerate(generator.sub_terrains.values()):
    centers = getattr(sub, "bump_centers", None)
    if not isinstance(centers, dict) or not centers:
      continue
    expected = True
    for row, tile_id in _row_tile_ids(centers).items():
      xs = _center_geom_x(model, tile_id)
      if xs:
        cached[(column, row)] = torch.tensor(xs, device=env.device)
  if expected and not cached:
    raise RuntimeError("Speed-bump tiles recorded centers, but no center geoms were compiled.")
  setattr(env, _BUMP_WORLD_X, cached)
  return cached


def _row_tile_ids(centers: dict) -> dict[int, str]:
  """Map a difficulty row to the tile id written just before its row key."""
  last_tile: str | None = None
  mapping: dict[int, str] = {}
  for key in centers:
    text = str(key)
    if text.startswith("row:"):
      if last_tile is not None:
        mapping[int(text.split(":", 1)[1])] = last_tile
      continue
    last_tile = text
  return mapping


def _center_geom_x(model, tile_id: str) -> list[float]:
  """World x of ``speed_bump_center_{tile_id}_*`` geoms, in order."""
  xs: list[float] = []
  index = 0
  while True:
    name = f"speed_bump_center_{tile_id}_{index}"
    geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    if geom_id < 0:
      break
    body_id = int(model.geom_bodyid[geom_id])
    xs.append(float(model.body_pos[body_id][0] + model.geom_pos[geom_id][0]))
    index += 1
  return xs


def _spawn_heading(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> torch.Tensor:
  """Latched spawn yaw, or zeros when the latch has not run yet."""
  yaw = getattr(env, "spawn_yaw_w", None)
  valid = getattr(env, "_spawn_yaw_valid", None)
  heading = torch.zeros(env_ids.shape[0], device=env.device)
  if not isinstance(yaw, torch.Tensor):
    return heading
  heading = yaw[env_ids]
  if isinstance(valid, torch.Tensor):
    heading = torch.where(valid[env_ids], heading, torch.zeros_like(heading))
  return heading


def _column_population(env: ManagerBasedRlEnv) -> dict[str, float]:
  """Mean level, per-column fraction, and mean absolute knee speed."""
  terrain = env.scene.terrain
  empty = {
    "mean_level": 0.0,
    "frac_obstacle": 0.0,
    "knee_flat_wave": 0.0,
    "knee_bump": 0.0,
  }
  if terrain is None or terrain.cfg.terrain_generator is None:
    return empty
  names = list(terrain.cfg.terrain_generator.sub_terrains)
  speed = _knee_abs_speed(env)
  types = terrain.terrain_types
  easy = _types_in(terrain, types, _EASY_COLUMNS)
  bump = _types_in(terrain, types, _BUMP_COLUMNS)
  result = {
    "mean_level": float(terrain.terrain_levels.float().mean()),
    "frac_obstacle": float((~easy).float().mean()),
    "knee_flat_wave": _masked_mean(speed, easy),
    "knee_bump": _masked_mean(speed, bump),
  }
  for index, name in enumerate(names):
    mask = types == index
    result[f"frac_{name}"] = float(mask.float().mean())
    result[f"knee_{name}"] = _masked_mean(speed, mask)
  return result


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> float:
  """Mean of ``values`` on ``mask``, or 0 when the mask is empty."""
  if not bool(mask.any()):
    return 0.0
  return float(values[mask].mean())


def _knee_abs_speed(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Mean absolute knee joint speed for each environment."""
  asset: Entity = env.scene["robot"]
  joint_ids = getattr(env, "_teacher_knee_ids", None)
  if joint_ids is None:
    joint_ids, _names = asset.find_joints((r".*_knee",), preserve_order=True)
    env._teacher_knee_ids = joint_ids
  return asset.data.joint_vel[:, joint_ids].abs().mean(dim=-1)


def _crossing_rate(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> float:
  """Fraction of bump-column resets that passed a recorded center."""
  on_bump = getattr(env, _ON_BUMP, None)
  crossed = getattr(env, _BUMP_CROSSED, None)
  if not isinstance(on_bump, torch.Tensor) or not isinstance(crossed, torch.Tensor):
    return 0.0
  picked = on_bump[env_ids] > 0
  if not bool(picked.any()):
    return 0.0
  return float(crossed[env_ids][picked].mean())


def _rollover_rate(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> float:
  """Fraction of these resets caused by a fall or a torso-ground hit."""
  if int(env.common_step_counter) == 0:
    return 0.0
  fell = _term_done(env, "fell_over", env_ids)
  torso = _term_done(env, "torso_contact", env_ids)
  return float((fell | torso).float().mean())


def _term_done(
  env: ManagerBasedRlEnv, name: str, env_ids: torch.Tensor
) -> torch.Tensor:
  """Done flags for one termination, or false when that term is absent."""
  if name not in env.termination_manager.active_terms:
    return torch.zeros(env_ids.shape[0], dtype=torch.bool, device=env.device)
  return env.termination_manager.get_term(name)[env_ids]


def _column_members(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor, names: tuple[str, ...]
) -> torch.Tensor:
  """True for ``env_ids`` whose live column is one of ``names``."""
  terrain = env.scene.terrain
  types = getattr(terrain, "terrain_types", None) if terrain is not None else None
  if terrain is None or types is None or terrain.cfg.terrain_generator is None:
    return torch.zeros(env_ids.shape[0], dtype=torch.bool, device=env.device)
  return _types_in(terrain, types[env_ids], names)


def _types_in(terrain, types: torch.Tensor, names: tuple[str, ...]) -> torch.Tensor:
  """True where ``types`` indexes one of ``names``."""
  generator = terrain.cfg.terrain_generator
  if generator is None:
    return torch.zeros(types.shape[0], dtype=torch.bool, device=types.device)
  sub = list(generator.sub_terrains)
  mask = torch.zeros(types.shape[0], dtype=torch.bool, device=types.device)
  for name in names:
    if name in sub:
      mask |= types == sub.index(name)
  return mask
