"""WaLTER terrain curriculum helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco
import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

from walter_rl.tasks.velocity.mdp.rewards import root_yaw
from walter_rl.tasks.velocity.mdp.speed_bump import WHEEL_RADIUS_M, bump_height
from walter_rl.tasks.velocity.mdp.teacher_schedule import (
  cot_weight,
  learning_iteration,
  schedule_phase,
  terrain_columns_unlocked,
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
  promote_dist = terrain_generator.size[0] / 4
  move_up = has_cmd & (along > promote_dist)
  move_down = has_cmd & (along < cmd_speed * env.max_episode_length_s * 0.25)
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


def terrain_levels_hold_max(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_SCENE_CFG,
) -> dict[str, torch.Tensor]:
  """Promote/demote by commanded-direction progress; hold at the hardest row.

  Uses displacement along the velocity command, not isotropic distance from
  spawn, so circling/tumbling in place cannot farm promotions. Clearing the
  top row keeps the env on the hardest difficulty instead of re-rolling.
  """
  asset: Entity = env.scene[asset_cfg.name]
  terrain = env.scene.terrain
  assert terrain is not None
  terrain_generator = terrain.cfg.terrain_generator
  assert terrain_generator is not None
  command = env.command_manager.get_command(command_name)
  assert command is not None

  delta_xy = asset.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2]
  cmd_xy = command[env_ids, :2]
  cmd_speed = torch.linalg.norm(cmd_xy, dim=1)
  has_cmd = cmd_speed > _MIN_CMD_SPEED
  # Signed meters traveled along the commanded planar direction.
  progress = (delta_xy * cmd_xy).sum(dim=-1) / cmd_speed.clamp(min=1e-6)

  promote_dist = terrain_generator.size[0] / 4  # 2 m on 8 m tiles; size/2 was too hard early
  move_up = has_cmd & (progress > promote_dist)
  # Fail to cover a quarter of the commanded path length → demote (all columns).
  move_down = has_cmd & (progress < cmd_speed * env.max_episode_length_s * 0.25)
  move_down *= ~move_up

  if env.common_step_counter == 0:
    move_up = torch.zeros_like(move_up)
    move_down = torch.zeros_like(move_down)

  assert terrain.env_origins is not None and terrain.terrain_origins is not None
  levels = terrain.terrain_levels
  levels[env_ids] = levels[env_ids] + move_up.long() - move_down.long()
  hard_row = terrain.max_terrain_level - 1
  levels[env_ids] = torch.clamp(levels[env_ids], min=0, max=hard_row)
  terrain.env_origins[env_ids] = terrain.terrain_origins[
    levels[env_ids], terrain.terrain_types[env_ids]
  ]

  result: dict[str, torch.Tensor] = {
    "mean": torch.mean(levels.float()),
    "max": torch.max(levels.float()),
  }
  sub_names = list(terrain_generator.sub_terrains.keys())
  num_cols = terrain.terrain_origins.shape[1]
  if num_cols == len(sub_names):
    types = terrain.terrain_types
    for i, name in enumerate(sub_names):
      mask = types == i
      if mask.any():
        result[name] = torch.mean(levels[mask].float())
  return result


_INVERTED_STAIRS = "pyramid_stairs_inv"
_HARD_INVERTED_STAIRS_FRACTION = 0.8
_PIN_MASK_ATTR = "_hard_inverted_stairs_mask"


def wrap_terrain_levels(func):
  """Return a curriculum that keeps most inverted stairs on the hardest row.

  The wrapped update still promotes and demotes. Afterwards, 80% of the
  environments on ``pyramid_stairs_inv`` are put back on the top row. The
  same environments stay pinned for the whole run.
  """

  def terrain_levels(env, env_ids, **params):
    result = func(env, env_ids, **params)
    _force_hard_inverted_stairs(env, env_ids)
    _refresh_terrain_level_stats(env, result)
    return result

  return terrain_levels


def _force_hard_inverted_stairs(env, env_ids) -> None:
  """Snap the pinned inverted-stair envs in this reset onto the top row."""
  terrain = env.scene.terrain
  if terrain is None or terrain.cfg.terrain_generator is None:
    return
  if terrain.terrain_origins is None or terrain.max_terrain_level < 1:
    return
  pinned = _pinned_this_reset(terrain, env_ids)
  if not bool(pinned.any()):
    return
  hard_row = terrain.max_terrain_level - 1
  terrain.terrain_levels[pinned] = hard_row
  terrain.env_origins[pinned] = terrain.terrain_origins[
    terrain.terrain_levels[pinned], terrain.terrain_types[pinned]
  ]


def _pinned_this_reset(terrain, env_ids) -> torch.Tensor:
  """Boolean mask of pinned inverted-stair envs included in ``env_ids``."""
  active = torch.zeros_like(_pin_mask(terrain))
  active[env_ids] = True
  return _pin_mask(terrain) & active


def _pin_mask(terrain) -> torch.Tensor:
  """Stable 80% of the inverted-stair column, chosen once."""
  stored = getattr(terrain, _PIN_MASK_ATTR, None)
  if stored is not None:
    return stored
  mask = torch.zeros(
    terrain.terrain_levels.shape[0],
    dtype=torch.bool,
    device=terrain.terrain_levels.device,
  )
  names = list(terrain.cfg.terrain_generator.sub_terrains.keys())
  if _INVERTED_STAIRS in names:
    column = names.index(_INVERTED_STAIRS)
    ids = (terrain.terrain_types == column).nonzero(as_tuple=False).flatten()
    n_pin = int(round(_HARD_INVERTED_STAIRS_FRACTION * ids.numel()))
    if n_pin > 0:
      mask[ids[:n_pin]] = True
  setattr(terrain, _PIN_MASK_ATTR, mask)
  return mask


def _refresh_terrain_level_stats(env, result: dict[str, torch.Tensor]) -> None:
  """Rewrite logged level means after the inverted-stair pin."""
  terrain = env.scene.terrain
  if terrain is None or terrain.terrain_origins is None:
    return
  levels = terrain.terrain_levels.float()
  if "mean" in result:
    result["mean"] = torch.mean(levels)
  if "max" in result:
    result["max"] = torch.max(levels)
  generator = terrain.cfg.terrain_generator
  if generator is None:
    return
  names = list(generator.sub_terrains.keys())
  if terrain.terrain_origins.shape[1] != len(names):
    return
  for index, name in enumerate(names):
    if name not in result:
      continue
    mask = terrain.terrain_types == index
    if mask.any():
      result[name] = torch.mean(levels[mask])


_BUMP_COLUMNS = ("speed_bump_round", "speed_bump_square")
_EASY_COLUMNS = ("flat", "wave")
_FACE_COLUMNS = _BUMP_COLUMNS + ("pyramid_stairs", "pyramid_stairs_inv")
_PHASE_CODE = {"A": 0.0, "B": 1.0, "C": 2.0, "D": 3.0}
_ASSIGNED_TYPES = "_teacher_assigned_types"
_RESTORED_TYPES = "_teacher_column_restored"
_BUMP_CROSSED = "_bump_crossed"
_ON_BUMP = "_on_bump_column"
_BUMP_WORLD_X = "_bump_center_world_x"
_WHEEL_CREST = "_wheel_crest"
_WHEEL_BODY_IDS = "_wheel_body_ids"
# Two crest crossings in a row unlock the wheels. Two misses lock them again.
_CREST_STREAK_TO_UNLOCK = 2
_MISS_STREAK_TO_LOCK = 2
BUMP_PHASE_KNEE_ONLY = 0
BUMP_PHASE_COMBINED = 1
_WHEEL_BODY_NAMES = (
  "fr_wheel1",
  "fr_wheel2",
  "fl_wheel1",
  "fl_wheel2",
  "br_wheel1",
  "br_wheel2",
  "bl_wheel1",
  "bl_wheel2",
)
_IDENTITY_QUAT = (1.0, 0.0, 0.0, 0.0)


def terrain_levels_with_bump_gate(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_SCENE_CFG,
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
  _remember_wheel_crest(env, env_ids, _wheel_crossed_crest(env, env_ids))
  before = terrain.terrain_levels[env_ids].clone()
  old_origins = terrain.env_origins[env_ids].clone()
  old_types = terrain.terrain_types[env_ids].clone()
  terrain_levels_along_spawn(
    env, env_ids, command_name=command_name, asset_cfg=asset_cfg
  )
  _revert_ungated_promotions(
    terrain, env_ids, before, old_origins, old_types, crossed
  )
  return _level_stats(env)


def gate_phase_a_columns(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
) -> dict[str, float]:
  """Keep resets on flat and wave until the column gate opens.

  The assigned column is stashed on the first call. Phase A overwrites the
  live type, which would otherwise throw away stairs and bumps. At iteration
  300 each env is put back on that stashed column once, then left alone so
  the row curriculum can use every column.
  """
  env_ids = _env_ids(env, env_ids)
  terrain = env.scene.terrain
  if terrain is None or terrain.terrain_origins is None:
    return {"unlocked": 0.0}
  _stash_assigned_types(env, terrain)
  iteration = learning_iteration(int(env.common_step_counter))
  if terrain_columns_unlocked(iteration):
    _restore_assigned_types(env, terrain, env_ids)
    return {"unlocked": 1.0}
  _force_easy_columns(terrain, env_ids)
  return {"unlocked": 0.0}


def log_teacher_schedule(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
) -> dict[str, float]:
  """COT weight, phase, column mix, knee speed, crossings, and rollovers.

  Phase is encoded ``A=0``, ``B=1``, ``C=2``, ``D=3``. Column fractions are
  over every environment. Knee speed and bump crossings use the episode
  that just ended.
  """
  env_ids = _env_ids(env, env_ids)
  write_cot_weight(env, env_ids)
  iteration = learning_iteration(int(env.common_step_counter))
  result = {
    "cot_weight": float(cot_weight(iteration)),
    "phase": _PHASE_CODE[schedule_phase(iteration)],
    "bump_crossings": _crossing_rate(env, env_ids),
    "rollover": _rollover_rate(env, env_ids),
  }
  result.update(_column_population(env))
  return result


def write_cot_weight(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None = None,
) -> None:
  """Write the non-negative COT schedule weight onto the reward term."""
  del env_ids
  iteration = learning_iteration(int(env.common_step_counter))
  env.reward_manager.get_term_cfg("cost_of_transport").weight = cot_weight(iteration)


def face_tile_forward(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  asset_cfg: SceneEntityCfg = _DEFAULT_SCENE_CFG,
) -> None:
  """Aim bump and stair spawns along tile +x.

  ``reset_base`` draws yaw from a full turn. Tiles are axis-aligned, so yaw
  0 is the tile +x that meets the bumps and stairs head-on. Flat and wave
  keep the sampled yaw.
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


def update_bump_wheel_phase(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
) -> dict[str, float]:
  """Lock bump-tile wheels until wheels crest a bump, then unlock them.

  ``env.bump_phase`` is ``0`` (knee_only) or ``1`` (combined).
  ``env.wheels_locked`` is true only for a bump column that is still
  knee_only. Flat and other columns keep their wheel commands.
  ``env.bump_height_R`` is that tile's height in wheel radii, else 0.
  Two crest crossings in a row promote. Two misses demote.
  """
  env_ids = _env_ids(env, env_ids)
  _ensure_phase_state(env)
  _update_crest_streaks(env, env_ids)
  _write_bump_flags(env, env_ids)
  return _phase_log(env)


def _ensure_phase_state(env: ManagerBasedRlEnv) -> None:
  """Allocate the phase, lock, height, and streak tensors once."""
  phase = getattr(env, "bump_phase", None)
  if isinstance(phase, torch.Tensor) and phase.shape[0] == env.num_envs:
    return
  zeros = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
  env.bump_phase = zeros
  env.wheels_locked = torch.zeros(
    env.num_envs, dtype=torch.bool, device=env.device
  )
  env.bump_height_R = torch.zeros(env.num_envs, device=env.device)
  env._bump_success_streak = zeros.clone()
  env._bump_miss_streak = zeros.clone()


def _update_crest_streaks(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> None:
  """Count consecutive crest hits and misses on bump episodes."""
  if int(env.common_step_counter) == 0:
    return
  on_bump = getattr(env, _ON_BUMP, None)
  crest = getattr(env, _WHEEL_CREST, None)
  if not isinstance(on_bump, torch.Tensor) or not isinstance(crest, torch.Tensor):
    return
  picked = on_bump[env_ids] > 0
  if not bool(picked.any()):
    return
  ids = env_ids[picked]
  _apply_streak(env, ids, crest[ids] > 0)


def _apply_streak(
  env: ManagerBasedRlEnv,
  ids: torch.Tensor,
  crossed: torch.Tensor,
) -> None:
  """Promote after two crests and demote after two misses."""
  success = env._bump_success_streak
  miss = env._bump_miss_streak
  success[ids] = torch.where(crossed, success[ids] + 1, torch.zeros_like(success[ids]))
  miss[ids] = torch.where(crossed, torch.zeros_like(miss[ids]), miss[ids] + 1)
  phase = env.bump_phase
  before = phase[ids].clone()
  promote = (before == BUMP_PHASE_KNEE_ONLY) & (success[ids] >= _CREST_STREAK_TO_UNLOCK)
  demote = (before == BUMP_PHASE_COMBINED) & (miss[ids] >= _MISS_STREAK_TO_LOCK)
  updated = torch.where(promote, torch.ones_like(before), before)
  updated = torch.where(demote, torch.zeros_like(before), updated)
  phase[ids] = updated
  changed = updated != before
  if not bool(changed.any()):
    return
  success[ids[changed]] = 0
  miss[ids[changed]] = 0


def _write_bump_flags(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> None:
  """Refresh the lock and the height flag from the column this episode uses."""
  on_bump = _column_members(env, env_ids, _BUMP_COLUMNS)
  knee_only = env.bump_phase[env_ids] == BUMP_PHASE_KNEE_ONLY
  env.wheels_locked[env_ids] = on_bump & knee_only
  env.bump_height_R[env_ids] = _height_radii(env, env_ids, on_bump)


def _height_radii(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  on_bump: torch.Tensor,
) -> torch.Tensor:
  """Per-env bump height in wheel radii. Non-bump rows are 0."""
  heights = torch.zeros(env_ids.shape[0], device=env.device)
  terrain = env.scene.terrain
  if terrain is None or terrain.cfg.terrain_generator is None:
    return heights
  if not bool(on_bump.any()):
    return heights
  levels = terrain.terrain_levels[env_ids]
  kinds = terrain.terrain_types[env_ids]
  subs = list(terrain.cfg.terrain_generator.sub_terrains.values())
  for index in on_bump.nonzero(as_tuple=False).flatten().tolist():
    heights[index] = _one_height_r(subs, int(kinds[index]), int(levels[index]))
  return heights


def _one_height_r(subs: list, kind: int, level: int) -> float:
  """Height of one bump tile in wheel radii."""
  radii = getattr(subs[kind], "height_radii", None)
  if radii:
    row = min(max(level, 0), len(radii) - 1)
    return float(radii[row])
  row = min(max(level, 0), 9)
  return bump_height(row) / WHEEL_RADIUS_M


def _phase_log(env: ManagerBasedRlEnv) -> dict[str, float]:
  """Fractions for the lock, each phase, and the mean bump height."""
  phase = env.bump_phase
  knee_only = phase == BUMP_PHASE_KNEE_ONLY
  heights = env.bump_height_R
  on_bump = heights > 0
  mean_height = 0.0
  if bool(on_bump.any()):
    mean_height = float(heights[on_bump].mean())
  return {
    "wheels_locked": float(env.wheels_locked.float().mean()),
    "phase_knee_only": float(knee_only.float().mean()),
    "phase_combined": float((~knee_only).float().mean()),
    "bump_height_R": mean_height,
  }


def _remember_wheel_crest(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  crossed: torch.Tensor,
) -> None:
  """Store whether a wheel reached a crest before the tile is swapped."""
  stored = getattr(env, _WHEEL_CREST, None)
  if not isinstance(stored, torch.Tensor) or stored.shape[0] != env.num_envs:
    stored = torch.zeros(env.num_envs, device=env.device)
    setattr(env, _WHEEL_CREST, stored)
  stored[env_ids] = crossed.float()


def _wheel_crossed_crest(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
) -> torch.Tensor:
  """True when a wheel passes a bump center while still on the strip.

  The lateral check drops a wheel that left through the side border, so
  driving around the bump is not a crest crossing.
  """
  terrain = env.scene.terrain
  crossed = torch.zeros(env_ids.shape[0], dtype=torch.bool, device=env.device)
  if terrain is None or terrain.env_origins is None:
    return crossed
  cache = _bump_center_world_x(env)
  along, lateral, origins = _wheel_track(env, env_ids)
  levels = terrain.terrain_levels[env_ids].detach().cpu().tolist()
  kinds = terrain.terrain_types[env_ids].detach().cpu().tolist()
  heading = _spawn_heading(env, env_ids)
  for index, (level, kind) in enumerate(zip(levels, kinds)):
    centers = cache.get((int(kind), int(level)))
    if centers is None or centers.numel() == 0:
      continue
    crossed[index] = _crest_hit(
      along[index],
      lateral[index],
      centers,
      origins[index, 0],
      heading[index],
      _crest_lateral_limit(terrain, int(kind)),
    )
  return crossed


def _wheel_track(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Along-track and lateral wheel offsets from the tile origin."""
  asset: Entity = env.scene["robot"]
  terrain = env.scene.terrain
  assert terrain is not None and terrain.env_origins is not None
  wheels = asset.data.body_link_pos_w[env_ids][:, _wheel_body_ids(env), :2]
  heading = _spawn_heading(env, env_ids)
  origins = terrain.env_origins[env_ids]
  delta = wheels - origins[:, None, :2]
  cos_h = torch.cos(heading)[:, None]
  sin_h = torch.sin(heading)[:, None]
  along = cos_h * delta[..., 0] + sin_h * delta[..., 1]
  lateral = -sin_h * delta[..., 0] + cos_h * delta[..., 1]
  return along, lateral, origins


def _wheel_body_ids(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Body indices of the eight wheels, cached on the env."""
  cached = getattr(env, _WHEEL_BODY_IDS, None)
  if isinstance(cached, torch.Tensor):
    return cached
  asset: Entity = env.scene["robot"]
  found, names = asset.find_bodies(_WHEEL_BODY_NAMES, preserve_order=True)
  if tuple(names) != _WHEEL_BODY_NAMES:
    raise RuntimeError(f"Wheel bodies resolved to {names}.")
  cached = torch.tensor(found, device=env.device, dtype=torch.long)
  setattr(env, _WHEEL_BODY_IDS, cached)
  return cached


def _crest_hit(
  along: torch.Tensor,
  lateral: torch.Tensor,
  centers: torch.Tensor,
  origin_x: torch.Tensor,
  heading: torch.Tensor,
  lateral_limit: float,
) -> bool:
  """True when any on-strip wheel is past a recorded center."""
  on_strip = lateral.abs() <= lateral_limit
  center_along = torch.cos(heading) * (centers - origin_x)
  passed = along.unsqueeze(-1) > center_along.unsqueeze(0)
  return bool((passed & on_strip.unsqueeze(-1)).any())


def _crest_lateral_limit(terrain, kind: int) -> float:
  """Half-width of the bump strip inside the tile border, in meters."""
  generator = terrain.cfg.terrain_generator
  sub = list(generator.sub_terrains.values())[kind]
  border = float(getattr(sub, "border_width", 0.0))
  return max(0.5 * float(generator.size[1]) - border, 0.0)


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


def _restore_assigned_types(env, terrain, env_ids: torch.Tensor) -> None:
  """Return each env to its stashed column the first time the gate is open."""
  assigned = getattr(env, _ASSIGNED_TYPES, None)
  if not isinstance(assigned, torch.Tensor):
    return
  restored = getattr(env, _RESTORED_TYPES, None)
  if not isinstance(restored, torch.Tensor) or restored.shape[0] != env.num_envs:
    restored = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    setattr(env, _RESTORED_TYPES, restored)
  pending = ~restored[env_ids]
  if not bool(pending.any()):
    return
  ids = env_ids[pending]
  terrain.terrain_types[ids] = assigned[ids]
  levels = terrain.terrain_levels[ids]
  terrain.env_origins[ids] = terrain.terrain_origins[levels, terrain.terrain_types[ids]]
  restored[ids] = True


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
