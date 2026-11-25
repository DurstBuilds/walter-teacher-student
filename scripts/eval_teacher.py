"""Roll a privileged-teacher checkpoint on flat ground and speed bumps.

Prints flat tracking error, bump crossing rate, mean absolute knee speed on
flat versus bumps, and the rollover fraction. Does not train a student.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

from mjlab.envs import ManagerBasedRlEnv

from walter_rl.panel.overlay import install_checkpoint_policy
from walter_rl.rl.ppo import privileged_teacher_ppo_runner_cfg
from walter_rl.rl.vecenv import RslRlVecEnvWrapper
from walter_rl.tasks.velocity.mdp.curriculums import envs_past_bump
from walter_rl.tasks.velocity.config.walter_fs.env_cfgs import (
  walter_fs_privileged_teacher_env_cfg,
)

_FLAT = "flat"
_BUMP = "speed_bump_round"
_BUMP_ROWS = (6, 9)
_KNEE_JOINTS = (r".*_knee",)


def main() -> None:
  """Load the checkpoint and print the four teacher signals."""
  args = _parse_args()
  checkpoint = Path(args.checkpoint)
  if not checkpoint.is_file():
    raise SystemExit(f"Checkpoint not found: {checkpoint}")
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  env, wrapped, policy = _load(checkpoint, args.num_envs, device)
  try:
    report = _roll(env, wrapped, policy, args.episodes)
  finally:
    env.close()
  _print_report(report)


def _load(checkpoint: Path, num_envs: int, device: str):
  """Build the play grid, pin a few tiles, and load the actor."""
  cfg = walter_fs_privileged_teacher_env_cfg(play=True)
  cfg.episode_length_s = 20.0
  cfg.events.pop("randomize_terrain", None)
  cfg.scene.num_envs = num_envs
  agent_cfg = privileged_teacher_ppo_runner_cfg(
    max_iterations=1,
    experiment_name="walter_fs_play",
  )
  install_checkpoint_policy(cfg, agent_cfg, checkpoint)
  env = ManagerBasedRlEnv(cfg, device=device)
  _pin_tiles(env)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg["clip_actions"])
  runner = OnPolicyRunner(wrapped, agent_cfg, log_dir=None, device=device)
  runner.load(str(checkpoint))
  policy = runner.get_inference_policy(device=device)
  return env, wrapped, policy


def _pin_tiles(env: ManagerBasedRlEnv) -> None:
  """Put some envs on flat row 0 and the rest on bump rows 6 and 9."""
  terrain = env.scene.terrain
  assert terrain is not None and terrain.terrain_origins is not None
  names = list(terrain.cfg.terrain_generator.sub_terrains)
  flat = names.index(_FLAT)
  bump = names.index(_BUMP)
  count = env.num_envs
  n_flat = max(1, count // 3)
  n_row6 = max(1, (count - n_flat) // 2)
  types = torch.full((count,), bump, dtype=torch.long, device=env.device)
  levels = torch.full((count,), _BUMP_ROWS[1], dtype=torch.long, device=env.device)
  types[:n_flat] = flat
  levels[:n_flat] = 0
  types[n_flat : n_flat + n_row6] = bump
  levels[n_flat : n_flat + n_row6] = _BUMP_ROWS[0]
  terrain.terrain_types[:] = types
  terrain.terrain_levels[:] = levels
  terrain.env_origins[:] = terrain.terrain_origins[levels, types]


def _roll(env, wrapped, policy, episodes: int) -> dict[str, float]:
  """Step until ``episodes`` have finished and accumulate the four signals."""
  names = _column_names(env)
  columns = env.scene.terrain.terrain_types.clone()
  ever = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  stats = {name: _blank() for name in names}
  completed = 0
  safety = episodes * int(env.max_episode_length)
  obs = wrapped.get_observations()
  for _step in range(max(safety, 1)):
    if completed >= episodes:
      break
    ever |= envs_past_bump(env)
    _accumulate_step(env, columns, names, stats)
    with torch.no_grad():
      action = policy(obs)
    obs, _reward, dones, _extras = wrapped.step(action)
    done = dones.reshape(env.num_envs).bool()
    if not bool(done.any()):
      continue
    fell = _done_flag(env, "fell_over")
    torso = _done_flag(env, "torso_contact")
    rollover = done & (fell | torso)
    for index in done.nonzero(as_tuple=False).flatten().tolist():
      bucket = stats[names[int(columns[index])]]
      bucket["episodes"] += 1
      bucket["crossings"] += int(ever[index])
      bucket["rollovers"] += int(rollover[index])
    ever[done] = False
    completed += int(done.sum())
  return _summarize(stats)


def _accumulate_step(env, columns, names, stats) -> None:
  """Add this step's tracking error and knee speed into the column buckets."""
  robot = env.scene["robot"]
  command = env.command_manager.get_command("twist")
  error = (robot.data.root_link_lin_vel_b[:, 0] - command[:, 0]).abs()
  knee = _knee_speed(env, robot)
  for index, name in enumerate(names):
    mask = columns == index
    if not bool(mask.any()):
      continue
    bucket = stats[name]
    bucket["track_sum"] += float(error[mask].sum())
    bucket["knee_sum"] += float(knee[mask].sum())
    bucket["steps"] += int(mask.sum())


def _knee_speed(env, robot) -> torch.Tensor:
  """Mean absolute knee velocity for each environment."""
  joint_ids = getattr(env, "_eval_knee_ids", None)
  if joint_ids is None:
    joint_ids, _names = robot.find_joints(_KNEE_JOINTS, preserve_order=True)
    env._eval_knee_ids = joint_ids
  return robot.data.joint_vel[:, joint_ids].abs().mean(dim=-1)


def _summarize(stats: dict[str, dict[str, float]]) -> dict[str, float]:
  """Collapse column buckets into the four printed signals."""
  flat = stats.get(_FLAT, _blank())
  bump_names = [name for name in stats if name.startswith("speed_bump")]
  bump_steps = sum(stats[name]["steps"] for name in bump_names)
  bump_knee = sum(stats[name]["knee_sum"] for name in bump_names)
  bump_episodes = sum(stats[name]["episodes"] for name in bump_names)
  bump_cross = sum(stats[name]["crossings"] for name in bump_names)
  episodes = sum(bucket["episodes"] for bucket in stats.values())
  rollovers = sum(bucket["rollovers"] for bucket in stats.values())
  report = {
    "flat_tracking_error": _ratio(flat["track_sum"], flat["steps"]),
    "bump_crossing_rate": _ratio(bump_cross, bump_episodes),
    "knee_flat": _ratio(flat["knee_sum"], flat["steps"]),
    "knee_bump": _ratio(bump_knee, bump_steps),
    "rollover_fraction": _ratio(rollovers, episodes),
  }
  for name, bucket in stats.items():
    report[f"{name}_tracking"] = _ratio(bucket["track_sum"], bucket["steps"])
    report[f"{name}_knee"] = _ratio(bucket["knee_sum"], bucket["steps"])
    report[f"{name}_crossing"] = _ratio(bucket["crossings"], bucket["episodes"])
    report[f"{name}_rollover"] = _ratio(bucket["rollovers"], bucket["episodes"])
  return report


def _print_report(report: dict[str, float]) -> None:
  """Print the four headline numbers, then the per-column breakdown."""
  print(f"flat tracking error (mean |v_x - cmd|): {report['flat_tracking_error']:.4f}")
  print(f"bump crossing rate: {report['bump_crossing_rate']:.4f}")
  print(
    "mean |knee vel| flat: "
    f"{report['knee_flat']:.4f} bumps: {report['knee_bump']:.4f}"
  )
  print(f"rollover fraction: {report['rollover_fraction']:.4f}")
  print("by column:")
  names = sorted({key.rsplit("_", 1)[0] for key in report if key.endswith("_tracking")})
  for name in names:
    print(
      f"  {name}: tracking {report[f'{name}_tracking']:.4f}"
      f" knee {report[f'{name}_knee']:.4f}"
      f" crossing {report[f'{name}_crossing']:.4f}"
      f" rollover {report[f'{name}_rollover']:.4f}"
    )


def _column_names(env) -> list[str]:
  """Sub-terrain names in column order."""
  return list(env.scene.terrain.cfg.terrain_generator.sub_terrains)


def _done_flag(env, name: str) -> torch.Tensor:
  """Termination bit, or false when the term is not installed."""
  if name not in env.termination_manager.active_terms:
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  return env.termination_manager.get_term(name)


def _blank() -> dict[str, float]:
  """Zeroed accumulators for one column."""
  return {
    "track_sum": 0.0,
    "knee_sum": 0.0,
    "steps": 0.0,
    "episodes": 0.0,
    "crossings": 0.0,
    "rollovers": 0.0,
  }


def _ratio(total: float, count: float) -> float:
  """``total / count``, or 0 when nothing was sampled."""
  if count <= 0.0:
    return 0.0
  return total / count


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", required=True)
  parser.add_argument("--episodes", type=int, default=4)
  parser.add_argument("--num-envs", type=int, default=16)
  return parser.parse_args()


if __name__ == "__main__":
  main()
