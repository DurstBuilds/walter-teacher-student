"""Play a privileged-teacher checkpoint.

Examples:
  python scripts/play.py \\
    --checkpoint logs/rsl_rl/walter_fs_privileged_teacher/.../model_3000.pt
  python scripts/play.py --task flat \\
    --checkpoint logs/rsl_rl/walter_fs_privileged_teacher/.../model_3000.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

from mjlab.envs import ManagerBasedRlEnv
from mjlab.viewer import NativeMujocoViewer

from walter_rl.panel.overlay import (
  OverlayError,
  apply_playback_commands,
  apply_playback_rewards,
  apply_playback_terrain,
  install_checkpoint_policy,
  read_active,
)
from walter_rl.panel.paths import repo_root
from walter_rl.rl.checkpoint_kind import is_privileged_teacher_checkpoint
from walter_rl.rl.checkpoint_policy import CheckpointPolicy
from walter_rl.rl.ppo import privileged_teacher_ppo_runner_cfg
from walter_rl.rl.vecenv import RslRlVecEnvWrapper
from walter_rl.tasks.velocity.config.walter_fs.env_cfgs import (
  walter_fs_privileged_teacher_env_cfg,
)
from walter_rl.viewer import WalterViserPlayViewer

_TASKS = ("flat", "rough", "rough-test", "stairs", "teacher", "course")


def main() -> None:
  """Open the viewer on a privileged-teacher checkpoint."""
  args = _parse_args()
  env, policy = _checkpoint_policy(args)
  viewer = WalterViserPlayViewer if args.viewer == "viser" else NativeMujocoViewer
  try:
    viewer(env, policy).run()
  finally:
    env.close()


def _checkpoint_policy(
  args: argparse.Namespace,
) -> tuple[ManagerBasedRlEnv, CheckpointPolicy]:
  """Load the actor onto the scene selected by ``--task``."""
  checkpoint = Path(args.checkpoint)
  if not checkpoint.is_file():
    raise SystemExit(f"Checkpoint not found: {checkpoint}")
  if not is_privileged_teacher_checkpoint(checkpoint):
    raise SystemExit(
      "Play loads a walter_fs_privileged_teacher checkpoint. "
      f"Got {checkpoint}."
    )
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  task = args.task if args.task is not None else "teacher"
  cfg = walter_fs_privileged_teacher_env_cfg(play=True, task=task)
  cfg.scene.num_envs = args.num_envs
  agent_cfg = privileged_teacher_ppo_runner_cfg(
    max_iterations=1,
    experiment_name="walter_fs_play",
  )
  install_checkpoint_policy(cfg, agent_cfg, checkpoint)
  overlay, warning = read_active(repo_root())
  if warning:
    print(warning, flush=True)
  try:
    apply_playback_terrain(cfg, overlay)
    apply_playback_rewards(cfg, overlay)
    apply_playback_commands(cfg, overlay)
  except OverlayError as exc:
    raise SystemExit(str(exc)) from exc
  env = ManagerBasedRlEnv(cfg, device=device)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg["clip_actions"])
  runner = OnPolicyRunner(wrapped, agent_cfg, log_dir=None, device=device)
  runner.load(str(checkpoint))
  model = runner.get_inference_policy(device=device)
  return env, CheckpointPolicy(model, env)


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=str, required=True)
  parser.add_argument(
    "--task",
    choices=_TASKS,
    default=None,
    help="Scene. Omitted, the checkpoint plays on the teacher speed-bump grid.",
  )
  parser.add_argument("--num-envs", type=int, default=1)
  parser.add_argument("--viewer", choices=("viser", "native"), default="viser")
  return parser.parse_args()


if __name__ == "__main__":
  main()
