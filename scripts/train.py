"""Train a WaLTER FS velocity policy with PPO.

Training runs the privileged 16-D PPO teacher (``--teacher``). That flag
ignores ``--task``.

Examples:
  python scripts/train.py --teacher --num-envs 8 --max-iterations 2
  python scripts/train.py --teacher --num-envs 4096 --max-iterations 500
  python scripts/train.py --resume logs/rsl_rl/.../model_500.pt --max-iterations 500

New runs write under ``logs/rsl_rl``. Pass ``--log-root`` to put them
somewhere else. Checkpoints load through ``--resume`` with an explicit path.

``--resume`` loads the weights, optimizer, and iteration counter.
``--max-iterations`` is how many additional updates to run. The new
checkpoints go in a fresh timestamp directory under the log root.

``--task`` matches playback: ``flat``, ``rough``, ``rough-test``, and
``stairs``. The default is ``flat``. Scalars are written as TensorBoard
events in the run log directory. View them with
``uv run tensorboard --logdir logs/rsl_rl``.

Every 500 iterations, ``scripts/eval_course.py`` records a course clip of
at most 15 seconds into ``eval_vids`` inside that run's log folder. Training
stays paused through that clip and resumes only after the GPU is free.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

from mjlab.envs import ManagerBasedRlEnv

from walter_rl.rl.ppo import privileged_teacher_ppo_runner_cfg
from walter_rl.rl.vecenv import RslRlVecEnvWrapper
from walter_rl.tasks.velocity.config.walter_fs.env_cfgs import (
  _TRAIN_ANG_VEL_Z,
  _TRAIN_LIN_VEL_X,
  apply_checkpoint_height_scan,
  walter_fs_privileged_teacher_env_cfg,
)
_COURSE_VIDEO_EVERY = 500
_GPU_READY_TIMEOUT_S = 180.0
_GPU_POLL_S = 0.25
_GPU_FREE_SLACK_BYTES = 256 * 1024 * 1024

_DEFAULT_LOG_ROOT = Path("logs/rsl_rl")
_TASKS = ("flat", "rough", "rough-test", "stairs")


def main() -> None:
  """Build the selected scene and run PPO."""
  args = _parse_args()
  resume = _resume_checkpoint(args.resume)
  device = _resolve_device(args.device)
  if not args.teacher:
    raise SystemExit(
      "Training requires --teacher (privileged 16-D PPO). "
      "State-machine configs were removed from env_cfgs.py."
    )
  if args.teacher_only_reward:
    raise SystemExit(
      "--teacher-only-reward does not apply to the privileged teacher."
    )
  cfg = walter_fs_privileged_teacher_env_cfg(play=False)
  if resume is not None:
    apply_checkpoint_height_scan(cfg, resume)
  cfg.scene.num_envs = args.num_envs
  cfg.seed = 42
  _apply_command_ranges(cfg, args)
  env = ManagerBasedRlEnv(cfg, device=device)
  _learn(
    env,
    args.max_iterations,
    _experiment_name(),
    device,
    resume,
    args.log_root,
    clip_actions=None,
    kind="privileged",
  )


def _learn(
  env: ManagerBasedRlEnv,
  max_iterations: int,
  experiment_name: str,
  device: str,
  resume: Path | None,
  log_root: Path,
  clip_actions: float | None,
  *,
  kind: str,
) -> Path:
  """Run PPO and return the directory that holds the checkpoints."""
  agent_cfg = privileged_teacher_ppo_runner_cfg(
    max_iterations=max_iterations,
    experiment_name=experiment_name,
    clip_actions=clip_actions,
  )
  log_dir = log_root / experiment_name / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  log_dir.mkdir(parents=True, exist_ok=True)
  wrapper_cls = RslRlVecEnvWrapper
  wrapped = wrapper_cls(env, clip_actions=agent_cfg["clip_actions"])
  runner = OnPolicyRunner(wrapped, agent_cfg, log_dir=str(log_dir), device=device)
  _load_resume(runner, resume)
  if kind == "privileged" and resume is not None:
    _sync_teacher_schedule(env, runner.current_learning_iteration)
  _attach_course_videos(runner, device)
  print(f"[INFO] Training on {device}. Logs: {log_dir}")
  runner.learn(num_learning_iterations=max_iterations, init_at_random_ep_len=True)
  env.close()
  return log_dir


def _attach_course_videos(runner: OnPolicyRunner, device: str) -> None:
  """Record a course clip whenever a saved iteration is a multiple of 500."""
  original = runner.save
  recorded: set[int] = set()

  def save(path: str, infos: dict | None = None) -> None:
    original(path, infos)
    iteration = int(runner.current_learning_iteration)
    if iteration % _COURSE_VIDEO_EVERY != 0 or iteration in recorded:
      return
    recorded.add(iteration)
    _run_course_video(Path(path), device)

  runner.save = save


def _run_course_video(checkpoint: Path, device: str) -> None:
  """Pause on a course clip, then resume once that device is free again.

  The learning loop is inside this call for the whole clip. The next update
  does not start until the recorder exits and the GPU has its free memory
  back. A failed clip does not stop training.
  """
  script = Path(__file__).resolve().parent / "eval_course.py"
  print(
    f"[INFO] Pausing training to record {checkpoint.name}. "
    "The next update waits until the GPU is free."
  )
  _trim_gpu_cache(device)
  free_before = _gpu_free_bytes(device)
  completed = subprocess.run(
    [
      sys.executable,
      str(script),
      "--checkpoint",
      str(checkpoint),
      "--device",
      device,
    ],
    check=False,
  )
  if completed.returncode != 0:
    print(
      f"[WARN] Course video failed for {checkpoint.name} "
      f"(exit {completed.returncode}). Waiting for the GPU before the next update."
    )
  _wait_until_gpu_ready(device, free_before)
  print(f"[INFO] Resuming training on {device}.")


def _trim_gpu_cache(device: str) -> None:
  """Return unused GPU pools to the driver before the clip allocates.

  Warp keeps a memory pool above the live training batch. Releasing that
  reserve for one synchronize gives the one-env clip room, then the previous
  threshold is restored so later updates keep the pool.
  """
  if not _uses_cuda(device):
    return
  torch.cuda.synchronize(device)
  torch.cuda.empty_cache()
  try:
    _release_warp_pool(device)
  except (RuntimeError, ValueError) as error:
    print(f"[WARN] Could not trim the GPU pool ({error}).")


def _release_warp_pool(device: str) -> None:
  """Give unused Warp pool memory back to the driver for one synchronize."""
  import warp as wp

  previous = wp.get_mempool_release_threshold(device)
  wp.set_mempool_release_threshold(device, 0)
  try:
    wp.synchronize_device(device)
  finally:
    wp.set_mempool_release_threshold(device, previous)


def _wait_until_gpu_ready(device: str, free_before: int | None) -> None:
  """Block until free GPU memory is back to the pre-clip level."""
  if free_before is None:
    return
  torch.cuda.synchronize(device)
  deadline = time.monotonic() + _GPU_READY_TIMEOUT_S
  while time.monotonic() < deadline:
    torch.cuda.empty_cache()
    free, _total = torch.cuda.mem_get_info(device)
    if free + _GPU_FREE_SLACK_BYTES >= free_before:
      torch.cuda.synchronize(device)
      return
    time.sleep(_GPU_POLL_S)
  print("[WARN] Timed out waiting for the GPU to free. Resuming training.")


def _gpu_free_bytes(device: str) -> int | None:
  """Return free bytes on a CUDA device, or None when training is on CPU."""
  if not _uses_cuda(device):
    return None
  free, _total = torch.cuda.mem_get_info(device)
  return int(free)


def _uses_cuda(device: str) -> bool:
  """True when this run's device is a CUDA device PyTorch can see."""
  return device.startswith("cuda") and torch.cuda.is_available()


def _sync_teacher_schedule(env: ManagerBasedRlEnv, iteration: int) -> None:
  """Line the COT weight and column gate up with a resumed PPO iteration.

  A new environment starts its step counter at zero. The schedule reads that
  counter, so a resumed run would otherwise drop back to phase A.
  """
  from walter_rl.tasks.velocity.mdp.curriculums import (
    gate_phase_a_columns,
    write_cot_weight,
  )
  from walter_rl.tasks.velocity.mdp.teacher_schedule import STEPS_PER_ITER

  env.common_step_counter = iteration * STEPS_PER_ITER
  write_cot_weight(env)
  ids = torch.arange(env.num_envs, device=env.device)
  gate_phase_a_columns(env, ids)


def _resume_checkpoint(path: str | None) -> Path | None:
  """Return a checkpoint file, or None when training starts fresh."""
  if path is None:
    return None
  checkpoint = Path(path)
  if not checkpoint.is_file():
    raise SystemExit(f"Checkpoint not found: {checkpoint}")
  return checkpoint


def _load_resume(runner: OnPolicyRunner, resume: Path | None) -> None:
  """Restore weights, optimizer, and the iteration counter."""
  if resume is None:
    return
  runner.load(str(resume))
  iteration = runner.current_learning_iteration
  print(f"[INFO] Resumed from {resume} at iteration {iteration}.")


def _apply_command_ranges(cfg, args: argparse.Namespace) -> None:
  """Replace the forward and yaw bounds. Sampling bias is unchanged."""
  if args.lin_vel_x_min > args.lin_vel_x_max:
    raise SystemExit("Forward speed minimum must not exceed the maximum.")
  if args.ang_vel_z_min > args.ang_vel_z_max:
    raise SystemExit("Yaw rate minimum must not exceed the maximum.")
  twist = cfg.commands["twist"]
  twist.ranges.lin_vel_x = (args.lin_vel_x_min, args.lin_vel_x_max)
  twist.ranges.ang_vel_z = (args.ang_vel_z_min, args.ang_vel_z_max)


def _experiment_name() -> str:
  """Return the log folder for privileged teacher training."""
  return "walter_fs_privileged_teacher"


def _resolve_device(requested: str | None) -> str:
  """Use CUDA when it is available and the caller did not force CPU."""
  if requested is not None:
    return requested
  return "cuda:0" if torch.cuda.is_available() else "cpu"


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--num-envs", type=int, default=8)
  parser.add_argument("--max-iterations", type=int, default=2)
  parser.add_argument(
    "--task",
    choices=_TASKS,
    default="flat",
    help="Scene. Same choices as playback: flat, rough, rough-test, stairs.",
  )
  parser.add_argument(
    "--teacher",
    action="store_true",
    help=(
      "Train the privileged 16-D PPO teacher (required). Ignores --task."
    ),
  )
  parser.add_argument(
    "--teacher-only-reward",
    action="store_true",
    help=(
      "Unused; only applied to the removed state-machine trainer."
    ),
  )
  parser.add_argument("--lin-vel-x-min", type=float, default=_TRAIN_LIN_VEL_X[0])
  parser.add_argument("--lin-vel-x-max", type=float, default=_TRAIN_LIN_VEL_X[1])
  parser.add_argument("--ang-vel-z-min", type=float, default=_TRAIN_ANG_VEL_Z[0])
  parser.add_argument("--ang-vel-z-max", type=float, default=_TRAIN_ANG_VEL_Z[1])
  parser.add_argument(
    "--device",
    default=None,
    help="Torch device, for example cuda:0 or cpu. Default follows the GPU.",
  )
  parser.add_argument(
    "--log-root",
    type=Path,
    default=_DEFAULT_LOG_ROOT,
    help=(
      "Directory for new PPO logs. Defaults to logs/rsl_rl."
    ),
  )
  parser.add_argument(
    "--resume",
    default=None,
    help=(
      "Checkpoint to continue from, including an older logs/rsl_rl file. "
      "--max-iterations counts additional updates. Logs go to a new "
      "timestamp directory under --log-root."
    ),
  )
  return parser.parse_args()


if __name__ == "__main__":
  main()
