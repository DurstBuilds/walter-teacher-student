"""Record a course clip of a trained checkpoint.

The clip is at most 15 seconds. It is written under ``eval_vids`` in the
checkpoint's log folder.

  python scripts/eval_course.py --checkpoint logs/rsl_rl/.../model_500.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mediapy as media
import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.viewer.viewer_config import ViewerConfig

from walter_rl.panel.overlay import install_checkpoint_policy
from walter_rl.rl.checkpoint_kind import is_privileged_teacher_checkpoint
from walter_rl.rl.checkpoint_policy import CheckpointPolicy
from walter_rl.rl.ppo import privileged_teacher_ppo_runner_cfg
from walter_rl.rl.vecenv import RslRlVecEnvWrapper
from walter_rl.tasks.velocity.config.walter_fs.env_cfgs import (
  walter_fs_privileged_teacher_env_cfg,
)

_MAX_CLIP_S = 15.0
_VIDEO_WIDTH = 640
_VIDEO_HEIGHT = 480
# Course play mode sits at 6 m. Three quarters of that is a 25% zoom in.
_CAMERA_DISTANCE_M = 4.5


def main() -> None:
  """Record one course clip and print the mp4 path."""
  args = _parse_args()
  path = record_course_video(
    Path(args.checkpoint),
    device=_resolve_device(args.device),
    seconds=args.seconds,
    output_dir=args.output,
  )
  print(f"[INFO] Wrote {path}")


def record_course_video(
  checkpoint: Path,
  *,
  device: str,
  seconds: float = _MAX_CLIP_S,
  output_dir: Path | None = None,
) -> Path:
  """Roll ``checkpoint`` on the course and write an mp4 of at most 15 seconds."""
  checkpoint = _require_checkpoint(checkpoint)
  seconds = _clip_seconds(seconds)
  env, policy, runner = _open_course(checkpoint, device)
  try:
    frames = _roll_clip(env, policy, seconds)
    output = _video_path(checkpoint, output_dir)
    _write_video(output, frames, fps=round(1.0 / env.step_dt))
  finally:
    env.close()
    del runner
  return output


def _open_course(
  checkpoint: Path,
  device: str,
) -> tuple[ManagerBasedRlEnv, CheckpointPolicy, OnPolicyRunner]:
  """Build a one-env course scene and load the checkpoint onto it."""
  if not is_privileged_teacher_checkpoint(checkpoint):
    raise SystemExit(
      "Course eval loads a walter_fs_privileged_teacher checkpoint. "
      f"Got {checkpoint}."
    )
  env, wrapped, agent_cfg = _privileged_course(checkpoint, device)
  return _load_policy(env, wrapped, agent_cfg, checkpoint, device)


def _privileged_course(
  checkpoint: Path,
  device: str,
) -> tuple[ManagerBasedRlEnv, RslRlVecEnvWrapper, dict]:
  """Privileged 11-D teacher on the course."""
  cfg = walter_fs_privileged_teacher_env_cfg(play=True, task="course")
  _prepare_clip(cfg)
  agent_cfg = privileged_teacher_ppo_runner_cfg(
    max_iterations=1,
    experiment_name="walter_fs_eval_course",
  )
  install_checkpoint_policy(cfg, agent_cfg, checkpoint)
  env = ManagerBasedRlEnv(cfg, device=device, render_mode="rgb_array")
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg["clip_actions"])
  return env, wrapped, agent_cfg


def _load_policy(
  env: ManagerBasedRlEnv,
  wrapped: RslRlVecEnvWrapper,
  agent_cfg: dict,
  checkpoint: Path,
  device: str,
) -> tuple[ManagerBasedRlEnv, CheckpointPolicy, OnPolicyRunner]:
  """Load the actor. The runner stays referenced so it is not closed early."""
  runner = OnPolicyRunner(wrapped, agent_cfg, log_dir=None, device=device)
  runner.load(str(checkpoint), map_location=device)
  model = runner.get_inference_policy(device=device)
  return env, CheckpointPolicy(model), runner


def _prepare_clip(cfg: ManagerBasedRlEnvCfg) -> None:
  """One env, no mid-clip reset, camera following the torso.

  Debug drawings (the cyan scan and command arrows) stay out of the clip.
  Shadows stay off: MuJoCo's shadow map paints a striped triangle on the
  floor and scratch lines across the wave when the course is larger than
  the shadow frustum.
  """
  cfg.scene.num_envs = 1
  cfg.terminations.clear()
  _hide_debug_drawings(cfg)
  cfg.viewer.origin_type = ViewerConfig.OriginType.ASSET_BODY
  cfg.viewer.entity_name = "robot"
  cfg.viewer.body_name = "back_torso"
  cfg.viewer.distance = _CAMERA_DISTANCE_M
  cfg.viewer.enable_shadows = False
  cfg.viewer.width = _VIDEO_WIDTH
  cfg.viewer.height = _VIDEO_HEIGHT


def _hide_debug_drawings(cfg: ManagerBasedRlEnvCfg) -> None:
  """Turn off scan dots and command arrows for the recording."""
  for sensor in cfg.scene.sensors or ():
    if hasattr(sensor, "debug_vis"):
      sensor.debug_vis = False
  for command in cfg.commands.values():
    command.debug_vis = False


def _roll_clip(
  env: ManagerBasedRlEnv,
  policy: CheckpointPolicy,
  seconds: float,
) -> list[np.ndarray]:
  """Step until ``seconds`` of control time and keep one frame per step."""
  steps = max(1, int(seconds / env.step_dt))
  obs, _ = env.reset()
  frames: list[np.ndarray] = []
  for _ in range(steps):
    action = policy(obs).detach().clone()
    obs, *_rest = env.step(action)
    frames.append(_copy_frame(env.render()))
  return frames


def _copy_frame(frame: np.ndarray | None) -> np.ndarray:
  """Copy one RGB frame so the renderer can reuse its buffer."""
  if frame is None:
    raise SystemExit("Offscreen renderer returned no frame.")
  image = np.asarray(frame)
  if image.dtype != np.uint8:
    image = np.clip(image, 0, 255).astype(np.uint8)
  return np.array(image, copy=True)


def _write_video(path: Path, frames: list[np.ndarray], fps: float) -> None:
  """Write the offscreen frames to an mp4."""
  if not frames:
    raise SystemExit("No frames to write.")
  path.parent.mkdir(parents=True, exist_ok=True)
  media.write_video(str(path), frames, fps=fps)


def _video_path(checkpoint: Path, output_dir: Path | None) -> Path:
  """``<log folder>/eval_vids/<checkpoint stem>.mp4`` unless a folder is given."""
  folder = checkpoint.parent / "eval_vids" if output_dir is None else output_dir
  return folder / f"{checkpoint.stem}.mp4"


def _require_checkpoint(checkpoint: Path) -> Path:
  """Return the checkpoint path, or exit when the file is missing."""
  if not checkpoint.is_file():
    raise SystemExit(f"Checkpoint not found: {checkpoint}")
  return checkpoint


def _clip_seconds(seconds: float) -> float:
  """Keep the clip inside (0, 15] seconds."""
  if seconds <= 0:
    raise SystemExit("--seconds must be positive.")
  if seconds > _MAX_CLIP_S:
    print(f"[INFO] Clamping the clip from {seconds:.1f}s to {_MAX_CLIP_S:.0f}s.")
    return _MAX_CLIP_S
  return seconds


def _resolve_device(device: str | None) -> str:
  """Use the requested device, or the GPU when one is present."""
  if device is not None:
    return device
  return "cuda:0" if torch.cuda.is_available() else "cpu"


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument(
    "--output",
    type=Path,
    default=None,
    help="Folder for the mp4. Default is eval_vids next to the checkpoint.",
  )
  parser.add_argument(
    "--seconds",
    type=float,
    default=_MAX_CLIP_S,
    help=(
      f"Clip length in seconds. Values above {_MAX_CLIP_S:.0f} "
      f"are clamped to {_MAX_CLIP_S:.0f}."
    ),
  )
  parser.add_argument(
    "--device",
    default=None,
    help="Torch device, for example cuda:0 or cpu. Default follows the GPU.",
  )
  return parser.parse_args()


if __name__ == "__main__":
  main()
