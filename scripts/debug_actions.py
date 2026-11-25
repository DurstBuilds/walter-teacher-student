"""Drive WaLTER's policy actions by hand on flat ground.

Opens the Viser viewer with one robot and an Actions folder. Each slider
is one raw action the privileged teacher would output. Hip stiffness,
hip damping, knee velocity gain, action scales, the control rate, and the
reward weights come from the armed panel overlay. Command delay and reset
randomization stay off
so the step response is the servo.

Examples:
  python scripts/debug_actions.py
"""

from __future__ import annotations

import torch

from mjlab.envs import ManagerBasedRlEnv

from walter_rl.panel.overlay import (
  OverlayError,
  apply_debug_servos,
  apply_playback_rewards,
  read_active,
)
from walter_rl.panel.paths import repo_root
from walter_rl.tasks.velocity.config.walter_fs.env_cfgs import (
  walter_fs_privileged_teacher_env_cfg,
)
from walter_rl.viewer.manual_actions import ManualActionViewer, manual_action_policy

_DRAW_EVENTS = (
  "wheel_friction",
  "torso_mass",
  "motor_effort",
  "base_com",
  "encoder_bias",
  "push_robot",
)
_POSE_AXES = ("x", "y", "z", "roll", "pitch", "yaw")


def main() -> None:
  """Spawn one robot on flat ground and open the action sliders."""
  env = _build_env()
  policy = manual_action_policy(env)
  try:
    ManualActionViewer(env, policy).run()
  finally:
    env.close()


def _build_env() -> ManagerBasedRlEnv:
  """Teacher plant on a plane, with the armed gains and a fixed spawn."""
  overlay, warning = read_active(repo_root())
  if warning:
    print(warning, flush=True)
  cfg = walter_fs_privileged_teacher_env_cfg(play=True, task="flat")
  cfg.scene.num_envs = 1
  cfg.seed = 0
  try:
    apply_debug_servos(cfg, overlay)
    apply_playback_rewards(cfg, overlay)
  except OverlayError as exc:
    raise SystemExit(str(exc)) from exc
  _quiet_resets(cfg)
  _report_plant(cfg)
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  return ManagerBasedRlEnv(cfg, device=device)


def _quiet_resets(cfg) -> None:
  """Drop reset draws and spawn at the nominal pose, facing +x."""
  for name in _DRAW_EVENTS:
    cfg.events.pop(name, None)
  pose = cfg.events["reset_base"].params["pose_range"]
  for axis in _POSE_AXES:
    pose[axis] = (0.0, 0.0)


def _report_plant(cfg) -> None:
  """Print the gains the sliders are about to exercise."""
  hip = _servo(cfg, "hip")
  knee = _servo(cfg, "knee")
  wheel = _servo(cfg, "axle")
  print(
    "Flat ground, command delay off. "
    f"Hip KP {hip[0]:g} N·m/rad, KD {hip[1]:g} N·m·s/rad. "
    f"Knee KP {knee[0]:g} N·m/rad, KD {knee[1]:g} N·m·s/rad. "
    f"Wheel KD {wheel[1]:g} N·m·s/rad.",
    flush=True,
  )


def _servo(cfg, token: str) -> tuple[float, float]:
  """Stiffness and damping for the actuator whose names contain ``token``."""
  robot = cfg.scene.entities["robot"]
  assert robot.articulation is not None
  for actuator in robot.articulation.actuators:
    names = " ".join(str(name) for name in actuator.target_names_expr)
    if token in names:
      return float(actuator.stiffness), float(actuator.damping)
  raise SystemExit(f"No {token} actuator on the robot.")


if __name__ == "__main__":
  main()
