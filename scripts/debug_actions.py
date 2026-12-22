"""Drive WaLTER's policy actions by hand on the teacher terrain.

Opens the Viser viewer with one robot and an Actions folder. Each slider
is one raw action the privileged teacher would output. The armed panel
chooses the terrain, the action space, hip stiffness, hip damping, knee
velocity gain, action scales, the control rate, the reward weights, and
the privileged height scan. Command delay and reset randomization stay
off so the step response is the servo. The scan rays match the
Observations tab.

Examples:
  python scripts/debug_actions.py
"""

from __future__ import annotations

import torch

from mjlab.envs import ManagerBasedRlEnv

from walter_rl.panel.overlay import (
  OverlayError,
  apply_debug_servos,
  apply_debug_terrain,
  apply_playback_rewards,
  apply_privileged_scan,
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
  """Spawn one robot on the teacher grid and open the action sliders."""
  env = _build_env()
  policy = manual_action_policy(env)
  try:
    ManualActionViewer(env, policy).run()
  finally:
    env.close()


def _build_env() -> ManagerBasedRlEnv:
  """Teacher plant on the speed-bump grid, with the armed gains and a fixed spawn."""
  overlay, warning = read_active(repo_root())
  if warning:
    print(warning, flush=True)
  cfg = walter_fs_privileged_teacher_env_cfg(play=True, task="teacher")
  cfg.scene.num_envs = 1
  cfg.seed = 0
  try:
    apply_debug_terrain(cfg, overlay)
    apply_debug_servos(cfg, overlay)
    apply_playback_rewards(cfg, overlay)
    apply_privileged_scan(cfg, overlay)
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
  scan = _privileged_scan(cfg)
  pattern = scan.pattern
  drawn = "drawn" if scan.debug_vis else "hidden"
  print(
    "Teacher terrain, command delay off. "
    f"{_stair_report(cfg)}"
    f"Hip KP {hip[0]:g} N·m/rad, KD {hip[1]:g} N·m·s/rad. "
    f"Knee KP {knee[0]:g} N·m/rad, KD {knee[1]:g} N·m·s/rad. "
    f"Wheel KD {wheel[1]:g} N·m·s/rad. "
    f"Height scan {pattern.size[0]:g} by {pattern.size[1]:g} m "
    f"at {pattern.resolution:g} m, {drawn}.",
    flush=True,
  )


def _stair_report(cfg) -> str:
  """Easiest inverse-stair riser, or nothing when that column is off."""
  generator = cfg.scene.terrain.terrain_generator
  stair = generator.sub_terrains.get("pyramid_stairs_inv")
  if stair is None:
    return ""
  return f"Easiest inverse stair {stair.step_height_range[0]:g} m. "


def _privileged_scan(cfg):
  """The height scan the Observations tab just wrote onto this scene."""
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "privileged_height_scan":
      return sensor
  raise SystemExit("Debug scene has no privileged height scan.")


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
