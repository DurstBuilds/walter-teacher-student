"""Smoke test: locked wheels, knee velocity, and a continuous shin spin.

Builds one round speed bump, holds the wheels at a zero velocity target,
and commands one knee at 6 rad/s. The knee angle must pass through more
than one full turn without the position target walking in step-sized jumps.

Run:
  uv run python scripts/check_knee_velocity.py
"""

from __future__ import annotations

from dataclasses import replace

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions.actions import JointVelocityAction
from mjlab.terrains import TerrainGeneratorCfg

from walter_rl.assets.walter_fs.walter_constants import (
  KNEE_VELOCITY_ACTION_SCALE,
  KNEE_VELOCITY_GAIN,
)
from walter_rl.tasks.velocity.config.walter_fs.env_cfgs import (
  TEACHER_BUMP_HEIGHT_R,
  walter_fs_privileged_teacher_env_cfg,
)
from walter_rl.tasks.velocity.mdp.speed_bump import HfSpeedBumpRoundCfg
from walter_rl.tasks.velocity.mdp.wheel_lock import LockableWheelVelocityAction

_STEPS = 200
_FULL_TURN = 2.0 * torch.pi
_WHEEL_TARGET_EPS = 1e-4
_POSITION_TARGET_EPS = 0.5


def main() -> None:
  """Run the locked-wheel knee spin and fail if the shin cannot wind."""
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  env = ManagerBasedRlEnv(_smoke_cfg(), device=device)
  try:
    env.reset()
    _print_command_summary(env)
    _assert_layout(env)
    angle, position_target, wheel_target, wheel_z = _spin(env)
  finally:
    env.close()
  _assert_spin(angle, position_target, wheel_target, wheel_z)
  print("Knee velocity smoke test passed.")


def _smoke_cfg():
  """One bump tile, wheels eligible to lock, and no fall reset."""
  cfg = walter_fs_privileged_teacher_env_cfg(play=False)
  cfg.scene.num_envs = 1
  cfg.seed = 0
  cfg.episode_length_s = 100.0
  cfg.terminations = {}
  cfg.curriculum.pop("terrain_columns", None)
  _one_bump(cfg)
  _clear_delay(cfg)
  return cfg


def _one_bump(cfg) -> None:
  """Replace the grid with a single 0.5 R round bump."""
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
    seed=0,
    size=(8.0, 8.0),
    border_width=1.0,
    num_rows=1,
    num_cols=1,
    curriculum=True,
    sub_terrains={
      "speed_bump_round": HfSpeedBumpRoundCfg(
        proportion=1.0,
        terrain_name="speed_bump_round",
        height_radii=TEACHER_BUMP_HEIGHT_R,
      )
    },
    add_lights=False,
  )
  cfg.scene.terrain.max_init_terrain_level = 0


def _clear_delay(cfg) -> None:
  """Apply the knee command on the first physics step."""
  robot = cfg.scene.entities["robot"]
  assert robot.articulation is not None
  robot.articulation.actuators = tuple(
    replace(act, delay_min_lag=0, delay_max_lag=0)
    for act in robot.articulation.actuators
  )


def _print_command_summary(env: ManagerBasedRlEnv) -> None:
  """Print joint, command type, tracker, and limit for the 16-D plant."""
  print("joint -> command -> tracker -> limits")
  print(
    "hip [0:4] -> position -> position PD -> scale ±70 deg, offset at the default pose"
  )
  print(
    "knee [4:8] -> velocity -> velocity PD "
    f"(stiffness 0, damping {KNEE_VELOCITY_GAIN:g}) -> "
    f"scale {KNEE_VELOCITY_ACTION_SCALE:g} rad/s, no angle wrap"
  )
  print(
    "wheel [8:16] -> velocity -> velocity PD (gain 15) -> "
    "scale 30 rad/s; zero target while wheels_locked on a bump"
  )
  print(
    f"wheels_locked={bool(env.wheels_locked[0].item())} "
    f"bump_phase={int(env.bump_phase[0].item())} "
    f"bump_height_R={float(env.bump_height_R[0].item()):.2f}"
  )


def _assert_layout(env: ManagerBasedRlEnv) -> None:
  """Require a velocity knee, a braked wheel, and a locked bump tile."""
  knee = env.action_manager.get_term("knee_pos")
  wheel = env.action_manager.get_term("wheel_vel")
  if not isinstance(knee, JointVelocityAction):
    raise SystemExit(f"Knee action is {type(knee).__name__}, not velocity.")
  if not isinstance(wheel, LockableWheelVelocityAction):
    raise SystemExit(f"Wheel action is {type(wheel).__name__}.")
  stiffness, damping = _knee_gains(env)
  if stiffness != 0.0 or damping != KNEE_VELOCITY_GAIN:
    raise SystemExit(f"Knee servo is stiffness {stiffness}, damping {damping}.")
  if not bool(env.wheels_locked[0].item()):
    raise SystemExit("Expected wheels_locked on the bump tile.")
  if abs(float(env.bump_height_R[0].item()) - TEACHER_BUMP_HEIGHT_R[0]) > 1e-6:
    raise SystemExit(f"bump_height_R is {float(env.bump_height_R[0].item())}.")


def _knee_gains(env: ManagerBasedRlEnv) -> tuple[float, float]:
  """Stiffness and damping of the knee velocity servo."""
  for actuator in env.scene["robot"].actuators:
    names = actuator.cfg.target_names_expr
    if any(str(name).endswith("_knee") for name in names):
      return float(actuator.cfg.stiffness), float(actuator.cfg.damping)
  raise SystemExit("No knee actuator found.")


def _spin(
  env: ManagerBasedRlEnv,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """Hold one knee at +6 rad/s and every wheel command at +1."""
  action = torch.zeros(1, env.action_manager.total_action_dim, device=env.device)
  action[0, 4] = 1.0
  action[0, 8:] = 1.0
  knee_id = _first_knee_id(env)
  wheel_ids = _wheel_ids(env)
  angles = []
  targets = []
  wheel_targets = []
  wheel_z = []
  for _ in range(_STEPS):
    env.step(action)
    robot = env.scene["robot"]
    angles.append(robot.data.joint_pos[0, knee_id].detach())
    targets.append(robot.data.joint_pos_target[0, knee_id].detach())
    wheel_targets.append(robot.data.joint_vel_target[0, wheel_ids].detach())
    wheel_z.append(_wheel_heights(env))
  return (
    torch.stack(angles),
    torch.stack(targets),
    torch.stack(wheel_targets),
    torch.stack(wheel_z),
  )


def _first_knee_id(env: ManagerBasedRlEnv) -> int:
  """Joint index of the first knee action column."""
  name = env.action_manager.get_term("knee_pos").target_names[0]
  ids, _ = env.scene["robot"].find_joints((name,), preserve_order=True)
  return int(ids[0])


def _wheel_ids(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Joint indices of the eight wheel axles."""
  ids, _ = env.scene["robot"].find_joints((r".*_axle[12]",), preserve_order=True)
  return torch.tensor(ids, device=env.device, dtype=torch.long)


def _wheel_heights(env: ManagerBasedRlEnv) -> torch.Tensor:
  """World z of the eight wheel bodies."""
  robot = env.scene["robot"]
  ids, _ = robot.find_bodies((r".*_wheel[12]",), preserve_order=True)
  return robot.data.body_link_pos_w[0, ids, 2].detach()


def _assert_spin(
  angle: torch.Tensor,
  position_target: torch.Tensor,
  wheel_target: torch.Tensor,
  wheel_z: torch.Tensor,
) -> None:
  """Require a full turn, a still position target, and braked wheels."""
  traveled = float(angle[-1] - angle[0])
  print(
    f"knee angle {float(angle[0]):.3f} -> {float(angle[-1]):.3f} rad "
    f"(delta {traveled:.3f})"
  )
  print(
    f"knee position target {float(position_target[0]):.3f} -> "
    f"{float(position_target[-1]):.3f} rad"
  )
  print(f"max |wheel velocity target| {float(wheel_target.abs().max()):.3e} rad/s")
  print(
    f"wheel z {float(wheel_z.min()):.3f} .. {float(wheel_z.max()):.3f} m"
  )
  if traveled <= float(_FULL_TURN):
    raise SystemExit(f"Knee only wound {traveled:.3f} rad, need more than 2π.")
  jump = float((angle[1:] - angle[:-1]).min())
  if jump < -1.0:
    raise SystemExit(f"Knee angle jumped by {jump:.3f} rad.")
  target_drift = float((position_target - position_target[0]).abs().max())
  if target_drift > _POSITION_TARGET_EPS:
    raise SystemExit(
      f"Knee position target moved {target_drift:.3f} rad. "
      "That is still a position step, not a velocity command."
    )
  if float(wheel_target.abs().max()) > _WHEEL_TARGET_EPS:
    raise SystemExit("Wheel velocity target was not held at 0.")
  if float(wheel_z.max() - wheel_z.min()) < 0.02:
    raise SystemExit("Wheels did not move against the bump.")


if __name__ == "__main__":
  main()
