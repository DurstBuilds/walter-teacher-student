"""Smoke test: knee sin pose, then a shared tumble spin.

Builds one round speed bump. A zero knee command must target a horizontal
wheel pair (absolute angle 0). A tumble action one unit above the threshold
must spin every knee at the scale speed through more than one full turn.

Run:
  uv run python scripts/check_knee_velocity.py
"""

from __future__ import annotations

from dataclasses import replace

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.terrains import TerrainGeneratorCfg
from mjlab.utils.lab_api.math import wrap_to_pi

from walter_rl.assets.walter_fs.walter_constants import (
  KNEE_POSE_STIFFNESS,
  KNEE_TUMBLE_COAST_SPEED,
  KNEE_TUMBLE_SETTLE_TOL,
  KNEE_TUMBLE_THRESHOLD,
  KNEE_VELOCITY_ACTION_SCALE,
  KNEE_VELOCITY_GAIN,
)
from walter_rl.tasks.velocity.config.walter_fs.env_cfgs import (
  TEACHER_BUMP_HEIGHT_R,
  walter_fs_privileged_teacher_env_cfg,
)
from walter_rl.tasks.velocity.mdp.knee_actions import (
  AbsoluteKneeSinAction,
  KneeTumbleAction,
  _approaching_command,
  _wrap_to_pi,
  commanded_world_shin,
  nearest_knee_target,
)
from walter_rl.tasks.velocity.mdp.speed_bump import HfSpeedBumpRoundCfg
from walter_rl.tasks.velocity.mdp.wheel_lock import SideCoupledWheelVelocityAction

_STEPS = 200
_FULL_TURN = 2.0 * torch.pi
_POSE_EPS = 1e-3
_SPEED_EPS = 1e-3


def main() -> None:
  """Run the locked-wheel knee spin and fail if the shin cannot wind."""
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  env = ManagerBasedRlEnv(_smoke_cfg(), device=device)
  try:
    env.reset()
    _print_command_summary(env)
    _assert_layout(env)
    _assert_horizontal_pose(env)
    _assert_forward_wheel_up(env)
    _assert_hip_speed_feedforward(env)
    _assert_coast(env)
    angles, speeds = _spin(env)
    _assert_spin(env, angles, speeds)
  finally:
    env.close()
  print("Knee sin-pose and tumble smoke test passed.")


def _smoke_cfg():
  """One bump tile and no fall reset."""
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
  """Print the 11-D teacher action layout."""
  print("joint -> command -> tracker -> limits")
  print(
    "hip [0:4] -> position -> position PD -> scale ±70 deg, offset at the default pose"
  )
  print(
    "knee [4:8] -> forward-wheel lift in [0, 1]; fl and br axes are -Y -> position PD "
    f"(stiffness {KNEE_POSE_STIFFNESS:g}, damping {KNEE_VELOCITY_GAIN:g})"
  )
  print(
    f"knee tumble [8] -> shared speed when raw > {KNEE_TUMBLE_THRESHOLD:g}, "
    f"then {KNEE_TUMBLE_COAST_SPEED:g} rad/s while the shin is more than "
    f"{KNEE_TUMBLE_SETTLE_TOL:g} rad short of the command; past the command the pose locks -> "
    f"(raw - {KNEE_TUMBLE_THRESHOLD:g}) * {KNEE_VELOCITY_ACTION_SCALE:g} rad/s"
  )
  print(
    "wheel [9:11] -> one left and one right velocity -> velocity PD (gain 15) -> "
    "scale 30 rad/s, broadcast to four axles each"
  )


def _assert_layout(env: ManagerBasedRlEnv) -> None:
  """Require a sin knee, a tumble term, and side-coupled wheels."""
  if env.action_manager.total_action_dim != 11:
    raise SystemExit(f"Action dim is {env.action_manager.total_action_dim}, expected 11.")
  knee = env.action_manager.get_term("knee_pos")
  tumble = env.action_manager.get_term("knee_tumble")
  wheel = env.action_manager.get_term("wheel_vel")
  if not isinstance(knee, AbsoluteKneeSinAction):
    raise SystemExit(f"Knee action is {type(knee).__name__}.")
  if not isinstance(tumble, KneeTumbleAction):
    raise SystemExit(f"Tumble action is {type(tumble).__name__}.")
  if not isinstance(wheel, SideCoupledWheelVelocityAction):
    raise SystemExit(f"Wheel action is {type(wheel).__name__}.")
  stiffness, damping = _knee_gains(env)
  if stiffness != KNEE_POSE_STIFFNESS or damping != KNEE_VELOCITY_GAIN:
    raise SystemExit(f"Knee servo is stiffness {stiffness}, damping {damping}.")


def _knee_gains(env: ManagerBasedRlEnv) -> tuple[float, float]:
  """Stiffness and damping of the knee velocity servo."""
  for actuator in env.scene["robot"].actuators:
    names = actuator.cfg.target_names_expr
    if any(str(name).endswith("_knee") for name in names):
      return float(actuator.cfg.stiffness), float(actuator.cfg.damping)
  raise SystemExit("No knee actuator found.")


def _assert_horizontal_pose(env: ManagerBasedRlEnv) -> None:
  """A zero knee command targets absolute angle 0 on every knee."""
  action = torch.zeros(1, env.action_manager.total_action_dim, device=env.device)
  env.step(action)
  knee = env.action_manager.get_term("knee_pos")
  robot = env.scene["robot"]
  hip = robot.data.joint_pos[0, knee._hip_ids]
  target = robot.data.joint_pos_target[0, knee._target_ids]
  absolute = wrap_to_pi(hip + knee._axis_signs * target)
  error = float(absolute.abs().max())
  print(f"max |hip + knee target| {error:.4f} rad")
  if error > _POSE_EPS:
    raise SystemExit(f"Horizontal pose missed by {error:.4f} rad.")


def _assert_forward_wheel_up(env: ManagerBasedRlEnv) -> None:
  """A full command lifts the forward wheel. Reversed axes use a positive joint angle."""
  action = torch.zeros(1, env.action_manager.total_action_dim, device=env.device)
  action[0, 4:8] = 1.0
  env.step(action)
  knee = env.action_manager.get_term("knee_pos")
  robot = env.scene["robot"]
  hip = robot.data.joint_pos[0, knee._hip_ids]
  target = robot.data.joint_pos_target[0, knee._target_ids]
  absolute = wrap_to_pi(hip + knee._axis_signs * target)
  error = float((absolute + 0.5 * torch.pi).abs().max())
  print(f"max |world shin target + π/2| {error:.4f} rad")
  if error > _POSE_EPS:
    raise SystemExit(f"Forward-wheel-up pose missed by {error:.4f} rad.")
  want = knee._axis_signs * (-0.5 * torch.pi - hip)
  joint = float(wrap_to_pi(target - want).abs().max())
  if joint > _POSE_EPS:
    raise SystemExit(f"Knee joint target missed the reversed axis: {target.tolist()}.")
  if error > _POSE_EPS:
    raise SystemExit(f"Signed wheel-up pose missed by {error:.4f} rad.")


def _assert_hip_speed_feedforward(env: ManagerBasedRlEnv) -> None:
  """Knee speed target must cancel the live hip speed."""
  action = torch.zeros(1, env.action_manager.total_action_dim, device=env.device)
  action[0, :4] = 1.0
  for _ in range(10):
    env.step(action)
  knee = env.action_manager.get_term("knee_pos")
  knee.apply_actions()
  robot = env.scene["robot"]
  hip_vel = robot.data.joint_vel[0, knee._hip_ids]
  knee_cmd = robot.data.joint_vel_target[0, knee._target_ids]
  mismatch = float((knee_cmd + knee._axis_signs * hip_vel).abs().max())
  print(f"max |knee speed target + axis * hip speed| {mismatch:.4e} rad/s")
  if mismatch > _SPEED_EPS:
    raise SystemExit(f"Knee speed target lagged the hip by {mismatch:.4e} rad/s.")
  if float(hip_vel.abs().max()) < 0.05:
    raise SystemExit("Hips did not move, so the feedforward was not exercised.")


def _assert_coast(env: ManagerBasedRlEnv) -> None:
  """Below the threshold, coast only while the shin is still short of the command."""
  tumble = env.action_manager.get_term("knee_tumble")
  knee = env.action_manager.get_term("knee_pos")
  action = torch.zeros(1, env.action_manager.total_action_dim, device=env.device)
  action[0, 8] = KNEE_TUMBLE_THRESHOLD
  env.step(action)
  if bool(tumble._engaged[0]):
    raise SystemExit("Tumble engaged at the threshold.")
  action[0, 8] = KNEE_TUMBLE_THRESHOLD + 1.0
  env.step(action)
  if not bool(tumble._fast[0]):
    raise SystemExit("Tumble did not engage one unit above the threshold.")
  _assert_speed(env, knee, KNEE_VELOCITY_ACTION_SCALE)
  _release_when(env, action, tumble, _comfortably_short, "short of the command")
  if not bool(tumble._coasting[0].any()):
    raise SystemExit("Knees did not coast after the tumble action fell through 2.")
  _assert_coasting_speed(env, tumble, knee)
  action[0, 8] = KNEE_TUMBLE_THRESHOLD + 1.0
  _release_when(env, action, tumble, _past_command, "past the command")
  shifted = _command_shift(tumble)[0]
  if bool((tumble._coasting[0] & (shifted > 0.0)).any()):
    raise SystemExit("A knee past the command kept tumbling.")
  _assert_settle_rule()


def _release_when(env, action, tumble, ready, description: str) -> None:
  """Spin until ``ready``, then drop the tumble action for one step."""
  action = action.clone()
  action[0, 8] = KNEE_TUMBLE_THRESHOLD + 1.0
  for _ in range(400):
    env.step(action)
    if bool(ready(_command_shift(tumble)[0]).any()):
      action[0, 8] = 0.0
      env.step(action)
      return
  raise SystemExit(f"Knees never got {description} during the tumble.")


def _comfortably_short(shifted: torch.Tensor) -> torch.Tensor:
  """Far enough before the command that one settle step cannot leave the window."""
  return _approaching_command(shifted, KNEE_TUMBLE_SETTLE_TOL + 0.25)


def _past_command(shifted: torch.Tensor) -> torch.Tensor:
  """Far enough past the command that the pose must lock without another turn."""
  return shifted > 0.25


def _command_shift(tumble) -> torch.Tensor:
  """``wrap(shin - command)`` for every knee. Forward coast increases it."""
  robot = tumble._env.scene["robot"]
  joints = robot.data.joint_pos
  hip = joints[:, tumble._hip_ids]
  knee = joints[:, tumble._knee_ids]
  shin = _wrap_to_pi(hip + tumble._axis_signs * knee)
  target = commanded_world_shin(
    tumble._pose_term()._asin, hip, knee, tumble._axis_signs
  )
  return _wrap_to_pi(shin - target)


def _assert_settle_rule() -> None:
  """The coast ends inside the window, past the command, and near a half turn."""
  shifted = torch.tensor([-1.5, -0.4, 0.2, 1.5, 2.9, -2.9])
  keep = _approaching_command(shifted, KNEE_TUMBLE_SETTLE_TOL)
  if keep.tolist() != [True, False, False, False, False, False]:
    raise SystemExit(f"Settle window was {keep.tolist()}.")
  hip = torch.zeros(2)
  cmd = torch.zeros(2)
  current = torch.tensor([0.0, torch.pi])
  target = nearest_knee_target(cmd, hip, current)
  held = wrap_to_pi(target - current)
  if float(held.abs().max()) > _POSE_EPS:
    raise SystemExit(f"Level pose moved off a horizontal shin by {held.tolist()}.")
  lifted = nearest_knee_target(torch.ones(2), hip, current)
  world = wrap_to_pi(hip + lifted)
  want = torch.tensor([-0.5 * torch.pi, 0.5 * torch.pi])
  miss = float(wrap_to_pi(world - want).abs().max())
  if miss > _POSE_EPS:
    raise SystemExit(
      f"Half-turn lift targeted world shin {world.tolist()}, expected {want.tolist()}."
    )


def _assert_coasting_speed(env: ManagerBasedRlEnv, tumble, knee) -> None:
  """Knees still finishing the turn hold the forward coast speed."""
  coasting = tumble._coasting[0]
  if not bool(coasting.any()):
    return
  speed = env.scene["robot"].data.joint_vel_target[0, knee._target_ids]
  want = tumble._axis_signs * KNEE_TUMBLE_COAST_SPEED
  error = float((speed[coasting] - want[coasting]).abs().max())
  if error > _SPEED_EPS:
    raise SystemExit(
      f"Coasting knee speed {speed.tolist()} was not {KNEE_TUMBLE_COAST_SPEED:g} rad/s."
    )


def _assert_speed(env: ManagerBasedRlEnv, knee, expected: float) -> None:
  """Require every knee velocity target to match the signed tumble speed."""
  speed = env.scene["robot"].data.joint_vel_target[0, knee._target_ids]
  want = knee._axis_signs * expected
  if float((speed - want).abs().max()) > _SPEED_EPS:
    raise SystemExit(f"Knee speed target {speed.tolist()} was not {want.tolist()}.")


def _spin(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
  """Hold tumble one unit above the threshold and record every knee."""
  action = torch.zeros(1, env.action_manager.total_action_dim, device=env.device)
  action[0, 8] = KNEE_TUMBLE_THRESHOLD + 1.0
  knee = env.action_manager.get_term("knee_pos")
  angles = []
  speeds = []
  for _ in range(_STEPS):
    env.step(action)
    robot = env.scene["robot"]
    angles.append(robot.data.joint_pos[0, knee._target_ids].detach())
    speeds.append(robot.data.joint_vel_target[0, knee._target_ids].detach())
  return torch.stack(angles), torch.stack(speeds)


def _assert_spin(env: ManagerBasedRlEnv, angles: torch.Tensor, speeds: torch.Tensor) -> None:
  """Require every shin to wind the same world way at the tumble speed."""
  signs = env.action_manager.get_term("knee_pos")._axis_signs
  traveled = angles[-1] - angles[0]
  print(f"knee travel {traveled.tolist()} rad")
  print(f"speed target {speeds[-1].tolist()} rad/s")
  world = traveled * signs
  if float(world.min()) <= float(_FULL_TURN):
    raise SystemExit(f"A shin only wound {float(world.min()):.3f} rad.")
  expected = signs * KNEE_VELOCITY_ACTION_SCALE
  if float((speeds - expected).abs().max()) > _SPEED_EPS:
    raise SystemExit(f"Knee speed target was not {expected.tolist()}.")


if __name__ == "__main__":
  main()
