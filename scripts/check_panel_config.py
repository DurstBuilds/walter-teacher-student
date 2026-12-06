"""Check the panel overlay against the teacher defaults.

Exits non-zero when a default drifts, a single edit leaks into another
field, or a bad run name is accepted.
"""

from __future__ import annotations

import inspect

from datetime import datetime

from walter_rl.assets.walter_fs.walter_constants import (
  KNEE_POSE_STIFFNESS,
  KNEE_VELOCITY_GAIN,
)
from walter_rl.panel.overlay import (
  OverlayError,
  apply_env,
  apply_policy_shape,
  apply_privileged_scan,
  apply_ppo,
  assert_resume_layout,
  clean_run_name,
  dated_run_folder,
  default_overlay,
  layout_fingerprint,
  overlay_for_checkpoint,
  parse_overlay,
)
from walter_rl.tasks.velocity.config.walter_fs.action_spaces import install_action_space
from walter_rl.rl.ppo import privileged_teacher_ppo_runner_cfg
from walter_rl.tasks.velocity.config.walter_fs.env_cfgs import (
  _FRONT_FACE_X,
  _TEACHER_SCAN_LOOKAHEAD_M,
  _TRAIN_LIN_VEL_X,
  _VELOCITY_COMMAND_CEILING_M_S,
  _WAIST_FROM_ROOT_X,
  TEACHER_FORWARD_TRACK_WEIGHT,
  TEACHER_YAW_TRACK_WEIGHT,
  walter_fs_privileged_teacher_env_cfg,
)
from walter_rl.tasks.velocity.mdp.teacher_schedule import cot_weight, schedule_phase


def main() -> None:
  """Assert defaults, a narrow edit, and run-name rejection."""
  _defaults_match_code()
  _scan_edit_reaches_the_sensor()
  _edit_changes_only_its_fields()
  _bad_names_rejected()
  _saved_layout_restores_joint_position()
  _randomization_switch_removes_draws()
  _knee_velocity_space()
  _legacy_layout_is_sin_tumble()
  _privileged_actor_input()
  _unknown_action_space_rejected()
  _velocity_ceiling_reaches_the_command()
  print("panel config passed")


def _defaults_match_code() -> None:
  """A default overlay must reproduce the built-in schedule and weights."""
  overlay = default_overlay()
  ramps = overlay["curriculum"]["ramps"]
  if len(ramps) != 1 or ramps[0]["target"] != "rewards.cost_of_transport.weight":
    raise SystemExit("Default curriculum ramp is not cost of transport alone.")
  knots = ramps[0]["knots"]
  if overlay["rewards"]["track_linear_velocity"]["weight"] != TEACHER_FORWARD_TRACK_WEIGHT:
    raise SystemExit("Default forward weight drifted from the teacher constant.")
  for iteration in (0, 100, 299, 300, 900, 1499, 1500, 2000, 2999, 3000, 4000):
    if cot_weight(iteration) != cot_weight(iteration, knots):
      raise SystemExit(f"Default knots disagree with cot_weight({iteration}).")
    if schedule_phase(iteration) != schedule_phase(iteration, knots):
      raise SystemExit(f"Default knots disagree with schedule_phase({iteration}).")
  cfg = walter_fs_privileged_teacher_env_cfg(play=False)
  before = _snapshot(cfg)
  apply_env(cfg, overlay)
  after = _snapshot(cfg)
  if before != after:
    raise SystemExit(f"Default overlay changed the scene: {_diff(before, after)}")
  _params_match_signatures(cfg)
  agent = privileged_teacher_ppo_runner_cfg(max_iterations=1)
  rate = agent["algorithm"]["learning_rate"]
  apply_ppo(agent, overlay)
  if agent["algorithm"]["learning_rate"] != rate:
    raise SystemExit("Default overlay changed the learning rate.")
  if layout_fingerprint(overlay) != layout_fingerprint(default_overlay()):
    raise SystemExit("Layout fingerprint is not stable.")
  if layout_fingerprint(overlay).get("action_space") != "sin_tumble":
    raise SystemExit("Default layout is not the 11-D action space.")


def _scan_edit_reaches_the_sensor() -> None:
  """Length, width, and resolution land on the sensor training and debug share."""
  overlay = default_overlay()
  overlay["observations"]["scan_length"] = 1.6
  overlay["observations"]["scan_width"] = 0.8
  overlay["observations"]["scan_resolution"] = 0.1
  cfg = walter_fs_privileged_teacher_env_cfg(play=False)
  apply_env(cfg, overlay)
  _expect_scan(cfg, drawn=True)
  hidden = default_overlay()
  hidden["observations"]["terms"]["height_scan"]["enabled"] = False
  play = walter_fs_privileged_teacher_env_cfg(play=True, task="flat")
  apply_privileged_scan(play, hidden)
  _expect_scan(play, length=1.3, width=0.6, resolution=0.05, drawn=False)
  apply_privileged_scan(play, overlay)
  _expect_scan(play, drawn=True)


def _expect_scan(
  cfg,
  *,
  length: float = 1.6,
  width: float = 0.8,
  resolution: float = 0.1,
  drawn: bool,
) -> None:
  """The privileged grid matches these numbers and the fixed front edge."""
  scan = _scan(cfg)
  pattern = scan.pattern
  if tuple(pattern.size) != (length, width) or pattern.resolution != resolution:
    raise SystemExit(
      f"Height scan is {pattern.size} at {pattern.resolution}, "
      f"expected {(length, width)} at {resolution}."
    )
  front = _WAIST_FROM_ROOT_X + _FRONT_FACE_X + _TEACHER_SCAN_LOOKAHEAD_M
  edge = pattern.offset[0] + pattern.size[0] / 2.0
  if abs(edge - front) > 1e-9 or pattern.offset[1] != 0.0:
    raise SystemExit(f"Height scan front edge is {edge}, expected {front}.")
  if bool(scan.debug_vis) != drawn or bool(scan.debug_vis_enabled) != drawn:
    raise SystemExit(f"Height scan drawing is {scan.debug_vis}, expected {drawn}.")


def _edit_changes_only_its_fields() -> None:
  """One weight and one knot must not move the other reward or the friction."""
  overlay = default_overlay()
  overlay["rewards"]["track_linear_velocity"]["weight"] = 3.5
  overlay["curriculum"]["ramps"][0]["knots"][-1][1] = 0.4
  cfg = walter_fs_privileged_teacher_env_cfg(play=False)
  apply_env(cfg, overlay)
  forward = cfg.rewards["track_linear_velocity"].weight
  yaw = cfg.rewards["track_angular_velocity"].weight
  friction = tuple(cfg.events["wheel_friction"].params["ranges"])
  ramps = cfg.events["cot_weight"].params["ramps"]
  knots = ramps[0]["knots"]
  if forward != 3.5:
    raise SystemExit(f"Forward weight is {forward}, expected 3.5.")
  if yaw != TEACHER_YAW_TRACK_WEIGHT:
    raise SystemExit("Yaw weight changed when only the forward weight was edited.")
  if friction != (0.4, 1.2):
    raise SystemExit(f"Friction changed to {friction}.")
  if knots[-1][1] != 0.4 or cot_weight(3000, knots) != 0.4:
    raise SystemExit("The last cost-of-transport knot did not become 0.4.")
  if cfg.curriculum["teacher_schedule"].params["ramps"][0]["knots"][-1][1] != 0.4:
    raise SystemExit("The curriculum log is not using the edited ramp.")
  legacy = default_overlay()
  legacy["curriculum"] = dict(legacy["curriculum"])
  legacy["curriculum"]["knots"] = legacy["curriculum"].pop("ramps")[0]["knots"]
  migrated = parse_overlay(legacy)
  if migrated["curriculum"]["ramps"][0]["target"] != "rewards.cost_of_transport.weight":
    raise SystemExit("Legacy curriculum.knots did not migrate to a CoT ramp.")


def _bad_names_rejected() -> None:
  """Folder names have to be a single safe token."""
  for sample in ("../x", "has space", "a/b", "-nope", "a" * 65, "name.pt"):
    try:
      clean_run_name(sample)
    except OverlayError:
      continue
    raise SystemExit(f"Accepted a bad run name: {sample}")
  if clean_run_name("") is not None or clean_run_name("   ") is not None:
    raise SystemExit("A blank run name should stay blank.")
  if clean_run_name("teacher_1") != "teacher_1":
    raise SystemExit("A plain run name was rewritten.")
  moment = datetime(2026, 11, 19, 14, 41, 5)
  if dated_run_folder("teacher_1", moment=moment) != "2026-11-19_teacher_1":
    raise SystemExit("A named run did not keep the date prefix.")
  if dated_run_folder("", moment=moment) != "2026-11-19_14-41-05":
    raise SystemExit("A blank run name did not keep the date and time.")


def _randomization_switch_removes_draws() -> None:
  """The master switch drops the reset draws and the command delay."""
  overlay = default_overlay()
  overlay["randomization"]["enabled"] = False
  cfg = walter_fs_privileged_teacher_env_cfg(play=False)
  apply_env(cfg, overlay)
  for name in ("wheel_friction", "torso_mass", "motor_effort", "base_com", "encoder_bias", "push_robot"):
    if name in cfg.events:
      raise SystemExit(f"Randomization off left {name} active.")
  robot = cfg.scene.entities["robot"]
  assert robot.articulation is not None
  for actuator in robot.articulation.actuators:
    if actuator.delay_min_lag != 0 or actuator.delay_max_lag != 0:
      raise SystemExit("Randomization off left a command delay.")


def _saved_layout_restores_joint_position() -> None:
  """A run that turned joint position on must reload that term."""
  overlay = default_overlay()
  overlay["observations"]["terms"]["joint_pos"]["enabled"] = True
  fingerprint = layout_fingerprint(overlay)
  restored = overlay_for_checkpoint(_write_layout(fingerprint))
  if restored is None or not restored["observations"]["terms"]["joint_pos"]["enabled"]:
    raise SystemExit("A saved layout did not turn joint position back on.")
  cfg = walter_fs_privileged_teacher_env_cfg(play=True)
  before = cfg.observations["proprio"].terms["joint_vel"].history_length
  apply_policy_shape(cfg, restored)
  if "joint_pos" not in cfg.observations["proprio"].terms:
    raise SystemExit("Playback did not install joint position.")
  if cfg.observations["proprio"].terms["joint_vel"].history_length != before:
    raise SystemExit("Restoring joint position changed the joint-velocity history.")


def _knee_velocity_space() -> None:
  """10-D installs knee velocity, zeroes knee stiffness, and leaves rewards alone."""
  overlay = default_overlay()
  overlay["simulation"]["action_space"] = "knee_velocity"
  overlay["simulation"]["knee_action_scale"] = 7.0
  overlay["simulation"]["knee_position_gain"] = 120.0
  cfg = walter_fs_privileged_teacher_env_cfg(play=False)
  forward = cfg.rewards["track_linear_velocity"].weight
  apply_env(cfg, overlay)
  if tuple(cfg.actions) != ("hip_pos", "knee_vel", "wheel_vel"):
    raise SystemExit(f"knee_velocity actions are {tuple(cfg.actions)}.")
  if "knee_tumble" in cfg.actions or "knee_pos" in cfg.actions:
    raise SystemExit("knee_velocity kept a sin-pose or tumble term.")
  stiffness, damping = _knee_servo(cfg)
  if stiffness != 0.0:
    raise SystemExit("knee_velocity did not zero knee stiffness.")
  if damping != KNEE_VELOCITY_GAIN:
    raise SystemExit("knee_velocity changed knee damping.")
  if cfg.rewards["track_linear_velocity"].weight != forward:
    raise SystemExit("knee_velocity overlay moved a reward weight.")
  if float(cfg.actions["knee_vel"].scale) != 7.0:
    raise SystemExit("Knee scale was not written onto knee_vel.")
  play = walter_fs_privileged_teacher_env_cfg(play=True)
  apply_policy_shape(play, overlay)
  if tuple(play.actions) != ("hip_pos", "knee_vel", "wheel_vel"):
    raise SystemExit("Playback did not install the checkpoint's knee-velocity scheme.")
  if _knee_servo(play)[0] != 0.0:
    raise SystemExit("Playback kept knee position stiffness for knee_velocity.")
  if float(play.actions["knee_vel"].scale) != 7.0:
    raise SystemExit("Playback did not restore the knee velocity scale.")
  install_action_space(cfg, "knee_velocity")
  if tuple(cfg.actions) != ("hip_pos", "knee_vel", "wheel_vel"):
    raise SystemExit("A second install changed the knee-velocity terms.")
  if _knee_servo(cfg)[0] != 0.0:
    raise SystemExit("A second install restored knee stiffness.")


def _privileged_actor_input() -> None:
  """Latent keeps the encoder. Raw swaps the actor for a plain MLP."""
  overlay = default_overlay()
  agent = privileged_teacher_ppo_runner_cfg(max_iterations=1)
  latent_class = agent["actor"]["class_name"]
  apply_ppo(agent, overlay)
  if agent["actor"]["class_name"] != latent_class:
    raise SystemExit("Default overlay changed the privileged actor.")
  if "encoder_hidden_dims" not in agent["actor"]:
    raise SystemExit("Default overlay dropped the encoder widths.")
  raw = default_overlay()
  raw["observations"]["privileged_actor"] = "raw"
  agent = privileged_teacher_ppo_runner_cfg(max_iterations=1)
  apply_ppo(agent, raw)
  if agent["actor"]["class_name"] != "MLPModel":
    raise SystemExit("Raw privileged actor did not use the plain MLP.")
  for key in ("latent_dim", "encoder_hidden_dims", "proprio_group", "privileged_group"):
    if key in agent["actor"]:
      raise SystemExit(f"Raw privileged actor still has {key}.")
  if "distribution_cfg" not in agent["actor"]:
    raise SystemExit("Raw privileged actor dropped the action distribution.")
  if layout_fingerprint(raw) == layout_fingerprint(overlay):
    raise SystemExit("Raw privileged actor did not change the layout fingerprint.")
  if agent["obs_groups"]["critic"] != ["proprio", "privileged"]:
    raise SystemExit("Raw privileged actor changed the critic groups.")


def _legacy_layout_is_sin_tumble() -> None:
  """A fingerprint written before action spaces still resumes as 11-D."""
  overlay = default_overlay()
  fingerprint = layout_fingerprint(overlay)
  fingerprint.pop("action_space")
  fingerprint.pop("privileged_actor")
  path = _write_layout(fingerprint)
  assert_resume_layout(path, overlay)
  restored = overlay_for_checkpoint(path)
  if restored is None or restored["simulation"]["action_space"] != "sin_tumble":
    raise SystemExit("An old layout did not stay on the 11-D controller.")
  if restored["observations"]["privileged_actor"] != "latent":
    raise SystemExit("An old layout did not stay on the latent privileged actor.")
  cfg = walter_fs_privileged_teacher_env_cfg(play=True)
  apply_policy_shape(cfg, restored)
  if tuple(cfg.actions) != ("hip_pos", "knee_pos", "knee_tumble", "wheel_vel"):
    raise SystemExit(f"Old layout playback actions are {tuple(cfg.actions)}.")
  if _knee_servo(cfg)[0] != KNEE_POSE_STIFFNESS:
    raise SystemExit("Old layout playback changed knee stiffness.")


def _velocity_ceiling_reaches_the_command() -> None:
  """A stair ceiling cuts that column and leaves the forward range and flat cap."""
  import torch

  from mjlab.tasks.velocity.mdp.velocity_command import (
    _capped_forward_bounds,
    _sample_span,
  )

  overlay = default_overlay()
  overlay["terrain"]["velocity_ceiling"]["pyramid_stairs"] = 0.25
  overlay["terrain"]["velocity_ceiling"]["flat"] = 1.5
  cfg = walter_fs_privileged_teacher_env_cfg(play=False)
  apply_env(cfg, overlay)
  ceilings = cfg.commands["twist"].lin_vel_x_ceiling
  if ceilings["pyramid_stairs"] != 0.25 or ceilings["flat"] != 1.5:
    raise SystemExit(f"Velocity ceilings are {ceilings}.")
  if ceilings["wave"] != _VELOCITY_COMMAND_CEILING_M_S:
    raise SystemExit("Wave ceiling changed when only flat and stairs were edited.")
  if cfg.commands["twist"].ranges.lin_vel_x != _TRAIN_LIN_VEL_X:
    raise SystemExit("A terrain ceiling changed the forward command range.")
  if cfg.commands["twist"].lin_vel_x_power != 1.0:
    raise SystemExit("Forward speed is not uniform on its range.")
  _ceiling_draw_is_uniform()
  low, high = _capped_forward_bounds(-1.0, 1.0, torch.tensor([1.0, 0.2]))
  torch.manual_seed(0)
  drawn = _sample_span(torch.empty(2), low, high, 1.0)
  if float(drawn[0].abs()) > 1.0 + 1e-5 or float(drawn[1].abs()) > 0.2 + 1e-5:
    raise SystemExit(f"A ceiling did not contain the draw: {drawn.tolist()}.")


def _ceiling_draw_is_uniform() -> None:
  """A ceiling as wide as the range stays uniform, centered on the window."""
  import torch

  from mjlab.tasks.velocity.mdp.velocity_command import _sample_span

  torch.manual_seed(1)
  draws = _sample_span(
    torch.empty(4000),
    torch.full((4000,), -1.0),
    torch.full((4000,), 1.0),
    1.0,
  )
  if float(draws.abs().max()) > 1.0 + 1e-5 or abs(float(draws.mean())) > 0.08:
    raise SystemExit("The open forward range is not a uniform draw on ±1 m/s.")


def _unknown_action_space_rejected() -> None:
  """An id that is not on the scheme list is an overlay error."""
  payload = default_overlay()
  payload["simulation"]["action_space"] = "free_torque"
  try:
    parse_overlay(payload)
  except OverlayError:
    pass
  else:
    raise SystemExit("An unknown action space was accepted.")
  try:
    install_action_space(object(), "free_torque")
  except OverlayError:
    return
  raise SystemExit("install_action_space accepted an unknown id.")


def _knee_servo(cfg) -> tuple[float, float]:
  """Knee stiffness and damping on a teacher config."""
  robot = cfg.scene.entities["robot"]
  assert robot.articulation is not None
  for actuator in robot.articulation.actuators:
    if any(str(name).endswith("_knee") for name in actuator.target_names_expr):
      return float(actuator.stiffness), float(actuator.damping)
  raise SystemExit("Teacher config has no knee actuator.")


def _write_layout(fingerprint: dict):
  """Write one fingerprint where a checkpoint's layout file would sit."""
  import json
  from pathlib import Path
  import tempfile

  folder = Path(tempfile.mkdtemp())
  (folder / "layout.json").write_text(json.dumps(fingerprint))
  return folder / "model_0.pt"


def _snapshot(cfg) -> dict:
  """A few values that a default overlay must leave alone."""
  scan = _scan(cfg)
  gyro = cfg.observations["proprio"].terms["base_ang_vel"]
  return {
    "forward": cfg.rewards["track_linear_velocity"].weight,
    "upright": cfg.rewards["upright"].weight,
    "friction": tuple(cfg.events["wheel_friction"].params["ranges"]),
    "decimation": cfg.decimation,
    "rows": cfg.scene.terrain.terrain_generator.num_rows,
    "scan_size": tuple(scan.pattern.size),
    "scan_offset": tuple(scan.pattern.offset),
    "scan_resolution": scan.pattern.resolution,
    "gyro_noise": None if gyro.noise is None else gyro.noise.n_max,
    "gyro_history": gyro.history_length,
    "episode": cfg.episode_length_s,
    "action_space": tuple(cfg.actions),
    "knee_stiffness": _knee_servo(cfg)[0],
    "lin_vel_x": tuple(cfg.commands["twist"].ranges.lin_vel_x),
    "velocity_ceiling": tuple(cfg.commands["twist"].lin_vel_x_ceiling.items()),
  }


def _scan(cfg):
  """The privileged height scan on a teacher config."""
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "privileged_height_scan":
      return sensor
  raise SystemExit("Privileged teacher config has no height scan.")


def _diff(before: dict, after: dict) -> dict:
  """Keys whose snapshot values moved."""
  return {key: (before[key], after[key]) for key in before if before[key] != after[key]}


def _params_match_signatures(cfg) -> None:
  """Every param the overlay adds must be an argument of that term."""
  for name, term in cfg.curriculum.items():
    _accepts(name, term.func, term.params)
  cot = cfg.events["cot_weight"]
  _accepts("cot_weight", cot.func, cot.params)


def _accepts(name: str, func, params: dict) -> None:
  """Raise when ``params`` contains a key the function cannot take."""
  signature = inspect.signature(func)
  for key in params:
    if key not in signature.parameters:
      raise SystemExit(f"{name} does not accept {key}.")


if __name__ == "__main__":
  main()
