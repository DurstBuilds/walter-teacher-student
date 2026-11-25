"""Check the panel overlay against the teacher defaults.

Exits non-zero when a default drifts, a single edit leaks into another
field, or a bad run name is accepted.
"""

from __future__ import annotations

import inspect

from datetime import datetime

from walter_rl.panel.overlay import (
  OverlayError,
  apply_env,
  apply_policy_shape,
  apply_ppo,
  clean_run_name,
  dated_run_folder,
  default_overlay,
  layout_fingerprint,
  overlay_for_checkpoint,
)
from walter_rl.rl.ppo import privileged_teacher_ppo_runner_cfg
from walter_rl.tasks.velocity.config.walter_fs.env_cfgs import (
  TEACHER_FORWARD_TRACK_WEIGHT,
  TEACHER_YAW_TRACK_WEIGHT,
  walter_fs_privileged_teacher_env_cfg,
)
from walter_rl.tasks.velocity.mdp.teacher_schedule import cot_weight, schedule_phase


def main() -> None:
  """Assert defaults, a narrow edit, and run-name rejection."""
  _defaults_match_code()
  _edit_changes_only_its_fields()
  _bad_names_rejected()
  _saved_layout_restores_joint_position()
  _randomization_switch_removes_draws()
  print("panel config passed")


def _defaults_match_code() -> None:
  """A default overlay must reproduce the built-in schedule and weights."""
  overlay = default_overlay()
  knots = overlay["curriculum"]["knots"]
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


def _edit_changes_only_its_fields() -> None:
  """One weight and one knot must not move the other reward or the friction."""
  overlay = default_overlay()
  overlay["rewards"]["track_linear_velocity"]["weight"] = 3.5
  overlay["curriculum"]["knots"][-1][1] = 0.4
  cfg = walter_fs_privileged_teacher_env_cfg(play=False)
  apply_env(cfg, overlay)
  forward = cfg.rewards["track_linear_velocity"].weight
  yaw = cfg.rewards["track_angular_velocity"].weight
  friction = tuple(cfg.events["wheel_friction"].params["ranges"])
  knots = cfg.events["cot_weight"].params["knots"]
  if forward != 3.5:
    raise SystemExit(f"Forward weight is {forward}, expected 3.5.")
  if yaw != TEACHER_YAW_TRACK_WEIGHT:
    raise SystemExit("Yaw weight changed when only the forward weight was edited.")
  if friction != (0.4, 1.2):
    raise SystemExit(f"Friction changed to {friction}.")
  if knots[-1][1] != 0.4 or cot_weight(3000, knots) != 0.4:
    raise SystemExit("The last cost-of-transport knot did not become 0.4.")
  if cfg.curriculum["teacher_schedule"].params["knots"][-1][1] != 0.4:
    raise SystemExit("The curriculum log is not using the edited ramp.")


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
