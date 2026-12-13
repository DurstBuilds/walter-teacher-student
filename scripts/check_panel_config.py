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
  apply_playback_terrain,
  apply_policy_shape,
  apply_privileged_scan,
  apply_ppo,
  assert_resume_layout,
  clean_preset_name,
  clean_run_name,
  dated_run_folder,
  preset_save_name,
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
  _playback_uses_the_armed_terrain()
  _terrace_reaches_training_and_playback()
  _cube_width_reaches_the_grid()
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
  if dated_run_folder("", moment=moment) != "2026-11-19_14-41":
    raise SystemExit("A blank run name did not keep the date and time.")
  if preset_save_name("", "teacher_1", moment=moment) != "2026-11-19_teacher_1":
    raise SystemExit("A blank preset name did not use the training folder.")
  if preset_save_name("   ", "", moment=moment) != "2026-11-19_14-41":
    raise SystemExit("A blank preset and run name did not use the dated folder.")
  if preset_save_name("custom_tab", "teacher_1", moment=moment) != "custom_tab":
    raise SystemExit("A typed preset name was replaced.")
  long_run = "a" * 64
  if preset_save_name("", long_run, moment=moment) != f"2026-11-19_{long_run}":
    raise SystemExit("A long run name did not fit in the preset name.")
  try:
    clean_preset_name("b" * 76)
  except OverlayError:
    return
  raise SystemExit("Accepted a preset name longer than a dated run folder.")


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


def _playback_uses_the_armed_terrain() -> None:
  """Teacher playback takes the Terrain tab, then keeps three levels."""
  cfg = walter_fs_privileged_teacher_env_cfg(play=True)
  before = _terrain_snapshot(cfg)
  apply_playback_terrain(cfg, default_overlay())
  played = _terrain_snapshot(cfg)
  if played["columns"] != before["columns"] or played["size"] != before["size"]:
    raise SystemExit("Default overlay changed the playback columns or tile size.")
  if played["rows"] != 3 or played["difficulties"] != (0.0, 5 / 9, 1.0):
    raise SystemExit(
      f"Default playback rows are {played['rows']} at {played['difficulties']}."
    )
  if cfg.scene.terrain.max_init_terrain_level is not None:
    raise SystemExit("Playback stopped sampling every row.")
  overlay = default_overlay()
  overlay["terrain"]["tile_y"] = 5.0
  overlay["terrain"]["num_rows"] = 4
  overlay["terrain"]["columns"]["random_grid"] = False
  overlay["terrain"]["bump_radii"] = [0.1] * 10
  apply_playback_terrain(cfg, overlay)
  generator = cfg.scene.terrain.terrain_generator
  if generator.size != (8.0, 5.0):
    raise SystemExit(f"Playback kept the default tile size: {generator.size}.")
  if generator.num_rows != 3 or generator.row_difficulties != (0.0, 2 / 3, 1.0):
    raise SystemExit(
      "Playback did not keep the easiest, middle, and hardest of the four rows."
    )
  if "random_grid" in generator.sub_terrains:
    raise SystemExit("Playback kept a column the terrain tab turned off.")
  radii = generator.sub_terrains["speed_bump_round"].height_radii
  if tuple(radii) != (0.1,) * 10:
    raise SystemExit("Playback kept the default bump heights.")
  if cfg.scene.terrain.max_init_terrain_level is not None:
    raise SystemExit("Playback stopped sampling every configured row.")
  overlay["terrain"]["num_rows"] = 2
  apply_playback_terrain(cfg, overlay)
  if generator.num_rows != 2 or generator.row_difficulties is not None:
    raise SystemExit("A two-row curriculum was trimmed or kept a stale difficulty list.")
  _playback_difficulty_reaches_the_generator()
  other = walter_fs_privileged_teacher_env_cfg(play=True, task="stairs")
  stairs = other.scene.terrain.terrain_generator.size
  apply_playback_terrain(other, overlay)
  if other.scene.terrain.terrain_generator.size != stairs:
    raise SystemExit("Playback rewrote a non-teacher scene.")


def _playback_difficulty_reaches_the_generator() -> None:
  """A listed row difficulty is what the curriculum generator builds."""
  from mjlab.terrains.config import flat
  from mjlab.terrains.terrain_generator import TerrainGenerator, TerrainGeneratorCfg

  cfg = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    num_rows=3,
    curriculum=True,
    sub_terrains={"flat": flat()},
    row_difficulties=(0.0, 5 / 9, 1.0),
  )
  generator = TerrainGenerator(cfg)
  built = tuple(generator._row_difficulty(row) for row in range(3))
  if built != (0.0, 5 / 9, 1.0):
    raise SystemExit(f"Generator difficulties are {built}.")
  even = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    num_rows=2,
    curriculum=True,
    sub_terrains={"flat": flat()},
  )
  spaced = tuple(TerrainGenerator(even)._row_difficulty(row) for row in range(2))
  if spaced != (0.0, 1.0):
    raise SystemExit(f"Even spacing is {spaced}.")


def _terrace_reaches_training_and_playback() -> None:
  """The terrace repeats four steps and a 2 m landing, and the panel owns its riser."""
  import mujoco
  import numpy as np

  from walter_rl.tasks.velocity.mdp.terrace_stairs import TerraceStairsCfg, terrace_profile

  _assert_terrace_pattern(8.0, 0.1)
  _assert_terrace_pattern(20.0, 0.1)
  spans, origin_x = terrace_profile(8.0, 0.1)
  cfg = TerraceStairsCfg(proportion=1.0, step_height_range=(0.1, 0.1))
  cfg.size = (8.0, 8.0)
  built = cfg.function(1.0, mujoco.MjSpec(), np.random.default_rng(0))
  if abs(float(built.origin[0]) - origin_x) > 1e-6 or abs(float(built.origin[2])) > 1e-6:
    raise SystemExit(f"Terrace spawn is {built.origin.tolist()}, expected x {origin_x} at ground.")
  tops = {round(float(geom.geom.pos[2] + geom.geom.size[2]), 6) for geom in built.geometries}
  expected = {round(span.top, 6) for span in spans}
  if tops != expected:
    raise SystemExit(f"Terrace surfaces {sorted(tops)} do not match {sorted(expected)}.")
  overlay = default_overlay()
  if overlay["terrain"]["columns"].get("terrace_stairs") is not True:
    raise SystemExit("The terrace column is missing from the terrain tab.")
  overlay["terrain"]["stair_height"] = [0.04, 0.1]
  overlay["terrain"]["terrace_steps"] = 3
  overlay["terrain"]["terrace_landing_m"] = 1.5
  overlay["terrain"]["terrace_step_width"] = 0.4
  trained = walter_fs_privileged_teacher_env_cfg(play=False)
  apply_env(trained, overlay)
  play = walter_fs_privileged_teacher_env_cfg(play=True)
  apply_playback_terrain(play, overlay)
  for scene, label in ((trained, "Training"), (play, "Playback")):
    if _terrace_shape(scene) != (3, 1.5, 0.4, (0.04, 0.1)):
      raise SystemExit(f"{label} terrace is {_terrace_shape(scene)}.")
  spans, _origin = terrace_profile(
    16.0, 0.1, step_width=0.4, flight_steps=3, landing_m=1.5,
  )
  flights = _terrace_flights(spans)
  if any(len(flight) != 3 for flight in flights):
    raise SystemExit("The panel flight length did not reach the terrace layout.")
  gap = next(span for span in spans if span.kind == "landing")
  if abs((gap.x1 - gap.x0) - 1.5) > 1e-6:
    raise SystemExit(f"The panel landing did not reach the terrace layout: {gap.x1 - gap.x0:g} m.")


def _assert_terrace_pattern(length: float, rise: float) -> None:
  """Flights of four rising steps, with a 2 m landing between flights."""
  from walter_rl.tasks.velocity.mdp.terrace_stairs import terrace_profile

  spans, origin_x = terrace_profile(length, rise)
  flights = _terrace_flights(spans)
  if len(flights) < 2:
    raise SystemExit(f"A {length:g} m terrace has {len(flights)} flights.")
  for flight in flights:
    if len(flight) != 4:
      raise SystemExit(f"A terrace flight has {len(flight)} steps.")
    runs = [step.x1 - step.x0 for step in flight]
    if any(abs(run - 0.3) > 1e-6 for run in runs):
      raise SystemExit(f"Terrace treads are {runs}.")
  for earlier, later in zip(flights, flights[1:]):
    landing = next(span for span in spans if abs(span.x0 - earlier[-1].x1) < 1e-6)
    if landing.kind != "landing" or abs((landing.x1 - landing.x0) - 2.0) > 1e-6:
      raise SystemExit(f"Landing between flights is {landing.x1 - landing.x0:g} m.")
    if later[0].x0 < landing.x1 - 1e-6:
      raise SystemExit("The next flight starts inside the landing.")
  if spans[0].kind != "approach" or origin_x >= flights[0][0].x0:
    raise SystemExit("Terrace spawn is not on the flat approach.")
  height = 0.0
  for step in (step for flight in flights for step in flight):
    height += rise
    if abs(step.top - height) > 1e-6:
      raise SystemExit(f"Step top {step.top} is not {height}.")


def _terrace_flights(spans) -> list:
  """Step spans grouped into the flights they were laid out in."""
  flights = []
  current = []
  for span in spans:
    if span.kind == "step":
      current.append(span)
      continue
    if current:
      flights.append(current)
      current = []
  if current:
    flights.append(current)
  return flights


def _terrain_snapshot(cfg) -> dict:
  """Columns, rows, difficulties, and tile size on a generated ground."""
  generator = cfg.scene.terrain.terrain_generator
  return {
    "columns": tuple(generator.sub_terrains),
    "rows": generator.num_rows,
    "difficulties": generator.row_difficulties,
    "size": tuple(generator.size),
  }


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


def _cube_width_reaches_the_grid() -> None:
  """Cube width is the cell side in meters and leaves the height alone."""
  fresh = walter_fs_privileged_teacher_env_cfg(play=False)
  stock = fresh.scene.terrain.terrain_generator.sub_terrains["random_grid"]
  overlay = default_overlay()
  if overlay["terrain"]["cube_width"] != stock.grid_width:
    raise SystemExit("Cube width default is not the cell side the builder uses.")
  overlay["terrain"]["cube_width"] = 0.8
  trained = walter_fs_privileged_teacher_env_cfg(play=False)
  apply_env(trained, overlay)
  play = walter_fs_privileged_teacher_env_cfg(play=True)
  apply_playback_terrain(play, overlay)
  for scene, label in ((trained, "Training"), (play, "Playback")):
    grid = scene.scene.terrain.terrain_generator.sub_terrains["random_grid"]
    if abs(grid.grid_width - 0.8) > 1e-9:
      raise SystemExit(f"{label} cube width is {grid.grid_width}.")
    if grid.grid_height_range != stock.grid_height_range:
      raise SystemExit(f"{label} cube width changed the height.")


def _terrace_shape(cfg) -> tuple:
  """Flight, landing, tread, and riser range on the terrace column."""
  stair = cfg.scene.terrain.terrain_generator.sub_terrains["terrace_stairs"]
  return (
    int(stair.flight_steps),
    float(stair.landing_m),
    float(stair.step_width),
    tuple(stair.step_height_range),
  )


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
    "terrace": _terrace_shape(cfg),
    "cube_width": cfg.scene.terrain.terrain_generator.sub_terrains["random_grid"].grid_width,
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
