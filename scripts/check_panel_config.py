"""Check the panel overlay against the teacher defaults.

Exits non-zero when a default drifts, a single edit leaks into another
field, or a bad run name is accepted.
"""

from __future__ import annotations

import inspect
import json
import tempfile

from datetime import datetime
from pathlib import Path

from walter_rl.assets.walter_fs.waist import WAIST_EFFORT_LIMIT, is_waist_actuator
from walter_rl.assets.walter_fs.walter_constants import (
  HIP_COMMAND_CLIP_BOTH,
  HIP_COMMAND_CLIP_FRONT,
  HIP_COMMAND_CLIP_REAR,
  KNEE_POSE_STIFFNESS,
  KNEE_VELOCITY_GAIN,
  WAIST_ACTION_SCALE,
  WALTER_FS_ARTICULATION,
)
from walter_rl.panel.overlay import (
  OverlayError,
  apply_debug_terrain,
  apply_env,
  apply_playback_commands,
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
  list_presets,
  load_preset,
  overlay_for_checkpoint,
  parse_overlay,
  read_active,
  read_preset,
  save_preset,
  write_active,
)
from walter_rl.tasks.velocity.config.walter_fs.action_spaces import (
  expand_action_std,
  install_action_space,
)
from walter_rl.rl.action_noise import (
  INIT_STD_HIP,
  INIT_STD_KNEE,
  INIT_STD_TUMBLE,
  INIT_STD_WAIST,
  INIT_STD_WHEEL,
  STD_FLOOR_HIP,
  STD_FLOOR_KNEE,
  STD_FLOOR_TUMBLE,
  STD_FLOOR_WAIST,
  STD_FLOOR_WHEEL,
  PerActionGaussianDistribution,
)
from walter_rl.rl.ppo import privileged_teacher_ppo_runner_cfg
from walter_rl.tasks.velocity.config.walter_fs.env_cfgs import (
  _TEACHER_SCAN_MAX_DISTANCE,
  _TEACHER_SCAN_OFFSET,
  _TEACHER_SCAN_ORIGIN_Z,
  _ANGULAR_VELOCITY_COMMAND_CEILING_RAD_S,
  _TRAIN_ANG_VEL_Z,
  _TRAIN_LIN_VEL_X,
  _VELOCITY_COMMAND_CEILING_M_S,
  TEACHER_FORWARD_TRACK_WEIGHT,
  TEACHER_YAW_TRACK_WEIGHT,
  walter_fs_privileged_teacher_env_cfg,
)
from walter_rl.tasks.velocity.mdp.knee_actions import (
  EqualKneeTumbleActionCfg,
  KneeTumbleActionCfg,
)
from walter_rl.tasks.velocity.mdp.teacher_schedule import cot_weight, schedule_phase


def main() -> None:
  """Assert defaults, a narrow edit, and run-name rejection."""
  _defaults_match_code()
  _scan_edit_reaches_the_sensor()
  _edit_changes_only_its_fields()
  _bad_names_rejected()
  _whole_panel_presets()
  _saved_layout_restores_joint_position()
  _old_overlay_omits_heading()
  _randomization_switch_removes_draws()
  _knee_velocity_space()
  _equal_tumble_space()
  _waist_space()
  _legacy_layout_is_sin_tumble()
  _privileged_actor_input()
  _unknown_action_space_rejected()
  _velocity_ceiling_reaches_the_command()
  _angular_velocity_ceiling_reaches_the_command()
  _reward_scales_reach_the_rewards()
  _old_t_pose_scale_migrates()
  _action_std_matches_the_scheme()
  _tumble_threshold_and_std_floors()
  _std_floor_clamps_on_update()
  _playback_uses_the_armed_terrain()
  _playback_uses_the_armed_commands()
  _stair_height_reaches_training_playback_and_debug()
  _terrace_reaches_training_and_playback()
  _barriers_reach_training_and_playback()
  _cube_width_reaches_the_grid()
  _wave_scale_reaches_the_grid()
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
  init_std = list(agent["actor"]["distribution_cfg"]["init_std"])
  std_min = list(agent["actor"]["distribution_cfg"]["std_min"])
  expected_init, expected_floor = _std_pair("sin_tumble")
  if init_std != expected_init or std_min != expected_floor:
    raise SystemExit(f"Built-in action std is {init_std} / {std_min}.")
  if len(init_std) != 11 or init_std[8] != INIT_STD_TUMBLE or std_min[8] != STD_FLOOR_TUMBLE:
    raise SystemExit("Built-in action std is not the 11-D tumble vector.")
  apply_ppo(agent, overlay)
  if agent["algorithm"]["learning_rate"] != rate:
    raise SystemExit("Default overlay changed the learning rate.")
  distribution = agent["actor"]["distribution_cfg"]
  if distribution["init_std"] != init_std or distribution["std_min"] != std_min:
    raise SystemExit(
      "Default overlay changed init_std or std_min: "
      f"{distribution['init_std']} / {distribution['std_min']}."
    )
  if layout_fingerprint(overlay) != layout_fingerprint(default_overlay()):
    raise SystemExit("Layout fingerprint is not stable.")
  if layout_fingerprint(overlay).get("action_space") != "sin_tumble":
    raise SystemExit("Default layout is not the 11-D action space.")
  if "waist_pos" in cfg.observations["proprio"].terms:
    raise SystemExit("Default overlay added a waist observation.")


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
  """The privileged grid matches these numbers and stays centered on the front body."""
  scan = _scan(cfg)
  pattern = scan.pattern
  if tuple(pattern.size) != (length, width) or pattern.resolution != resolution:
    raise SystemExit(
      f"Height scan is {pattern.size} at {pattern.resolution}, "
      f"expected {(length, width)} at {resolution}."
    )
  if pattern.offset != _TEACHER_SCAN_OFFSET:
    raise SystemExit(
      f"Height scan center is {pattern.offset}, expected {_TEACHER_SCAN_OFFSET}."
    )
  if float(getattr(pattern, "offset_z", 0.0)) != _TEACHER_SCAN_ORIGIN_Z:
    raise SystemExit(
      f"Height scan origin z is {getattr(pattern, 'offset_z', None)}, "
      f"expected {_TEACHER_SCAN_ORIGIN_Z}."
    )
  frame = scan.frame
  frame_type = getattr(frame, "type", None)
  frame_name = getattr(frame, "name", None)
  if frame_type != "body" or frame_name != "back_torso":
    raise SystemExit(
      f"Height scan frame is {frame}, expected body back_torso."
    )
  if float(scan.max_distance) != _TEACHER_SCAN_MAX_DISTANCE:
    raise SystemExit(
      f"Height scan max distance is {scan.max_distance}, "
      f"expected {_TEACHER_SCAN_MAX_DISTANCE}."
    )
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


def _whole_panel_presets() -> None:
  """A preset stores every tab, and a hover read leaves the armed file alone."""
  with tempfile.TemporaryDirectory() as raw:
    root = Path(raw)
    armed = default_overlay()
    armed["observations"]["terms"]["command"]["enabled"] = False
    armed["observations"]["terms"]["joint_pos"]["enabled"] = True
    write_active(root, parse_overlay(armed))
    _assert_preset_round_trip(root)
    _assert_legacy_preset_merge(root)


def _assert_preset_round_trip(root: Path) -> None:
  """Save and load replace the whole overlay. Preview does not write it."""
  saved = default_overlay()
  saved["rewards"]["track_linear_velocity"]["weight"] = 4.5
  saved["hyperparams"]["learning_rate"] = 0.0002
  name = save_preset(root, "round_trip", saved)
  if name != "round_trip":
    raise SystemExit("A typed whole-panel preset name was replaced.")
  current = default_overlay()
  current["rewards"]["track_linear_velocity"]["weight"] = 1.0
  write_active(root, parse_overlay(current))
  before = (root / "logs/panel/active.json").read_text()
  preview = read_preset(root, "round_trip")
  if preview["rewards"]["track_linear_velocity"]["weight"] != 4.5:
    raise SystemExit("Preview did not return the saved reward weight.")
  if preview["hyperparams"]["learning_rate"] != 0.0002:
    raise SystemExit("Preview did not return the saved learning rate.")
  if (root / "logs/panel/active.json").read_text() != before:
    raise SystemExit("Preview wrote the armed overlay.")
  loaded = load_preset(root, "round_trip")
  armed, _warning = read_active(root)
  if loaded != armed:
    raise SystemExit("Load did not arm the saved overlay.")
  if armed["rewards"]["track_linear_velocity"]["weight"] != 4.5:
    raise SystemExit("Load left the previous reward weight in place.")
  if armed["hyperparams"]["learning_rate"] != 0.0002:
    raise SystemExit("Load left the previous learning rate in place.")


def _assert_legacy_preset_merge(root: Path) -> None:
  """Old per-tab files merge by name, and missing tabs come from the armed overlay."""
  armed = default_overlay()
  armed["observations"]["terms"]["command"]["enabled"] = False
  armed["observations"]["terms"]["joint_pos"]["enabled"] = True
  write_active(root, parse_overlay(armed))
  armed, _warning = read_active(root)
  rewards = dict(armed["rewards"])
  rewards["track_linear_velocity"] = dict(rewards["track_linear_velocity"])
  rewards["track_linear_velocity"]["weight"] = 7.25
  folder = root / "logs/panel/presets/rewards"
  folder.mkdir(parents=True, exist_ok=True)
  (folder / "legacy_partial.json").write_text(json.dumps(rewards, indent=2) + "\n")
  names = list_presets(root)
  if "legacy_partial" not in names:
    raise SystemExit("A leftover per-tab preset was not migrated.")
  merged = read_preset(root, "legacy_partial")
  if merged["rewards"]["track_linear_velocity"]["weight"] != 7.25:
    raise SystemExit("Migration did not keep the saved rewards tab.")
  if merged["observations"]["terms"]["joint_pos"]["enabled"] is not True:
    raise SystemExit("Migration did not fill a missing tab from the armed overlay.")
  if merged["observations"]["terms"]["command"]["enabled"] is not False:
    raise SystemExit("Migration replaced a missing observation tab with the code default.")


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


def _old_overlay_omits_heading() -> None:
  """A checkpoint saved before heading sincos keeps that observation off."""
  import json

  trained = default_overlay()
  trained["observations"]["terms"]["heading_sincos"]["enabled"] = False
  fingerprint = layout_fingerprint(trained)
  if any(item["id"] == "heading_sincos" for item in fingerprint["terms"]):
    raise SystemExit("A disabled heading term was stored in the layout.")
  saved = default_overlay()
  saved["observations"]["terms"].pop("heading_sincos")
  path = _write_layout(fingerprint)
  (path.parent / "overlay.json").write_text(json.dumps(saved))
  restored = overlay_for_checkpoint(path)
  if restored is None or restored["observations"]["terms"]["heading_sincos"]["enabled"]:
    raise SystemExit("An older checkpoint gained the heading observation.")
  cfg = walter_fs_privileged_teacher_env_cfg(play=True)
  apply_policy_shape(cfg, restored)
  if "heading_sincos" in cfg.observations["proprio"].terms:
    raise SystemExit("Playback installed heading on an older checkpoint.")
  fresh = walter_fs_privileged_teacher_env_cfg(play=False)
  if tuple(fresh.observations["proprio"].terms)[:2] != ("command", "heading_sincos"):
    raise SystemExit(f"Heading observation is {tuple(fresh.observations['proprio'].terms)[:3]}.")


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
  _expect_hip_clip(cfg, both_directions=False)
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


def _equal_tumble_space() -> None:
  """11-D+ keeps the 11-wide vector and swaps only the tumble control law."""
  overlay = default_overlay()
  overlay["simulation"]["action_space"] = "sin_tumble_plus"
  overlay["simulation"]["knee_action_scale"] = 7.0
  overlay["simulation"]["knee_position_gain"] = 90.0
  cfg = walter_fs_privileged_teacher_env_cfg(play=False)
  forward = cfg.rewards["track_linear_velocity"].weight
  apply_env(cfg, overlay)
  expected = ("hip_pos", "knee_pos", "knee_tumble", "wheel_vel")
  if tuple(cfg.actions) != expected:
    raise SystemExit(f"11-D+ actions are {tuple(cfg.actions)}.")
  if not isinstance(cfg.actions["knee_tumble"], EqualKneeTumbleActionCfg):
    raise SystemExit("11-D+ did not install the shared-angle tumble.")
  _expect_hip_clip(cfg, both_directions=True)
  if float(cfg.actions["knee_tumble"].scale) != 7.0:
    raise SystemExit("Knee scale was not written onto the shared-angle tumble.")
  if _knee_servo(cfg)[0] != 90.0:
    raise SystemExit("11-D+ did not keep the knee position gain.")
  if cfg.rewards["track_linear_velocity"].weight != forward:
    raise SystemExit("11-D+ moved a reward weight.")
  agent = privileged_teacher_ppo_runner_cfg(max_iterations=1)
  apply_ppo(agent, overlay)
  init_std, std_min = _std_pair("sin_tumble_plus")
  distribution = agent["actor"]["distribution_cfg"]
  if distribution["init_std"] != init_std or distribution["std_min"] != std_min:
    raise SystemExit(f"11-D+ action std is {distribution['init_std']}.")
  if len(init_std) != 11 or init_std != _std_pair("sin_tumble")[0]:
    raise SystemExit("11-D+ std vector does not match the 11-D controller.")
  install_action_space(cfg, "sin_tumble_plus")
  if not isinstance(cfg.actions["knee_tumble"], EqualKneeTumbleActionCfg):
    raise SystemExit("A second 11-D+ install dropped the shared-angle tumble.")
  if _knee_servo(cfg)[0] != KNEE_POSE_STIFFNESS:
    raise SystemExit("A second install without the overlay changed knee stiffness.")
  play = walter_fs_privileged_teacher_env_cfg(play=True)
  apply_policy_shape(play, overlay)
  if not isinstance(play.actions["knee_tumble"], EqualKneeTumbleActionCfg):
    raise SystemExit("Playback did not install the shared-angle tumble.")
  _expect_hip_clip(play, both_directions=True)
  if _knee_servo(play)[0] != 90.0 or float(play.actions["knee_tumble"].scale) != 7.0:
    raise SystemExit("Playback did not keep the 11-D+ knee gain and scale.")
  install_action_space(cfg, "sin_tumble")
  if not isinstance(cfg.actions["knee_tumble"], KneeTumbleActionCfg):
    raise SystemExit("Returning to 11-D kept the shared-angle tumble.")
  if type(cfg.actions["knee_tumble"]) is not KneeTumbleActionCfg:
    raise SystemExit("Returning to 11-D left a tumble subclass in place.")
  _expect_hip_clip(cfg, both_directions=False)


def _waist_space() -> None:
  """12-D frees the waist, maps ±1 to ±π/4, and a later 11-D install locks it again."""
  overlay = default_overlay()
  overlay["simulation"]["action_space"] = "waist"
  overlay["simulation"]["waist_stiffness"] = 321.0
  overlay["simulation"]["waist_damping"] = 17.0
  overlay["hyperparams"]["init_std_waist"] = 0.22
  cfg = walter_fs_privileged_teacher_env_cfg(play=False)
  forward = cfg.rewards["track_linear_velocity"].weight
  apply_env(cfg, overlay)
  expected = ("hip_pos", "knee_pos", "knee_tumble", "waist_pos", "wheel_vel")
  if tuple(cfg.actions) != expected:
    raise SystemExit(f"waist actions are {tuple(cfg.actions)}.")
  if type(cfg.actions["knee_tumble"]) is not EqualKneeTumbleActionCfg:
    raise SystemExit("The waist scheme is not using the shared-angle tumble.")
  _expect_hip_clip(cfg, both_directions=False)
  if abs(float(cfg.actions["waist_pos"].scale) - WAIST_ACTION_SCALE) > 1e-9:
    raise SystemExit("Waist scale is not π/4.")
  if cfg.actions["waist_pos"].clip != {"waist": (-WAIST_ACTION_SCALE, WAIST_ACTION_SCALE)}:
    raise SystemExit(f"Waist clip is {cfg.actions['waist_pos'].clip}.")
  if _knee_servo(cfg)[0] != KNEE_POSE_STIFFNESS:
    raise SystemExit("The waist scheme changed knee stiffness.")
  if cfg.rewards["track_linear_velocity"].weight != forward:
    raise SystemExit("The waist scheme moved a reward weight.")
  stiffness, damping = _waist_servo(cfg)
  if stiffness != 321.0 or damping != 17.0:
    raise SystemExit(f"Waist servo is {stiffness}, {damping}.")
  if _waist_actuator_count(cfg) != 1:
    raise SystemExit("The waist scheme did not install one waist servo.")
  _expect_commanded_spec(cfg)
  terms = tuple(cfg.observations["proprio"].terms)
  action_at = terms.index("actions")
  if terms[action_at - 2:action_at] != ("waist_pos", "waist_vel"):
    raise SystemExit(f"Waist observations are {terms}.")
  _expect_attitude_body(cfg, "front_torso")
  install_action_space(cfg, "waist")
  if _waist_actuator_count(cfg) != 1 or tuple(cfg.actions) != expected:
    raise SystemExit("A second waist install changed the plant.")
  agent = privileged_teacher_ppo_runner_cfg(max_iterations=1)
  apply_ppo(agent, overlay)
  init_std = agent["actor"]["distribution_cfg"]["init_std"]
  std_min = agent["actor"]["distribution_cfg"]["std_min"]
  if len(init_std) != 12 or init_std[9] != 0.22 or init_std[10] != INIT_STD_WHEEL:
    raise SystemExit(f"waist action std is {init_std}.")
  if std_min[8] != STD_FLOOR_TUMBLE or std_min[9] != STD_FLOOR_WAIST:
    raise SystemExit(f"waist action floor is {std_min}.")
  if INIT_STD_WAIST == 0.22:
    raise SystemExit("The waist std check used the code default instead of the overlay.")
  play = walter_fs_privileged_teacher_env_cfg(play=True)
  apply_policy_shape(play, overlay)
  if tuple(play.actions) != expected or _waist_servo(play) != (321.0, 17.0):
    raise SystemExit("Playback did not install the checkpoint's waist scheme.")
  _expect_attitude_body(play, "front_torso")
  install_action_space(cfg, "sin_tumble")
  if tuple(cfg.actions) != ("hip_pos", "knee_pos", "knee_tumble", "wheel_vel"):
    raise SystemExit(f"Returning to 11-D left {tuple(cfg.actions)}.")
  if _waist_actuator_count(cfg) != 0:
    raise SystemExit("Returning to 11-D kept the waist servo.")
  if "waist_pos" in cfg.observations["proprio"].terms or "waist_vel" in cfg.observations["proprio"].terms:
    raise SystemExit("Returning to 11-D kept the waist observations.")
  _expect_attitude_body(cfg, None)
  _expect_locked_spec(cfg)


def _waist_servo(cfg) -> tuple[float, float]:
  """Stiffness and damping of the installed waist position servo."""
  for actuator in cfg.scene.entities["robot"].articulation.actuators:
    if is_waist_actuator(actuator):
      return float(actuator.stiffness), float(actuator.damping)
  raise SystemExit("No waist servo is installed.")


def _waist_actuator_count(cfg) -> int:
  """How many actuators target the waist hinge."""
  actuators = cfg.scene.entities["robot"].articulation.actuators
  return sum(1 for actuator in actuators if is_waist_actuator(actuator))


def _expect_commanded_spec(cfg) -> None:
  """The 12-D spec has no equality and a hard stop outside ±π/4."""
  spec = cfg.scene.entities["robot"].spec_fn()
  if any(equality.name == "waist_fixed" for equality in spec.equalities):
    raise SystemExit("The waist scheme kept the lock equality.")
  joint = next(joint for joint in spec.joints if joint.name == "waist")
  half = WAIST_ACTION_SCALE / WALTER_FS_ARTICULATION.soft_joint_pos_limit_factor
  if abs(float(joint.range[1]) - half) > 1e-6 or abs(float(joint.range[0]) + half) > 1e-6:
    raise SystemExit(f"Waist range is {joint.range}.")
  if float(joint.stiffness[0]) != 0.0:
    raise SystemExit("The commanded waist kept its passive spring.")
  if WAIST_EFFORT_LIMIT <= 0.0:
    raise SystemExit("Waist effort limit is not positive.")


def _expect_attitude_body(cfg, front: str | None) -> None:
  """12-D reads gravity and roll on the front torso. Locked schemes use the rear."""
  gravity = cfg.observations["proprio"].terms["projected_gravity"].params["asset_cfg"]
  upright = cfg.rewards["upright"].params["asset_cfg"]
  roll = cfg.rewards["body_roll_l2"].params["asset_cfg"]
  metric = cfg.metrics["body_roll_l2"].params["asset_cfg"]
  if front is None:
    if gravity.body_names is not None or roll.body_names is not None or metric.body_names is not None:
      raise SystemExit("A locked scheme left attitude on a named torso.")
    if upright.body_names != ("back_torso",):
      raise SystemExit(f"Locked upright body is {upright.body_names}.")
    return
  expected = (front,)
  if gravity.body_names != expected or upright.body_names != expected:
    raise SystemExit(f"12-D gravity/upright bodies are {gravity.body_names}, {upright.body_names}.")
  if roll.body_names != expected or metric.body_names != expected:
    raise SystemExit(f"12-D roll bodies are {roll.body_names}, {metric.body_names}.")


def _expect_locked_spec(cfg) -> None:
  """The 11-D spec holds the waist at zero."""
  spec = cfg.scene.entities["robot"].spec_fn()
  if not any(equality.name == "waist_fixed" for equality in spec.equalities):
    raise SystemExit("Returning to 11-D dropped the waist equality.")


def _action_std_matches_the_scheme() -> None:
  """A knee-velocity overlay writes 10 stds and drops the tumble floor."""
  overlay = default_overlay()
  overlay["simulation"]["action_space"] = "knee_velocity"
  agent = privileged_teacher_ppo_runner_cfg(max_iterations=1)
  apply_ppo(agent, overlay)
  distribution = agent["actor"]["distribution_cfg"]
  init_std = distribution["init_std"]
  std_min = distribution["std_min"]
  expected_init, expected_floor = _std_pair("knee_velocity")
  if init_std != expected_init or std_min != expected_floor:
    raise SystemExit(f"knee_velocity action std is {init_std} / {std_min}.")
  if len(init_std) != 10 or len(std_min) != 10:
    raise SystemExit("knee_velocity action std is not 10-D.")
  if STD_FLOOR_TUMBLE in std_min or INIT_STD_TUMBLE in init_std:
    raise SystemExit("knee_velocity kept a tumble std entry.")


def _tumble_threshold_and_std_floors() -> None:
  """The Simulation threshold and the indented floors reach the live config."""
  overlay = default_overlay()
  overlay["simulation"]["knee_tumble_threshold"] = 1.4
  overlay["hyperparams"]["std_floor_hip"] = 0.08
  overlay["hyperparams"]["std_floor_tumble"] = 0.2
  cfg = walter_fs_privileged_teacher_env_cfg(play=False)
  apply_env(cfg, overlay)
  tumble = cfg.actions["knee_tumble"]
  if float(tumble.threshold) != 1.4 or float(tumble.hysteresis) != 0.5:
    raise SystemExit(
      f"Tumble threshold is {tumble.threshold}, hysteresis {tumble.hysteresis}."
    )
  play = walter_fs_privileged_teacher_env_cfg(play=True)
  apply_policy_shape(play, overlay)
  if float(play.actions["knee_tumble"].threshold) != 1.4:
    raise SystemExit("Playback did not restore the knee tumble threshold.")
  agent = privileged_teacher_ppo_runner_cfg(max_iterations=1)
  apply_ppo(agent, overlay)
  std_min = agent["actor"]["distribution_cfg"]["std_min"]
  if std_min[:4] != [0.08, 0.08, 0.08, 0.08] or std_min[8] != 0.2:
    raise SystemExit(f"Action floors are {std_min}.")
  if std_min[4:8] != [STD_FLOOR_KNEE] * 4 or std_min[9:] != [STD_FLOOR_WHEEL] * 2:
    raise SystemExit(f"An unedited floor moved: {std_min}.")
  low = default_overlay()
  low["simulation"]["knee_tumble_threshold"] = 0.2
  cfg = walter_fs_privileged_teacher_env_cfg(play=False)
  apply_env(cfg, low)
  tumble = cfg.actions["knee_tumble"]
  if float(tumble.threshold) != 0.2 or float(tumble.hysteresis) != 0.0:
    raise SystemExit("A threshold under the old hysteresis was not accepted.")
  dropped = default_overlay()
  dropped["simulation"]["action_space"] = "knee_velocity"
  dropped["simulation"]["knee_tumble_threshold"] = 1.4
  cfg = walter_fs_privileged_teacher_env_cfg(play=False)
  apply_env(cfg, dropped)
  if "knee_tumble" in cfg.actions:
    raise SystemExit("10-D kept a tumble term for the threshold.")


def _std_floor_clamps_on_update() -> None:
  """A std below its floor is clamped. A larger one is left alone."""
  import torch

  dist = PerActionGaussianDistribution(
    3,
    init_std=[0.3, 0.4, 0.5],
    std_min=[0.05, 0.05, 0.15],
  )
  with torch.no_grad():
    dist.std_param.copy_(torch.tensor([0.01, 0.4, 0.2]))
  dist.update(torch.zeros(2, 3))
  expected = torch.tensor([0.05, 0.4, 0.2])
  if not torch.allclose(dist.std, expected):
    raise SystemExit(f"Clamped std is {dist.std.detach().tolist()}, expected {expected.tolist()}.")
  if "std_floor" in dist.state_dict() or "std_param" not in dist.state_dict():
    raise SystemExit("The std floor was saved, or std_param is missing.")
  try:
    PerActionGaussianDistribution(3, init_std=[0.3, 0.4], std_min=[0.05, 0.05, 0.15])
  except ValueError:
    return
  raise SystemExit("A short init_std was accepted.")


def _std_pair(space_id: str) -> tuple[list[float], list[float]]:
  """Initial std and floors for ``space_id`` from the shared constants."""
  initial = expand_action_std(
    space_id, INIT_STD_HIP, INIT_STD_KNEE, INIT_STD_TUMBLE, INIT_STD_WAIST, INIT_STD_WHEEL,
  )
  floors = expand_action_std(
    space_id,
    STD_FLOOR_HIP,
    STD_FLOOR_KNEE,
    STD_FLOOR_TUMBLE,
    STD_FLOOR_WAIST,
    STD_FLOOR_WHEEL,
  )
  return initial, floors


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
    _capped_span,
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
  low, high = _capped_span(-1.0, 1.0, torch.tensor([1.0, 0.2]))
  torch.manual_seed(0)
  drawn = _sample_span(torch.empty(2), low, high, 1.0)
  if float(drawn[0].abs()) > 1.0 + 1e-5 or float(drawn[1].abs()) > 0.2 + 1e-5:
    raise SystemExit(f"A ceiling did not contain the draw: {drawn.tolist()}.")


def _angular_velocity_ceiling_reaches_the_command() -> None:
  """A stair yaw ceiling cuts that column and leaves the yaw range and flat cap."""
  overlay = default_overlay()
  overlay["terrain"]["angular_velocity_ceiling"]["pyramid_stairs"] = 0.25
  overlay["terrain"]["angular_velocity_ceiling"]["flat"] = 1.5
  cfg = walter_fs_privileged_teacher_env_cfg(play=False)
  apply_env(cfg, overlay)
  ceilings = cfg.commands["twist"].ang_vel_z_ceiling
  if ceilings["pyramid_stairs"] != 0.25 or ceilings["flat"] != 1.5:
    raise SystemExit(f"Angular velocity ceilings are {ceilings}.")
  if ceilings["wave"] != _ANGULAR_VELOCITY_COMMAND_CEILING_RAD_S:
    raise SystemExit("Wave yaw ceiling changed when only flat and stairs were edited.")
  if cfg.commands["twist"].ranges.ang_vel_z != _TRAIN_ANG_VEL_Z:
    raise SystemExit("A terrain yaw ceiling changed the yaw command range.")
  if cfg.commands["twist"].lin_vel_x_ceiling["flat"] != _VELOCITY_COMMAND_CEILING_M_S:
    raise SystemExit("A yaw ceiling changed the forward ceiling.")


def _reward_scales_reach_the_rewards() -> None:
  """A listed reward takes its column scales, and an added reward can join."""
  overlay = default_overlay()
  for item in overlay["terrain"]["reward_scales"]:
    item["scales"]["flat"] = 1.0
    item["scales"]["wave"] = 0.5
  overlay["terrain"]["reward_scales"].append({
    "reward": "upright",
    "scales": {name: 1.0 for name in overlay["terrain"]["columns"]},
  })
  cfg = walter_fs_privileged_teacher_env_cfg(play=False)
  apply_env(cfg, overlay)
  for name in ("hip_pose", "shin_level"):
    scales = cfg.rewards[name].params["terrain_scale"]
    if scales["flat"] != 1.0 or scales["wave"] != 0.5:
      raise SystemExit(f"{name} terrain scales are {scales}.")
    if scales["pyramid_stairs"] != 0.0:
      raise SystemExit(f"{name} changed a column that was left at 0.")
  if cfg.rewards["upright"].params["terrain_scale"]["flat"] != 1.0:
    raise SystemExit("An added reward did not take its terrain scale.")
  play = walter_fs_privileged_teacher_env_cfg(play=True)
  apply_playback_terrain(play, overlay)
  if play.rewards["hip_pose"].params["terrain_scale"]["flat"] != 1.0:
    raise SystemExit("Playback did not take the flat hip-pose scale.")
  removed = default_overlay()
  removed["terrain"]["reward_scales"] = [
    item for item in removed["terrain"]["reward_scales"] if item["reward"] != "hip_pose"
  ]
  bare = walter_fs_privileged_teacher_env_cfg(play=False)
  apply_env(bare, removed)
  if "terrain_scale" in bare.rewards["hip_pose"].params:
    raise SystemExit("Removing hip pose left a terrain scale on that reward.")
  try:
    bad = default_overlay()
    bad["terrain"]["reward_scales"] = [{"reward": "not_a_reward", "scales": {}}]
    parse_overlay(bad)
  except OverlayError:
    pass
  else:
    raise SystemExit("An unknown terrain reward scale was accepted.")


def _old_t_pose_scale_migrates() -> None:
  """An overlay with the old shared T-pose scale becomes hip and shin scales."""
  overlay = default_overlay()
  overlay["terrain"].pop("reward_scales")
  overlay["terrain"]["t_pose_reward_scale"] = {
    name: 0.0 for name in overlay["terrain"]["columns"]
  }
  overlay["terrain"]["t_pose_reward_scale"]["flat"] = 2.0
  parsed = parse_overlay(overlay)
  listed = {item["reward"]: item["scales"] for item in parsed["terrain"]["reward_scales"]}
  if listed["hip_pose"]["flat"] != 2.0 or listed["shin_level"]["flat"] != 2.0:
    raise SystemExit(f"Old T-pose scales did not migrate: {listed}.")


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


def _playback_uses_the_armed_commands() -> None:
  """Playback copies the Simulation command sampler and leaves timing alone."""
  cfg = walter_fs_privileged_teacher_env_cfg(play=True, task="flat")
  before = _command_snapshot(cfg)
  apply_playback_commands(cfg, default_overlay())
  if _command_snapshot(cfg) != before:
    raise SystemExit("Default overlay changed the playback command.")
  overlay = default_overlay()
  overlay["simulation"]["lin_vel_x"] = [0.2, 0.8]
  overlay["simulation"]["ang_vel_z"] = [-0.4, 0.4]
  overlay["simulation"]["standing_fraction"] = 0.4
  overlay["simulation"]["standing_yaw_fraction"] = 0.1
  overlay["simulation"]["heading_fraction"] = 0.2
  overlay["simulation"]["forward_fraction"] = 0.3
  overlay["simulation"]["command_interval"] = [12, 14]
  overlay["simulation"]["episode_length_s"] = 12.0
  overlay["simulation"]["control_hz"] = 25
  apply_playback_commands(cfg, overlay)
  played = _command_snapshot(cfg)
  expected = {
    "lin_vel_x": (0.2, 0.8),
    "ang_vel_z": (-0.4, 0.4),
    "standing": 0.4,
    "standing_yaw": 0.1,
    "heading": 0.2,
    "forward": 0.3,
    "resample": (12.0, 14.0),
  }
  for name, value in expected.items():
    if played[name] != value:
      raise SystemExit(f"Playback {name} stayed {played[name]}.")
  if played["episode"] != before["episode"] or played["decimation"] != before["decimation"]:
    raise SystemExit("Playback command apply changed episode length or control rate.")
  course = walter_fs_privileged_teacher_env_cfg(play=True, task="course")
  pinned = _command_snapshot(course)
  apply_playback_commands(course, overlay)
  if _command_snapshot(course) != pinned:
    raise SystemExit("Playback rewrote the pinned course command.")


def _command_snapshot(cfg) -> dict:
  """Command sampler fields playback is allowed to change, plus timing."""
  twist = cfg.commands["twist"]
  return {
    "lin_vel_x": tuple(twist.ranges.lin_vel_x),
    "ang_vel_z": tuple(twist.ranges.ang_vel_z),
    "standing": twist.rel_standing_envs,
    "standing_yaw": twist.standing_yaw_fraction,
    "heading": twist.rel_heading_envs,
    "forward": twist.rel_forward_envs,
    "resample": tuple(twist.resampling_time_range),
    "episode": cfg.episode_length_s,
    "decimation": cfg.decimation,
  }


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


def _stair_height_reaches_training_playback_and_debug() -> None:
  """The easiest inverse-stair riser is the low end of the terrain stair range."""
  overlay = default_overlay()
  fresh = walter_fs_privileged_teacher_env_cfg(play=True)
  before = _inverse_stair_range(fresh)
  apply_debug_terrain(fresh, overlay)
  if _inverse_stair_range(fresh) != before:
    raise SystemExit("Default terrain changed the debug stair range.")
  overlay["terrain"]["stair_height"] = [0.1, 0.22]
  trained = walter_fs_privileged_teacher_env_cfg(play=False)
  apply_env(trained, overlay)
  play = walter_fs_privileged_teacher_env_cfg(play=True)
  apply_playback_terrain(play, overlay)
  debug = walter_fs_privileged_teacher_env_cfg(play=True)
  apply_debug_terrain(debug, overlay)
  for scene, label in ((trained, "Training"), (play, "Playback"), (debug, "Debug")):
    if _inverse_stair_range(scene) != (0.1, 0.22):
      raise SystemExit(f"{label} inverse stairs are {_inverse_stair_range(scene)}.")
    border, climb = _easiest_inverse_risers(scene)
    if abs(border - 0.1) > 1e-6 or abs(climb - 0.1) > 1e-6:
      raise SystemExit(f"{label} easiest risers are border {border:.4f} m, climb {climb:.4f} m.")


def _inverse_stair_range(cfg) -> tuple[float, float]:
  """Configured min and max riser on the inverse-pyramid column."""
  stair = cfg.scene.terrain.terrain_generator.sub_terrains["pyramid_stairs_inv"]
  low, high = stair.step_height_range
  return (float(low), float(high))


def _easiest_inverse_risers(cfg) -> tuple[float, float]:
  """Drop off the border and the step up out of the pit, at row 0."""
  import mujoco
  import numpy as np

  generator = cfg.scene.terrain.terrain_generator
  stair = generator.sub_terrains["pyramid_stairs_inv"]
  difficulty = 0.0 if generator.row_difficulties is None else float(generator.row_difficulties[0])
  stair.size = tuple(generator.size)
  spec = mujoco.MjSpec()
  spec.worldbody.add_body(name="terrain")
  built = stair.function(difficulty, spec, np.random.default_rng(0))
  runs = _centerline_runs(spec, stair.size)
  border = runs[0][1] - runs[1][1]
  floor = next(top for x0, top, x1 in runs if x0 - 1e-6 <= built.origin[0] <= x1 + 1e-6)
  climb = next(top for x0, top, _x1 in runs if x0 > built.origin[0] + 1e-6 and abs(top - floor) > 1e-4)
  return border, climb - floor


def _centerline_runs(spec, size) -> list[tuple[float, float, float]]:
  """Constant-height spans along the tile centerline, from low x to high x."""
  import numpy as np

  samples = np.linspace(0.0, size[0], 4001)
  tops = np.full(samples.shape, -1e9)
  for geom in spec.body("terrain").geoms:
    cx, cy, cz = geom.pos
    hx, hy, hz = geom.size
    if abs(cy - size[1] / 2) > hy + 1e-6:
      continue
    covered = (samples >= cx - hx - 1e-9) & (samples <= cx + hx + 1e-9)
    tops[covered] = np.maximum(tops[covered], cz + hz)
  runs = []
  current = None
  for x, z in zip(samples, tops, strict=True):
    if current is None or abs(z - current[1]) > 1e-4:
      current = [float(x), float(z), float(x)]
      runs.append(current)
      continue
    current[2] = float(x)
  return [tuple(run) for run in runs]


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


def _barriers_reach_training_and_playback() -> None:
  """One 1 m box per row, panel heights in meters, and the column can turn off."""
  import mujoco
  import numpy as np

  from walter_rl.tasks.velocity.config.walter_fs.env_cfgs import TEACHER_BARRIER_HEIGHT_M
  from walter_rl.tasks.velocity.mdp.barriers import (
    BARRIER_DEPTH_M,
    BarrierCfg,
    barrier_center_x,
  )

  overlay = default_overlay()
  if overlay["terrain"]["columns"].get("barriers") is not True:
    raise SystemExit("The barriers column is missing from the terrain tab.")
  if tuple(overlay["terrain"]["barrier_heights"]) != TEACHER_BARRIER_HEIGHT_M:
    raise SystemExit("Default barrier heights drifted from the teacher constant.")
  cfg = BarrierCfg(proportion=1.0, terrain_name="barriers", height_m=TEACHER_BARRIER_HEIGHT_M)
  cfg.size = (8.0, 8.0)
  built = cfg.function(0.0, mujoco.MjSpec(), np.random.default_rng(0))
  boxes = [
    geom.geom for geom in built.geometries
    if geom.geom is not None and geom.geom.type == mujoco.mjtGeom.mjGEOM_BOX
    and geom.geom.size[2] < 0.2
  ]
  walls = [box for box in boxes if abs(float(box.size[0]) * 2.0 - BARRIER_DEPTH_M) < 1e-6]
  if len(walls) != 1:
    raise SystemExit(f"Row 0 built {len(walls)} barrier boxes.")
  wall = walls[0]
  if abs(float(wall.size[2]) * 2.0 - (TEACHER_BARRIER_HEIGHT_M[0] + 0.01)) > 1e-6:
    raise SystemExit(f"Row 0 barrier thickness is {float(wall.size[2]) * 2.0}.")
  center = barrier_center_x(8.0, cfg.border_width, BARRIER_DEPTH_M)
  if abs(float(wall.pos[0]) - center) > 1e-6:
    raise SystemExit(f"Barrier center is {wall.pos[0]}, expected {center}.")
  if built.origin[0] >= center - BARRIER_DEPTH_M * 0.5:
    raise SystemExit("Barrier spawn is not on the approach.")
  overlay["terrain"]["barrier_heights"] = [0.1] * 10
  trained = walter_fs_privileged_teacher_env_cfg(play=False)
  apply_env(trained, overlay)
  play = walter_fs_privileged_teacher_env_cfg(play=True)
  apply_playback_terrain(play, overlay)
  for scene, label in ((trained, "Training"), (play, "Playback")):
    heights = scene.scene.terrain.terrain_generator.sub_terrains["barriers"].height_m
    if tuple(heights) != (0.1,) * 10:
      raise SystemExit(f"{label} barrier heights are {heights}.")
    scales = scene.rewards["hip_pose"].params["terrain_scale"]
    if "barriers" not in scales:
      raise SystemExit(f"{label} hip-pose scales omit barriers.")
  overlay["terrain"]["columns"]["barriers"] = False
  apply_playback_terrain(play, overlay)
  if "barriers" in play.scene.terrain.terrain_generator.sub_terrains:
    raise SystemExit("Playback kept the barriers column after it was turned off.")
  stale = default_overlay()
  stale["terrain"]["reward_scales"].append({
    "reward": "upright",
    "scales": {name: 2.0 for name in stale["terrain"]["columns"] if name != "barriers"},
  })
  for item in stale["terrain"]["reward_scales"]:
    item["scales"].pop("barriers", None)
  parsed = parse_overlay(stale)
  listed = {item["reward"]: item["scales"] for item in parsed["terrain"]["reward_scales"]}
  if listed["hip_pose"]["barriers"] != 0.0 or listed["shin_level"]["barriers"] != 0.0:
    raise SystemExit("A missing barriers scale did not stay 0 for hip pose and shin level.")
  if listed["upright"]["barriers"] != 1.0:
    raise SystemExit("A missing barriers scale did not start at 1 for a listed reward.")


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


def _expect_hip_clip(cfg, both_directions: bool) -> None:
  """11-D+ hips span the stop. The other schemes stay outward-only."""
  clip = cfg.actions["hip_pos"].clip
  if both_directions:
    expected = {name: HIP_COMMAND_CLIP_BOTH for name in ("fl_hip", "fr_hip", "bl_hip", "br_hip")}
    detail = "11-D+ hip clip"
  else:
    expected = {
      "fl_hip": HIP_COMMAND_CLIP_FRONT,
      "fr_hip": HIP_COMMAND_CLIP_FRONT,
      "bl_hip": HIP_COMMAND_CLIP_REAR,
      "br_hip": HIP_COMMAND_CLIP_REAR,
    }
    detail = "outward hip clip"
  if clip != expected:
    raise SystemExit(f"{detail} is {clip}.")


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


def _wave_scale_reaches_the_grid() -> None:
  """Wave scale is the wavelength in meters and leaves amplitude alone."""
  fresh = walter_fs_privileged_teacher_env_cfg(play=False)
  stock = fresh.scene.terrain.terrain_generator.sub_terrains["wave"]
  overlay = default_overlay()
  if overlay["terrain"]["wave_scale"] != stock.wavelength:
    raise SystemExit("Wave scale default is not the wavelength the builder uses.")
  overlay["terrain"]["wave_scale"] = 3.0
  trained = walter_fs_privileged_teacher_env_cfg(play=False)
  apply_env(trained, overlay)
  play = walter_fs_privileged_teacher_env_cfg(play=True)
  apply_playback_terrain(play, overlay)
  for scene, label in ((trained, "Training"), (play, "Playback")):
    wave = scene.scene.terrain.terrain_generator.sub_terrains["wave"]
    if abs(wave.wavelength - 3.0) > 1e-9:
      raise SystemExit(f"{label} wave scale is {wave.wavelength}.")
    if wave.amplitude_range != stock.amplitude_range:
      raise SystemExit(f"{label} wave scale changed the amplitude.")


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
    "resample": tuple(cfg.commands["twist"].resampling_time_range),
    "velocity_ceiling": tuple(cfg.commands["twist"].lin_vel_x_ceiling.items()),
    "angular_velocity_ceiling": tuple(cfg.commands["twist"].ang_vel_z_ceiling.items()),
    "hip_pose_scale": tuple(cfg.rewards["hip_pose"].params["terrain_scale"].items()),
    "shin_level_scale": tuple(cfg.rewards["shin_level"].params["terrain_scale"].items()),
    "terrace": _terrace_shape(cfg),
    "barrier_heights": tuple(
      cfg.scene.terrain.terrain_generator.sub_terrains["barriers"].height_m
    ),
    "cube_width": cfg.scene.terrain.terrain_generator.sub_terrains["random_grid"].grid_width,
    "wave_scale": cfg.scene.terrain.terrain_generator.sub_terrains["wave"].wavelength,
    "wave_amplitude": tuple(
      cfg.scene.terrain.terrain_generator.sub_terrains["wave"].amplitude_range
    ),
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
