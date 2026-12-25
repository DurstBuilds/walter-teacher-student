"""Editable teacher settings and the JSON overlay that applies them.

The code defaults stay in the environment and PPO builders. A panel file
copies those numbers and, when training is launched with ``--config``,
writes them onto a freshly built config. Omit the file and nothing here runs.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import GridPatternCfg
from mjlab.terrains.config import box_random_grid
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from walter_rl.assets.walter_fs.waist import (
  HIP_SERVO_DAMPING,
  HIP_SERVO_STIFFNESS,
  WAIST_POSITION_GAIN,
  WAIST_VELOCITY_GAIN,
  is_waist_actuator,
  write_waist_servo,
)
from walter_rl.assets.walter_fs.walter_constants import (
  HIP_ACTION_SCALE,
  KNEE_POSE_STIFFNESS,
  KNEE_TUMBLE_THRESHOLD,
  KNEE_VELOCITY_ACTION_SCALE,
  KNEE_VELOCITY_GAIN,
  RIDE_HEIGHT_MAX,
  WHEEL_ACTION_SCALE,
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
  distribution_stds,
)
from walter_rl.rl.ppo import privileged_teacher_ppo_runner_cfg
from walter_rl.tasks.velocity.config.walter_fs.action_spaces import (
  ACTION_SPACES,
  DEFAULT_ACTION_SPACE,
  install_action_space,
  knee_stiffness,
  write_knee_servo,
)
from walter_rl.tasks.velocity.config.walter_fs.env_cfgs import (
  _ACTUATED_JOINTS,
  _COMMAND_DELAY_LAGS,
  _CUBE_FIELD_HEIGHT_SCALE,
  _CUBE_FIELD_WIDTH_M,
  _ANG_VEL_STD,
  _LIN_VEL_STD,
  _ROUGH_TRAIN_STAIR_HEIGHT,
  _TEACHER_CONTROL_HZ,
  _TEACHER_EFFORT_SCALE,
  _TEACHER_FRICTION,
  _TEACHER_HISTORY_S,
  _TEACHER_MASS_SCALE,
  _TEACHER_ROWS,
  _TEACHER_SCAN_LENGTH,
  _TEACHER_SCAN_OFFSET,
  _TEACHER_SCAN_ORIGIN_Z,
  _TEACHER_SCAN_RESOLUTION,
  _TEACHER_SCAN_WIDTH,
  _TEACHER_TILE_SIZE,
  _TRAIN_ANG_VEL_Z,
  _TRAIN_LIN_VEL_X,
  _ANGULAR_VELOCITY_COMMAND_CEILING_RAD_S,
  _VELOCITY_COMMAND_CEILING_M_S,
  _TRAIN_STANDING_PROB,
  _TRAIN_STANDING_YAW_FRACTION,
  _COMMAND_RESAMPLE_S,
  TEACHER_ACTION_RATE_WEIGHT,
  TEACHER_BACKWARD_PITCH_WEIGHT,
  TEACHER_BODY_ROLL_WEIGHT,
  TEACHER_BARRIER_HEIGHT_M,
  TEACHER_BUMP_HEIGHT_R,
  TEACHER_CLIMB_PROGRESS_WEIGHT,
  TEACHER_COMBINED_TRACK_WEIGHT,
  TEACHER_COT_WEIGHT,
  TEACHER_FLAT_TUMBLE_WEIGHT,
  TEACHER_FORWARD_TRACK_WEIGHT,
  TEACHER_HEADING_WEIGHT,
  TEACHER_HIP_INWARD_WEIGHT,
  TEACHER_HIP_POSE_WEIGHT,
  TEACHER_LIMB_TORQUE_WEIGHT,
  TEACHER_PREDICTIVE_TUMBLE_WEIGHT,
  TEACHER_REVERSE_HACKING_WEIGHT,
  TEACHER_RIDE_HEIGHT_WEIGHT,
  TEACHER_ROLL_PITCH_WEIGHT,
  TEACHER_SHIN_LEVEL_WEIGHT,
  TEACHER_T_POSE_REWARD_SCALE,
  TEACHER_SLIP_WEIGHT,
  TEACHER_STAND_STILL_WEIGHT,
  TEACHER_STUCK_WEIGHT,
  TEACHER_TORSO_CONTACT_FORCE_REF_N,
  TEACHER_TORSO_CONTACT_WEIGHT,
  TEACHER_TUMBLE_ACTION_RATE_WEIGHT,
  TEACHER_TUMBLE_SWITCH_WEIGHT,
  TEACHER_TUMBLE_WHEEL_SPEED_WEIGHT,
  TEACHER_UPRIGHT_WEIGHT,
  TEACHER_WHEEL_COLLISION_WEIGHT,
  TEACHER_WHEEL_CONTACT_WEIGHT,
  TEACHER_WAVE_SCALE_M,
  TEACHER_YAW_TRACK_WEIGHT,
)
from walter_rl.tasks.velocity.mdp import finite_joint_pos_rel
from walter_rl.tasks.velocity.mdp.rewards import (
  BACKWARD_PITCH_DEADZONE,
  unwrap_terrain_scale,
  wrap_terrain_scale,
  CLIMB_PROGRESS_MIN_HEIGHT,
  CLIMB_PROGRESS_SPEED,
  PREDICTIVE_TUMBLE_ACTION_CAP,
  PREDICTIVE_TUMBLE_STEP_RADII,
  TUMBLE_WHEEL_SPEED_STD,
)
from walter_rl.tasks.velocity.mdp.teacher_schedule import (
  DEFAULT_KNOTS,
  DEFAULT_SPEED_BUMP_UNLOCK,
  PHASE_A_END,
  knot_value,
)
from walter_rl.tasks.velocity.mdp.terrace_stairs import (
  TERRACE_FLIGHT_STEPS,
  TERRACE_LANDING_M,
  TERRACE_STEP_WIDTH_M,
)

_COT_TARGET = "rewards.cost_of_transport.weight"
_MAX_RAMPS = 16
_RAMP_HYPER_KEYS = (
  "learning_rate",
  "entropy_coef",
  "clip_param",
  "gamma",
  "lam",
  "epochs",
  "minibatches",
  "desired_kl",
  "save_interval",
)
_HYPER_ALG_ATTR = {
  "learning_rate": "learning_rate",
  "entropy_coef": "entropy_coef",
  "clip_param": "clip_param",
  "gamma": "gamma",
  "lam": "lam",
  "epochs": "num_learning_epochs",
  "minibatches": "num_mini_batches",
  "desired_kl": "desired_kl",
}
_REWARD_PARAM_KEYS = (
  "std",
  "lin_std",
  "ang_std",
  "target_height",
  "force_ref",
  "speed",
  "min_height",
  "step_radii",
  "action_cap",
  "deadzone",
)

_PPO = privileged_teacher_ppo_runner_cfg(max_iterations=1)
_RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
# A training folder is the date prefix plus a run name, so a preset can be longer.
_PRESET_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,74}$")
_PANEL_DIR = Path("logs/panel")
_ACTIVE_NAME = "active.json"
_LAUNCH_NAME = "launch.json"
_APPEARANCE_NAME = "appearance.json"
_APPEARANCE_THEMES = ("green", "light", "dark")
_APPEARANCE_BRIGHTNESS = 100.0
_APPEARANCE_FONT_SCALE = 100.0
_APPEARANCE_FONT_SCALE_MIN = 80.0
_APPEARANCE_FONT_SCALE_MAX = 140.0
_APPEARANCE_FONT_WEIGHTS = ("regular", "medium", "bold")
_LAUNCH_DEVICES = ("auto", "cuda:0", "cpu")
_LAUNCH_ENVS = 1024
_LAUNCH_UPDATES = 1000
_PRESET_DIR = "presets"
_LAYOUT_NAME = "layout.json"
_OVERLAY_NAME = "overlay.json"
_PRIVILEGED_ACTOR_LATENT = "latent"
_PRIVILEGED_ACTOR_RAW = "raw"
_ACTOR_INPUTS = (
  (_PRIVILEGED_ACTOR_LATENT, "Latent"),
  (_PRIVILEGED_ACTOR_RAW, "Raw"),
)
_LATENT_ACTOR_CLASS = "walter_rl.rl.privileged_actor:PrivilegedTeacherModel"
_RAW_ACTOR_CLASS = "MLPModel"
_ENCODER_ACTOR_KEYS = (
  "latent_dim",
  "encoder_hidden_dims",
  "proprio_group",
  "privileged_group",
)
_EXPERIMENT = Path("logs/rsl_rl/walter_fs_privileged_teacher")
_MISSING = object()
_RIDE_STD = 0.05
# Reward weights step by a thousandth. Motor torque stays finer: it lives near 1e-4.
_WEIGHT_STEP = 0.001
_REWARD_WEIGHT_LIMIT = 50.0
_WAVE_AMPLITUDE = (0.0, 0.12)
_EPISODE_LENGTH_S = 20.0
_PUSH = {
  "x": (-0.5, 0.5),
  "y": (-0.5, 0.5),
  "z": (-0.4, 0.4),
  "roll": (-0.52, 0.52),
  "pitch": (-0.52, 0.52),
  "yaw": (-0.78, 0.78),
}
_COM = {
  "com_x": (-0.025, 0.025),
  "com_y": (-0.025, 0.025),
  "com_z": (-0.03, 0.03),
}
_COLUMNS = (
  ("flat", "Flat"),
  ("wave", "Waves"),
  ("speed_bump_round", "Round bumps"),
  ("speed_bump_square", "Square bumps"),
  # The spawn is the center platform. The inverted pit is a climb out,
  # so that column is Stairs up. The pyramid starts on top, so leaving it
  # is Stairs down.
  ("pyramid_stairs_inv", "Stairs up"),
  ("pyramid_stairs", "Stairs down"),
  ("terrace_stairs", "Terraces"),
  ("random_rough", "Rough"),
  ("random_grid", "Cubes"),
  ("barriers", "Barriers"),
)
_TABS = (
  ("rewards", "REWARDS"),
  ("curriculum", "CURRICULUM"),
  ("observations", "OBSERVATIONS"),
  ("randomization", "RANDOMIZATION"),
  ("terrain", "TERRAIN"),
  ("simulation", "SIMULATION"),
  ("hyperparams", "HYPERPARAMS"),
)
_TAB_IDS = tuple(tab_id for tab_id, _label in _TABS)


class OverlayError(Exception):
  """A training config or run name that should be rejected."""


@dataclass(frozen=True)
class _Term:
  """One observation the panel can turn on, with optional noise and history."""

  id: str
  label: str
  group: str
  enabled: bool = True
  noise: float | None = None
  history_s: float | None = None


_TERMS = (
  _Term("command", "Twist command", "proprio"),
  _Term("heading_sincos", "Heading sin cos", "proprio"),
  _Term("projected_gravity", "Projected gravity", "proprio"),
  _Term("base_ang_vel", "IMU gyro", "proprio", history_s=_TEACHER_HISTORY_S),
  _Term("hip_pos", "Hip position", "proprio"),
  _Term("knee_sincos", "Knee sin cos", "proprio"),
  _Term("joint_vel", "Joint velocity", "proprio", history_s=_TEACHER_HISTORY_S),
  _Term("motor_torques", "Motor torque", "proprio", history_s=_TEACHER_HISTORY_S),
  _Term("actions", "Last action", "proprio", history_s=_TEACHER_HISTORY_S),
  _Term("joint_pos", "Joint position", "proprio", enabled=False, history_s=0.0),
  _Term("base_lin_vel", "Body linear velocity", "privileged"),
  _Term("height_scan", "Height scan", "privileged"),
  _Term("wheel_contact_flags", "Wheel contact flags", "privileged"),
  _Term("wheel_contact_force", "Wheel contact force", "privileged"),
  _Term("physics_parameters", "Physics parameters", "privileged"),
)


@dataclass(frozen=True)
class Field:
  """One editable value, or a note that only the page displays."""

  path: tuple[str, ...]
  tab: str
  group: str
  label: str
  kind: str
  default: object = None
  low: float | None = None
  high: float | None = None
  step: float | None = None
  hint: str = ""
  term: str = ""
  role: str = ""
  count_min: int = 0
  count_max: int = 0
  whole: bool = False
  options: tuple[tuple[str, str], ...] = ()


def default_overlay() -> dict:
  """Return the teacher settings the code uses when no file is passed."""
  values: dict = {}
  for field in FIELDS:
    if field.path:
      _put(values, field.path, _copy(field.default))
  return values


def parse_overlay(payload: dict) -> dict:
  """Copy the defaults, then keep only known fields from ``payload``."""
  if not isinstance(payload, dict):
    raise OverlayError("Training config must be a JSON object.")
  payload = _migrate_legacy_curriculum(payload)
  payload = _migrate_t_pose_scales(payload)
  values = default_overlay()
  for field in FIELDS:
    if not field.path or field.kind == "note":
      continue
    found = _dig(payload, field.path)
    if found is _MISSING:
      continue
    _put(values, field.path, _validate(field, found))
  _check_relationships(values)
  return values


def panel_schema() -> dict:
  """Tabs and fields the page renders. Defaults match :func:`default_overlay`."""
  fields = []
  for field in FIELDS:
    item = {
      "tab": field.tab,
      "group": field.group,
      "label": field.label,
      "kind": field.kind,
      "hint": field.hint,
      "path": list(field.path),
    }
    if field.term:
      item["term"] = field.term
    if field.role:
      item["role"] = field.role
    if field.kind != "note":
      item["default"] = _copy(field.default)
    if field.low is not None:
      item["min"] = field.low
    if field.high is not None:
      item["max"] = field.high
    if field.step is not None:
      item["step"] = field.step
    if field.count_min:
      item["countMin"] = field.count_min
      item["countMax"] = field.count_max
    if field.whole:
      item["whole"] = True
    if field.options:
      item["options"] = [
        {"id": option_id, "label": label} for option_id, label in field.options
      ]
    fields.append(item)
  return {
    "tabs": [{"id": tab_id, "label": label} for tab_id, label in _TABS],
    "fields": fields,
    "ramp_targets": list(ramp_targets()),
    "reward_scale_targets": list(reward_scale_targets()),
  }


def reward_scale_targets() -> tuple[dict, ...]:
  """Reward weights that can take a per-terrain scale."""
  return tuple(
    {"id": field.path[1], "label": field.label}
    for field in FIELDS
    if field.path[:1] == ("rewards",) and len(field.path) == 3 and field.path[2] == "weight"
  )


def ramp_targets() -> tuple[dict, ...]:
  """Reward and hyperparam fields that can join the curriculum ramp."""
  return _RAMP_TARGETS


def scheduled_targets(overlay: dict) -> set[str]:
  """Target ids currently listed under ``curriculum.ramps``."""
  ramps = overlay.get("curriculum", {}).get("ramps", [])
  if not isinstance(ramps, list):
    return set()
  return {
    str(item["target"])
    for item in ramps
    if isinstance(item, dict) and "target" in item
  }


def apply_env(cfg, overlay: dict) -> None:
  """Write whitelisted overlay fields onto one freshly built teacher config."""
  _apply_rewards(cfg, overlay["rewards"])
  _apply_curriculum(cfg, overlay)
  _apply_randomization(cfg, overlay["randomization"])
  _apply_terrain(cfg, overlay["terrain"])
  _apply_simulation(cfg, overlay["simulation"])
  _apply_actuators(cfg, overlay)
  _apply_observations(cfg, overlay)


def apply_playback_commands(cfg, overlay: dict) -> None:
  """Write the armed Simulation command sampler onto a play scene.

  Forward speed, yaw rate, the resample window, and the standing, heading,
  and forward mixes come from the panel. Episode length, control rate, and
  action scales stay on the play config. A scene that freezes one command,
  including the course lane, keeps that pin.
  """
  if _command_is_pinned(cfg):
    return
  _apply_commands(cfg, overlay["simulation"])


def _command_is_pinned(cfg) -> bool:
  """True when the scene holds one command instead of resampling.

  The course lane draws once and keeps 1 m/s. Its resample window starts
  at 1e6 seconds. Training resamples every 10 to 15 seconds, so this stays false
  on every other play scene.
  """
  start, _end = cfg.commands["twist"].resampling_time_range
  return float(start) >= 1.0e6


def apply_playback_terrain(cfg, overlay: dict) -> None:
  """Write the armed teacher terrain onto a teacher play scene.

  Columns, tile size, and every scale match the Terrain tab. The grid then
  keeps three rows: the easiest, the middle, and the hardest of that
  curriculum. Those rows keep the difficulty they had in training, so a
  shorter grid does not rescale the middle. A reset still picks among the
  rows that remain. Flat, rough, stairs, and course stay as built, because
  those scenes are an explicit ground choice.
  """
  terrain = getattr(cfg.scene, "terrain", None)
  generator = None if terrain is None else terrain.terrain_generator
  if generator is None or "speed_bump_round" not in generator.sub_terrains:
    return
  _apply_terrain(cfg, overlay["terrain"])
  _keep_playback_levels(generator)


def _keep_playback_levels(generator) -> None:
  """Leave the easiest, middle, and hardest curriculum rows.

  A three-row grid would otherwise space difficulty at 0, 1/2, and 1.
  The middle row of a longer curriculum is not 1/2, so each kept row
  stores the difficulty it had when the full grid was built.
  """
  trained = int(generator.num_rows)
  indexes = _playback_level_indexes(trained)
  if indexes == tuple(range(trained)):
    return
  span = trained - 1
  generator.row_difficulties = tuple(index / span for index in indexes)
  generator.num_rows = len(indexes)


def _playback_level_indexes(num_rows: int) -> tuple[int, ...]:
  """Row indexes for the easiest, middle, and hardest levels.

  Three or fewer rows are already that set. A longer grid keeps row 0,
  the center row, and the last row. An even count has two center rows;
  the higher one is the middle.
  """
  if num_rows < 1:
    raise OverlayError(f"Curriculum rows must be positive. Got {num_rows}.")
  if num_rows <= 3:
    return tuple(range(num_rows))
  return (0, num_rows // 2, num_rows - 1)


def apply_playback_rewards(cfg, overlay: dict) -> None:
  """Write the armed reward weights onto a play or debug scene.

  The viewer bars show each term times its weight. Playback clears the
  curriculum, so the step event is pointed at these ramps and each scheduled
  reward starts at the schedule's value for iteration 0.
  """
  _apply_rewards(cfg, overlay["rewards"])
  if "cot_weight" not in cfg.events:
    return
  ramps = _overlay_ramps(overlay)
  steps = int(overlay["hyperparams"]["steps_per_env"])
  params = cfg.events["cot_weight"].params
  params["ramps"] = ramps
  params["steps_per_iter"] = steps
  _apply_reward_ramps(cfg, ramps, iteration=0)


def apply_debug_terrain(cfg, overlay: dict) -> None:
  """Write the armed teacher terrain onto the debug scene.

  Columns, tile size, and the stair range match training, and every
  difficulty row stays. The easiest inverse-stair riser is the low end of
  that range. A scene without the teacher grid is left as built.
  """
  terrain = getattr(cfg.scene, "terrain", None)
  generator = None if terrain is None else terrain.terrain_generator
  if generator is None or "speed_bump_round" not in generator.sub_terrains:
    return
  _apply_terrain(cfg, overlay["terrain"])


def apply_debug_servos(cfg, overlay: dict) -> None:
  """Write the armed action space, servo gains, action scales, and control rate.

  Command delay is cleared. Reset randomization stays as built. Terrain is
  applied by :func:`apply_debug_terrain`.
  """
  sim = overlay["simulation"]
  install_action_space(cfg, str(sim["action_space"]))
  patched = {"randomization": {"enabled": False}, "simulation": sim}
  _apply_actuators(cfg, patched)
  _apply_control_rate(cfg, int(sim["control_hz"]))
  _apply_action_scales(cfg, sim)


def apply_ppo(agent_cfg: dict, overlay: dict) -> None:
  """Write the hyperparameter tab and the privileged actor input onto a runner config."""
  hyper = overlay["hyperparams"]
  scheduled = {
    ramp["target"].removeprefix("hyperparams."): ramp
    for ramp in _overlay_ramps(overlay)
    if str(ramp["target"]).startswith("hyperparams.")
  }
  algo = agent_cfg["algorithm"]
  algo["learning_rate"] = float(_hyper_value(hyper, scheduled, "learning_rate"))
  algo["entropy_coef"] = float(_hyper_value(hyper, scheduled, "entropy_coef"))
  algo["clip_param"] = float(_hyper_value(hyper, scheduled, "clip_param"))
  algo["gamma"] = float(_hyper_value(hyper, scheduled, "gamma"))
  algo["lam"] = float(_hyper_value(hyper, scheduled, "lam"))
  algo["num_learning_epochs"] = int(_hyper_value(hyper, scheduled, "epochs"))
  algo["num_mini_batches"] = int(_hyper_value(hyper, scheduled, "minibatches"))
  algo["desired_kl"] = float(_hyper_value(hyper, scheduled, "desired_kl"))
  agent_cfg["num_steps_per_env"] = int(hyper["steps_per_env"])
  agent_cfg["save_interval"] = int(_hyper_value(hyper, scheduled, "save_interval"))
  agent_cfg["actor"]["hidden_dims"] = [int(value) for value in hyper["actor_hidden"]]
  agent_cfg["critic"]["hidden_dims"] = [int(value) for value in hyper["critic_hidden"]]
  agent_cfg["actor"]["encoder_hidden_dims"] = [int(value) for value in hyper["encoder_hidden"]]
  agent_cfg["actor"]["latent_dim"] = int(hyper["latent_dim"])
  _apply_action_std(agent_cfg, overlay)
  _apply_privileged_actor(agent_cfg, overlay["observations"]["privileged_actor"])


def _apply_action_std(agent_cfg: dict, overlay: dict) -> None:
  """Write per-channel initial stds and floors onto the actor.

  The Hyperparams numbers expand with the selected action space. A scheme
  with no tumble or waist channel drops that pair. These values are read
  when the actor is built and are not curriculum ramps.
  """
  hyper = overlay["hyperparams"]
  init_std, std_min = distribution_stds(
    str(overlay["simulation"]["action_space"]),
    float(hyper["init_std_hip"]),
    float(hyper["init_std_knee"]),
    float(hyper["init_std_tumble"]),
    float(hyper["init_std_waist"]),
    float(hyper["init_std_wheel"]),
    floor_hip=float(hyper["std_floor_hip"]),
    floor_knee=float(hyper["std_floor_knee"]),
    floor_tumble=float(hyper["std_floor_tumble"]),
    floor_waist=float(hyper["std_floor_waist"]),
    floor_wheel=float(hyper["std_floor_wheel"]),
  )
  distribution = agent_cfg["actor"]["distribution_cfg"]
  distribution["init_std"] = init_std
  distribution["std_min"] = std_min


def apply_hyperparam_ramps(runner, overlay: dict, iteration: int) -> None:
  """Write scheduled hyperparams onto a live PPO runner for this iteration."""
  for ramp in _overlay_ramps(overlay):
    target = str(ramp["target"])
    if not target.startswith("hyperparams."):
      continue
    key = target.removeprefix("hyperparams.")
    value = knot_value(iteration, ramp["knots"])
    if key == "save_interval":
      runner.cfg["save_interval"] = int(value)
      continue
    attr = _HYPER_ALG_ATTR.get(key)
    if attr is None:
      continue
    number = int(value) if key in ("epochs", "minibatches") else float(value)
    setattr(runner.alg, attr, number)
    if key == "learning_rate":
      runner.alg.learning_rate = float(value)
      for group in runner.alg.optimizer.param_groups:
        group["lr"] = float(value)


def layout_fingerprint(overlay: dict) -> dict:
  """Shape-sensitive settings. Reward weights are not included.

  History is stored in seconds. The control rate is included because it
  changes how many samples that window becomes. ``action_space`` is the
  scheme id. A saved fingerprint that omits it is the 11-D controller.
  A fingerprint that omits ``privileged_actor`` is the latent encoder.
  """
  obs = overlay["observations"]
  terms = []
  for term in _TERMS:
    entry = obs["terms"][term.id]
    if not entry["enabled"]:
      continue
    history = entry["history_s"] if term.history_s is not None else 0.0
    terms.append({
      "id": term.id,
      "group": term.group,
      "history_s": _round(history),
    })
  hyper = overlay["hyperparams"]
  return {
    "terms": terms,
    "privileged_actor": str(obs["privileged_actor"]),
    "scan_length": _round(obs["scan_length"]),
    "scan_width": _round(obs["scan_width"]),
    "scan_resolution": _round(obs["scan_resolution"]),
    "control_hz": int(overlay["simulation"]["control_hz"]),
    "actor_hidden": [int(value) for value in hyper["actor_hidden"]],
    "critic_hidden": [int(value) for value in hyper["critic_hidden"]],
    "encoder_hidden": [int(value) for value in hyper["encoder_hidden"]],
    "latent_dim": int(hyper["latent_dim"]),
    "action_space": str(overlay["simulation"]["action_space"]),
  }


def matches_default_layout(overlay: dict) -> bool:
  """True when resume may still swap a legacy height scan."""
  return layout_fingerprint(overlay) == layout_fingerprint(default_overlay())


def assert_resume_layout(checkpoint: Path, overlay: dict) -> None:
  """Reject a resume whose observation or network shape would not load."""
  current = layout_fingerprint(overlay)
  saved_path = checkpoint.parent / _LAYOUT_NAME
  if saved_path.is_file():
    saved = _read_json(saved_path, "Could not read the checkpoint layout.")
  else:
    saved = layout_fingerprint(default_overlay())
  saved = _with_privileged_actor(_with_action_space(saved))
  if saved != current:
    raise OverlayError(
      "This checkpoint was trained with a different observation layout or "
      "network size. Start a new run, or restore those settings."
    )


def write_layout(log_dir: Path, overlay: dict) -> None:
  """Store the shape fingerprint beside the checkpoints of a new run."""
  path = log_dir / _LAYOUT_NAME
  path.write_text(json.dumps(layout_fingerprint(overlay), indent=2) + "\n")


def write_run_overlay(log_dir: Path, overlay: dict) -> None:
  """Store the full overlay so play and course clips match this run."""
  save_overlay(log_dir / _OVERLAY_NAME, overlay)


def overlay_for_checkpoint(checkpoint: Path) -> dict | None:
  """Return the overlay this checkpoint was trained with, if one was saved.

  A full ``overlay.json`` wins for reward and simulation settings. The
  layout file still decides which observation terms exist, so a term added
  later does not widen an older actor. A run that saved only the fingerprint
  rebuilds the actor inputs from that file.
  """
  folder = checkpoint.parent
  layout = _read_layout(folder)
  full = folder / _OVERLAY_NAME
  if full.is_file():
    overlay = load_overlay(full)
    if layout is not None:
      _keep_trained_observations(overlay, layout)
    return overlay
  if layout is None:
    return None
  return _overlay_from_layout(layout)


def _read_layout(folder: Path) -> dict | None:
  """Load ``layout.json``, or None when the run did not save one."""
  path = folder / _LAYOUT_NAME
  if not path.is_file():
    return None
  payload = _read_json(path, "Could not read the checkpoint layout.")
  if not isinstance(payload, dict):
    return None
  return payload


def _keep_trained_observations(overlay: dict, layout: dict) -> None:
  """Turn off observation terms that this checkpoint's layout does not list."""
  saved = layout.get("terms")
  if not isinstance(saved, list):
    return
  listed = {
    item["id"]
    for item in saved
    if isinstance(item, dict) and "id" in item
  }
  for term in _TERMS:
    overlay["observations"]["terms"][term.id]["enabled"] = term.id in listed


def apply_policy_shape(cfg, overlay: dict) -> None:
  """Match the actor to ``overlay``. Rewards and terrain stay as built.

  Installs that checkpoint's action space, its hip, knee, and wheel scales,
  the knee tumble threshold, and the knee servo before observations are
  rebuilt. Playback clears the
  curriculum, so the control rate and the observation vector are the other
  inputs this sets. The armed panel does not override a checkpoint's scheme.
  """
  sim = overlay["simulation"]
  _apply_control_rate(cfg, int(sim["control_hz"]))
  install_action_space(cfg, str(sim["action_space"]))
  _apply_action_scales(cfg, sim)
  write_knee_servo(
    cfg,
    knee_stiffness(str(sim["action_space"]), float(sim["knee_position_gain"])),
    float(sim["knee_velocity_gain"]),
  )
  write_waist_servo(cfg, float(sim["waist_stiffness"]), float(sim["waist_damping"]))
  _apply_observations(cfg, overlay)


def install_checkpoint_policy(cfg, agent_cfg: dict, checkpoint: Path) -> None:
  """Make a play scene and its PPO config match ``checkpoint``.

  A run without a saved layout keeps the code defaults. The legacy height
  scan is still swapped in for those checkpoints. A panel run keeps the
  observation terms it was trained with, including ones the code leaves off.
  The action space, its three scales, and the knee servo come from that
  checkpoint, not from the armed panel.
  """
  from walter_rl.tasks.velocity.config.walter_fs.env_cfgs import (
    apply_checkpoint_height_scan,
  )

  overlay = overlay_for_checkpoint(checkpoint)
  if overlay is not None:
    apply_policy_shape(cfg, overlay)
    apply_ppo(agent_cfg, overlay)
  if overlay is None or matches_default_layout(overlay):
    apply_checkpoint_height_scan(cfg, checkpoint)


def load_overlay(path: Path) -> dict:
  """Read a config file and drop anything that is not a known field."""
  payload = _read_json(path, "Could not read the training config.")
  if not isinstance(payload, dict):
    raise OverlayError("Training config must be a JSON object.")
  return parse_overlay(payload)


def save_overlay(path: Path, overlay: dict) -> None:
  """Write one overlay JSON file, creating parent folders."""
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(overlay, indent=2) + "\n")


def active_config_path(root: Path) -> Path:
  """Path of the overlay the next training launch will load."""
  return root / _PANEL_DIR / _ACTIVE_NAME


def read_active(root: Path) -> tuple[dict, str]:
  """Return the armed overlay and a warning when the file could not be read."""
  path = active_config_path(root)
  if not path.is_file():
    return default_overlay(), ""
  try:
    return load_overlay(path), ""
  except OverlayError as exc:
    return default_overlay(), str(exc)


def write_active(root: Path, overlay: dict) -> None:
  """Save the overlay the panel will pass to the next training launch."""
  save_overlay(active_config_path(root), overlay)


def read_launch(root: Path) -> dict:
  """Return the last training launch, or the page defaults."""
  path = root / _PANEL_DIR / _LAUNCH_NAME
  if not path.is_file():
    return _default_launch()
  try:
    payload = json.loads(path.read_text())
  except (OSError, json.JSONDecodeError):
    return _default_launch()
  if not isinstance(payload, dict):
    return _default_launch()
  return _coerce_launch(payload)


def write_launch(root: Path, body: dict) -> dict:
  """Remember the robots, updates, processor, and typed run suffix."""
  launch = read_launch(root)
  _overlay_launch(launch, body)
  path = root / _PANEL_DIR / _LAUNCH_NAME
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(launch, indent=2) + "\n")
  return launch


def read_appearance(root: Path) -> tuple[dict, bool]:
  """Return the display settings and whether a saved file exists."""
  path = root / _PANEL_DIR / _APPEARANCE_NAME
  if not path.is_file():
    return _default_appearance(), False
  try:
    payload = json.loads(path.read_text())
  except (OSError, json.JSONDecodeError):
    return _default_appearance(), False
  if not isinstance(payload, dict):
    return _default_appearance(), False
  return _coerce_appearance(payload), True


def write_appearance(root: Path, body: dict) -> dict:
  """Remember the theme, brightness, font size, font weight, hints, and fold states."""
  appearance = _coerce_appearance(body)
  path = root / _PANEL_DIR / _APPEARANCE_NAME
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(appearance, indent=2) + "\n")
  return appearance


def ensure_active(root: Path) -> Path:
  """Create the armed file from the code defaults when it is missing."""
  path = active_config_path(root)
  if not path.is_file():
    write_active(root, default_overlay())
  return path


def list_presets(root: Path) -> list[str]:
  """Whole-panel preset names, in alphabetical order."""
  _migrate_tab_presets(root)
  folder = _preset_root(root)
  if not folder.is_dir():
    return []
  return sorted(path.stem for path in folder.glob("*.json") if path.is_file())


def save_preset(
  root: Path,
  name: object,
  overlay: dict,
  run_name: object = "",
  *,
  moment: datetime | None = None,
) -> str:
  """Store the full overlay and return the filename that was used."""
  saved = preset_save_name(name, run_name, moment=moment)
  parsed = parse_overlay(overlay)
  path = _preset_file(root, saved)
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(parsed, indent=2) + "\n")
  return saved


def read_preset(root: Path, name: object) -> dict:
  """Return one saved overlay without writing the armed file."""
  _migrate_tab_presets(root)
  path = _preset_file(root, name)
  if not path.is_file():
    raise OverlayError("Preset not found.")
  payload = _read_json(path, "Preset is not valid JSON.")
  if not isinstance(payload, dict):
    raise OverlayError("Preset is not valid JSON.")
  return parse_overlay(payload)


def load_preset(root: Path, name: object) -> dict:
  """Replace the armed overlay with one saved preset."""
  parsed = read_preset(root, name)
  write_active(root, parsed)
  return parsed


def dated_run_folder(raw: object, *, moment: datetime | None = None) -> str:
  """Return ``YYYY-MM-DD_name``. A blank name keeps hours and minutes after the date."""
  now = moment or datetime.now()
  name = clean_run_name(raw)
  if name is None:
    return now.strftime("%Y-%m-%d_%H-%M")
  return f"{now.strftime('%Y-%m-%d')}_{name}"


def preset_save_name(
  name: object,
  run_name: object = "",
  *,
  moment: datetime | None = None,
) -> str:
  """Use the typed preset name, or the folder a train click would create now."""
  if name is None or (isinstance(name, str) and not name.strip()):
    return dated_run_folder(run_name, moment=moment)
  return clean_preset_name(name)


def clean_preset_name(raw: object) -> str:
  """Return a preset filename. Blank and unsafe names are rejected."""
  if not isinstance(raw, str) or not raw.strip():
    raise OverlayError("Name the preset.")
  text = raw.strip()
  if _PRESET_NAME.fullmatch(text) is None:
    raise OverlayError("Use letters, numbers, _ and - only, and start with a letter or number.")
  return text


def clean_run_name(raw: object) -> str | None:
  """Return a folder name, or None when the caller left it blank."""
  if raw is None:
    return None
  if not isinstance(raw, str):
    raise OverlayError("Run name must be text.")
  text = raw.strip()
  if not text:
    return None
  if _RUN_NAME.fullmatch(text) is None:
    raise OverlayError("Use letters, numbers, _ and - only, and start with a letter or number.")
  return text


def resolve_teacher_run(root: Path, raw: object) -> Path:
  """Resolve a privileged-teacher run directory under the log root."""
  if not isinstance(raw, str) or not raw.strip():
    raise OverlayError("Choose a run.")
  path = Path(raw)
  if not path.is_absolute():
    path = root / path
  path = path.resolve()
  experiment = (root / _EXPERIMENT).resolve()
  if path.parent != experiment or not path.is_dir():
    raise OverlayError("Choose a privileged teacher run.")
  return path


def rename_teacher_run(root: Path, raw: object, new_name: object) -> str:
  """Rename a run folder and return its path relative to ``root``."""
  path = resolve_teacher_run(root, raw)
  name = clean_run_name(new_name)
  if name is None:
    raise OverlayError("Name the run.")
  dest = path.parent / name
  if dest.exists():
    raise OverlayError("A run with that name already exists.")
  path.rename(dest)
  return dest.resolve().relative_to(root.resolve()).as_posix()


def _apply_rewards(cfg, rewards: dict) -> None:
  """Set weights and the scalar kernel already stored on each term."""
  for name, spec in rewards.items():
    term = cfg.rewards.get(name)
    if term is None:
      raise OverlayError(f"Unknown reward '{name}'.")
    if "weight" in spec:
      term.weight = float(spec["weight"])
    for key in (
      "std", "lin_std", "ang_std", "target_height", "force_ref",
      "speed", "min_height", "step_radii", "action_cap", "deadzone",
    ):
      if key in spec:
        term.params[key] = float(spec[key])


def _apply_curriculum(cfg, overlay: dict) -> None:
  """Pass the ramp and level rules through the curriculum term params."""
  curriculum = overlay["curriculum"]
  steps = int(overlay["hyperparams"]["steps_per_env"])
  ramps = _overlay_ramps(overlay)
  levels = cfg.curriculum["terrain_levels"].params
  levels["promote_distance_m"] = float(curriculum["promote_distance_m"])
  levels["demote_fraction"] = float(curriculum["demote_fraction"])
  columns = cfg.curriculum["terrain_columns"].params
  columns["unlock_iteration"] = int(curriculum["unlock_iteration"])
  columns["speed_bump_unlock_iteration"] = int(curriculum["speed_bump_unlock_iteration"])
  columns["steps_per_iter"] = steps
  cfg.curriculum["teacher_schedule"].params["ramps"] = ramps
  cfg.curriculum["teacher_schedule"].params["steps_per_iter"] = steps
  cfg.events["cot_weight"].params["ramps"] = ramps
  cfg.events["cot_weight"].params["steps_per_iter"] = steps
  _apply_reward_ramps(cfg, ramps, iteration=0)


def _overlay_ramps(overlay: dict) -> list[dict]:
  """Copy curriculum ramps as ``{target, knots}`` dicts."""
  ramps = []
  for item in overlay["curriculum"]["ramps"]:
    ramps.append({
      "target": str(item["target"]),
      "knots": [[int(pair[0]), float(pair[1])] for pair in item["knots"]],
    })
  return ramps


def _apply_reward_ramps(cfg, ramps: list[dict], *, iteration: int) -> None:
  """Write scheduled reward targets onto a config at one iteration."""
  for ramp in ramps:
    target = str(ramp["target"])
    if not target.startswith("rewards."):
      continue
    _write_cfg_reward_target(cfg, target, float(knot_value(iteration, ramp["knots"])))


def _write_cfg_reward_target(cfg, target: str, value: float) -> None:
  """Set one reward weight or scalar param on a freshly built config."""
  parts = target.split(".")
  if len(parts) != 3 or parts[0] != "rewards":
    raise OverlayError(f"Unknown reward target '{target}'.")
  _prefix, name, key = parts
  term = cfg.rewards.get(name)
  if term is None:
    raise OverlayError(f"Unknown reward '{name}'.")
  if key == "weight":
    term.weight = value
    return
  if key in _REWARD_PARAM_KEYS:
    term.params[key] = value
    return
  raise OverlayError(f"Unknown reward field '{target}'.")


def _hyper_value(hyper: dict, scheduled: dict, key: str) -> float:
  """Tab value, or the iteration-0 knot when this hyperparam is scheduled."""
  ramp = scheduled.get(key)
  if ramp is None:
    return hyper[key]
  return knot_value(0, ramp["knots"])


def _migrate_t_pose_scales(payload: dict) -> dict:
  """Turn an old shared T-pose scale into hip-pose and shin-level scales."""
  terrain = payload.get("terrain")
  if not isinstance(terrain, dict) or "reward_scales" in terrain:
    return payload
  scales = terrain.get("t_pose_reward_scale")
  if not isinstance(scales, dict):
    return payload
  migrated = dict(payload)
  copied = dict(terrain)
  copied["reward_scales"] = [
    {"reward": "hip_pose", "scales": dict(scales)},
    {"reward": "shin_level", "scales": dict(scales)},
  ]
  migrated["terrain"] = copied
  return migrated


def _default_reward_scales() -> list[dict]:
  """Hip pose and shin level start at scale 0 on every column."""
  scales = {name: TEACHER_T_POSE_REWARD_SCALE for name, _label in _COLUMNS}
  return [
    {"reward": "hip_pose", "scales": dict(scales)},
    {"reward": "shin_level", "scales": dict(scales)},
  ]


def _migrate_legacy_curriculum(payload: dict) -> dict:
  """Turn an old ``curriculum.knots`` list into a cost-of-transport ramp."""
  curriculum = payload.get("curriculum")
  if not isinstance(curriculum, dict) or "ramps" in curriculum:
    return payload
  knots = curriculum.get("knots")
  if knots is None:
    return payload
  migrated = dict(payload)
  curr = dict(curriculum)
  curr["ramps"] = [{"target": _COT_TARGET, "knots": knots}]
  curr.pop("knots", None)
  migrated["curriculum"] = curr
  return migrated


def _default_ramps() -> list[dict]:
  """Built-in schedule: cost of transport only."""
  return [{
    "target": _COT_TARGET,
    "knots": [[int(iteration), float(weight)] for iteration, weight in DEFAULT_KNOTS],
  }]


def _apply_randomization(cfg, rand: dict) -> None:
  """Replace the reset ranges. The master switch removes every draw."""
  if not rand.get("enabled", True):
    _disable_randomization(cfg)
    return
  _require_event(cfg, "wheel_friction").params["ranges"] = _pair(rand["friction"])
  _require_event(cfg, "torso_mass").params["ranges"] = _pair(rand["mass_scale"])
  _require_event(cfg, "motor_effort").params["effort_limit_range"] = _pair(rand["effort_scale"])
  _require_event(cfg, "base_com").params["ranges"] = {
    0: _pair(rand["com_x"]),
    1: _pair(rand["com_y"]),
    2: _pair(rand["com_z"]),
  }
  if not rand["push_enabled"]:
    cfg.events.pop("push_robot", None)
    return
  velocity = _require_event(cfg, "push_robot").params["velocity_range"]
  for axis in _PUSH:
    velocity[axis] = _pair(rand[f"push_{axis}"])


def _disable_randomization(cfg) -> None:
  """Drop the reset draws so friction, mass, COM, effort, and pushes stay nominal."""
  for name in (
    "wheel_friction",
    "torso_mass",
    "motor_effort",
    "base_com",
    "push_robot",
  ):
    cfg.events.pop(name, None)


def _apply_terrain(cfg, terrain: dict) -> None:
  """Keep the enabled columns and write the numeric shape fields."""
  generator = cfg.scene.terrain.terrain_generator
  if generator is None:
    raise OverlayError("This scene has no terrain generator.")
  kept = {
    name: generator.sub_terrains[name]
    for name in list(generator.sub_terrains)
    if terrain["columns"].get(name, False)
  }
  if not kept:
    raise OverlayError("Enable at least one terrain column.")
  generator.sub_terrains = kept
  generator.num_cols = len(kept)
  generator.num_rows = int(terrain["num_rows"])
  generator.row_difficulties = None
  generator.size = (float(terrain["tile_x"]), float(terrain["tile_y"]))
  _retune_columns(kept, terrain)
  _apply_velocity_ceilings(cfg, terrain, kept)
  _apply_reward_scales(cfg, terrain, kept)


def _apply_reward_scales(cfg, terrain: dict, kept: dict) -> None:
  """Wrap each listed reward and write that reward's column scales."""
  listed = {
    str(item["reward"]): item["scales"]
    for item in terrain["reward_scales"]
  }
  for name, term in cfg.rewards.items():
    scales = listed.get(name)
    if scales is None:
      term.func = unwrap_terrain_scale(term.func)
      term.params.pop("terrain_scale", None)
      continue
    term.func = wrap_terrain_scale(term.func)
    term.params["terrain_scale"] = {
      column: float(scales.get(column, 0.0)) for column in kept
    }


def _apply_velocity_ceilings(cfg, terrain: dict, kept: dict) -> None:
  """Write each remaining column's forward and yaw ceilings onto the twist command."""
  ceilings = terrain["velocity_ceiling"]
  cfg.commands["twist"].lin_vel_x_ceiling = {
    name: float(ceilings[name]) for name in kept if name in ceilings
  }
  yaw = terrain["angular_velocity_ceiling"]
  cfg.commands["twist"].ang_vel_z_ceiling = {
    name: float(yaw[name]) for name in kept if name in yaw
  }


def _retune_columns(subs: dict, terrain: dict) -> None:
  """Write bump, barrier, wave, stair, terrace, and cube numbers onto remaining columns."""
  radii = tuple(float(value) for value in terrain["bump_radii"])
  for name in ("speed_bump_round", "speed_bump_square"):
    if name in subs:
      subs[name] = replace(subs[name], height_radii=radii)
  if "barriers" in subs:
    heights = tuple(float(value) for value in terrain["barrier_heights"])
    subs["barriers"] = replace(subs["barriers"], height_m=heights)
  if "wave" in subs:
    subs["wave"] = replace(
      subs["wave"],
      amplitude_range=_pair(terrain["wave_amplitude"]),
      wavelength=float(terrain["wave_scale"]),
    )
  stairs = _pair(terrain["stair_height"])
  for name in ("pyramid_stairs", "pyramid_stairs_inv"):
    if name in subs:
      subs[name] = replace(subs[name], step_height_range=stairs)
  if "terrace_stairs" in subs:
    subs["terrace_stairs"] = replace(
      subs["terrace_stairs"],
      step_height_range=stairs,
      flight_steps=int(terrain["terrace_steps"]),
      landing_m=float(terrain["terrace_landing_m"]),
      step_width=float(terrain["terrace_step_width"]),
    )
  if "random_grid" not in subs:
    return
  stock = box_random_grid(proportion=1.0)
  low, high = stock.grid_height_range
  height_scale = float(terrain["cube_height_scale"])
  subs["random_grid"] = replace(
    subs["random_grid"],
    grid_height_range=(low, low + (high - low) * height_scale),
    grid_width=float(terrain["cube_width"]),
  )


def _apply_simulation(cfg, sim: dict) -> None:
  """Command bounds, episode length, control rate, and action scales."""
  _apply_commands(cfg, sim)
  cfg.episode_length_s = float(sim["episode_length_s"])
  _apply_control_rate(cfg, int(sim["control_hz"]))
  install_action_space(cfg, str(sim["action_space"]))
  _apply_action_scales(cfg, sim)


def _apply_commands(cfg, sim: dict) -> None:
  """Forward and yaw ranges, the resample window, and the command mixes."""
  twist = cfg.commands["twist"]
  twist.ranges.lin_vel_x = _pair(sim["lin_vel_x"])
  twist.ranges.ang_vel_z = _pair(sim["ang_vel_z"])
  twist.resampling_time_range = _pair(sim["command_interval"])
  twist.rel_standing_envs = float(sim["standing_fraction"])
  twist.standing_yaw_fraction = float(sim["standing_yaw_fraction"])
  twist.rel_heading_envs = float(sim["heading_fraction"])
  twist.rel_forward_envs = float(sim["forward_fraction"])


def _apply_action_scales(cfg, sim: dict) -> None:
  """Hip, wheel, and knee scales, plus the tumble threshold when that term exists.

  The knee scale is the tumble excess when ``knee_tumble`` exists, and the
  per-knee velocity command otherwise. The 10-D controller has no tumble
  term, so its threshold is unused.
  """
  cfg.actions["hip_pos"].scale = float(sim["hip_action_scale"])
  _apply_knee_scale(cfg, float(sim["knee_action_scale"]))
  cfg.actions["wheel_vel"].scale = float(sim["wheel_action_scale"])
  _apply_knee_tumble_threshold(cfg, float(sim["knee_tumble_threshold"]))


def _apply_knee_tumble_threshold(cfg, threshold: float) -> None:
  """Write the spin threshold onto ``knee_tumble``.

  Hysteresis is an unused leftover that must stay below the threshold.
  A threshold at or under the stored hysteresis drops hysteresis to 0.
  """
  if "knee_tumble" not in cfg.actions:
    return
  if threshold <= 0.0:
    raise OverlayError("Knee tumble threshold must be positive.")
  term = cfg.actions["knee_tumble"]
  term.threshold = threshold
  if float(term.hysteresis) >= threshold:
    term.hysteresis = 0.0


def _apply_knee_scale(cfg, scale: float) -> None:
  """Write the knee action scale onto tumble, or onto ``knee_vel`` when tumble is absent."""
  if "knee_tumble" in cfg.actions:
    cfg.actions["knee_tumble"].scale = scale
    return
  if "knee_vel" not in cfg.actions:
    raise OverlayError("This action space has no knee scale term.")
  cfg.actions["knee_vel"].scale = scale


def _apply_control_rate(cfg, hz: int) -> None:
  """Set decimation so the policy step is ``1 / hz`` of the fixed physics step."""
  dt = float(cfg.sim.mujoco.timestep)
  step = 1.0 / hz
  decimation = int(round(step / dt))
  if decimation < 1 or abs(decimation * dt - step) > 1e-9:
    raise OverlayError(
      f"Control rate {hz} Hz does not divide the {dt * 1000:.4g} ms physics step."
    )
  cfg.decimation = decimation


def _apply_actuators(cfg, overlay: dict) -> None:
  """Delay every actuator. Hips and knees also take the servo gains."""
  rand = overlay["randomization"]
  sim = overlay["simulation"]
  if rand.get("enabled", True):
    low, high = int(rand["delay_lags"][0]), int(rand["delay_lags"][1])
  else:
    low, high = 0, 0
  robot = cfg.scene.entities["robot"]
  assert robot.articulation is not None
  updated = []
  for actuator in robot.articulation.actuators:
    names = actuator.target_names_expr
    changes = {"delay_min_lag": low, "delay_max_lag": high}
    if _name_ends(names, "_hip"):
      changes["stiffness"] = float(sim["hip_stiffness"])
      changes["damping"] = float(sim["hip_damping"])
    if _name_ends(names, "_knee"):
      changes["stiffness"] = knee_stiffness(
        str(sim["action_space"]), float(sim["knee_position_gain"])
      )
      changes["damping"] = float(sim["knee_velocity_gain"])
    if is_waist_actuator(actuator):
      changes["stiffness"] = float(sim["waist_stiffness"])
      changes["damping"] = float(sim["waist_damping"])
    updated.append(replace(actuator, **changes))
  robot.articulation.actuators = tuple(updated)


def _apply_observations(cfg, overlay: dict) -> None:
  """Enable terms, then set history and the height-scan grid. Proprio stays clean."""
  _apply_observation_group(cfg, overlay, "proprio", noisy=False)
  _apply_observation_group(cfg, overlay, "privileged", noisy=False)
  apply_privileged_scan(cfg, overlay)


def _apply_observation_group(cfg, overlay: dict, group_name: str, noisy: bool) -> None:
  """Rewrite one observation group from the term switches."""
  terms = cfg.observations[group_name].terms
  step_dt = float(cfg.sim.mujoco.timestep) * int(cfg.decimation)
  kind = "privileged" if group_name == "privileged" else "proprio"
  for term in _TERMS:
    if term.group != kind:
      continue
    entry = overlay["observations"]["terms"][term.id]
    if not entry["enabled"]:
      terms.pop(term.id, None)
      continue
    history = _history_length(float(entry.get("history_s", 0.0)), step_dt)
    if term.id not in terms:
      if term.id != "joint_pos":
        raise OverlayError(f"{term.label} is not installed on this robot.")
      terms[term.id] = _joint_pos_term(noisy=noisy, history_length=history)
      continue
    if term.history_s is not None:
      terms[term.id].history_length = history
    if noisy and term.noise is not None:
      terms[term.id].noise = _noise(float(entry["noise"]))
  if group_name == "proprio" and "waist_vel" in terms:
    entry = overlay["observations"]["terms"]["joint_vel"]
    terms["waist_vel"].history_length = _history_length(
      float(entry.get("history_s", 0.0)), step_dt
    )
  if not terms:
    label = "Privileged" if kind == "privileged" else "Proprio"
    raise OverlayError(f"{label} needs at least one observation.")


def apply_privileged_scan(cfg, overlay: dict) -> None:
  """Point the privileged height scan at the armed length, width, and resolution.

  The grid center stays on the front body for every length, so a longer scan
  reaches farther ahead and behind. Training and the debug-actions viewer
  both call this. Rays are drawn only while the height-scan observation is on.
  """
  obs = overlay["observations"]
  length = float(obs["scan_length"])
  sensor = _height_scan(cfg)
  sensor.pattern = GridPatternCfg(
    size=(length, float(obs["scan_width"])),
    resolution=float(obs["scan_resolution"]),
    offset=_TEACHER_SCAN_OFFSET,
    offset_z=_TEACHER_SCAN_ORIGIN_Z,
  )
  drawn = bool(obs["terms"]["height_scan"]["enabled"])
  sensor.debug_vis = drawn
  sensor.debug_vis_enabled = drawn


def _joint_pos_term(*, noisy: bool, history_length: int) -> ObservationTermCfg:
  """Actuated joint position from the true joint angle."""
  return ObservationTermCfg(
    func=finite_joint_pos_rel,
    params={
      "biased": noisy,
      "asset_cfg": SceneEntityCfg("robot", joint_names=_ACTUATED_JOINTS),
    },
    history_length=history_length,
  )


def _history_length(seconds: float, step_dt: float) -> int:
  """Samples covering ``seconds``, including the current step. Zero stays one frame."""
  if seconds <= 0.0:
    return 0
  if step_dt <= 0.0:
    raise OverlayError("Policy step must be positive before history is counted.")
  return max(1, round(seconds / step_dt) + 1)


def _noise(width: float):
  """Uniform noise of the given half-width, or none when the width is zero."""
  if width <= 0.0:
    return None
  return Unoise(n_min=-width, n_max=width)


def _height_scan(cfg):
  """The privileged height-scan sensor installed by the teacher builder."""
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "privileged_height_scan":
      return sensor
  raise OverlayError("This scene has no privileged height scan.")


def _require_event(cfg, name: str):
  """Return one event, or reject the overlay if the scene does not have it."""
  event = cfg.events.get(name)
  if event is None:
    raise OverlayError(f"This scene has no '{name}' randomization.")
  return event


def _name_ends(names, suffix: str) -> bool:
  """True when an actuator expression targets joints with this suffix."""
  return any(str(name).endswith(suffix) for name in names)


def _pair(value) -> tuple[float, float]:
  """Two floats for a min/max field."""
  return (float(value[0]), float(value[1]))


def _check_relationships(values: dict) -> None:
  """Reject combinations that would build an empty scene or observation."""
  if not any(values["terrain"]["columns"].values()):
    raise OverlayError("Enable at least one terrain column.")
  for kind, label in (("proprio", "Proprio"), ("privileged", "Privileged")):
    enabled = [
      term.id
      for term in _TERMS
      if term.group == kind and values["observations"]["terms"][term.id]["enabled"]
    ]
    if not enabled:
      raise OverlayError(f"{label} needs at least one observation.")


def _preset_root(root: Path) -> Path:
  """Folder that holds whole-panel preset files."""
  return root / _PANEL_DIR / _PRESET_DIR


def _preset_file(root: Path, name: object) -> Path:
  """Path for one named preset. The name is a single safe filename."""
  cleaned = clean_preset_name(name)
  return _preset_root(root) / f"{cleaned}.json"


def _migrate_tab_presets(root: Path) -> None:
  """Merge leftover per-tab files into whole-panel presets.

  Missing tabs come from the armed overlay. Existing whole-panel files
  are left alone, and the old tab folders stay on disk unused.
  """
  folder = _preset_root(root)
  if not folder.is_dir():
    return
  names = _legacy_preset_names(folder)
  if not names:
    return
  armed, _warning = read_active(root)
  for name in names:
    dest = folder / f"{name}.json"
    if dest.is_file():
      continue
    merged = _merge_legacy_preset(folder, name, armed)
    if merged is None:
      continue
    dest.write_text(json.dumps(merged, indent=2) + "\n")


def _legacy_preset_names(folder: Path) -> list[str]:
  """Names that still have at least one per-tab preset file."""
  found: set[str] = set()
  for tab in _TAB_IDS:
    tab_dir = folder / tab
    if not tab_dir.is_dir():
      continue
    for path in tab_dir.glob("*.json"):
      if not path.is_file():
        continue
      try:
        found.add(clean_preset_name(path.stem))
      except OverlayError:
        continue
  return sorted(found)


def _merge_legacy_preset(folder: Path, name: str, armed: dict) -> dict | None:
  """Copy saved tabs onto ``armed``. Return None when nothing usable remains."""
  merged = _copy(armed)
  found = False
  for tab in _TAB_IDS:
    path = folder / tab / f"{name}.json"
    if not path.is_file():
      continue
    try:
      payload = _read_json(path, "Preset is not valid JSON.")
    except OverlayError:
      continue
    if not isinstance(payload, dict):
      continue
    merged[tab] = payload
    found = True
  if not found:
    return None
  try:
    return parse_overlay(merged)
  except OverlayError:
    return None


def _read_json(path: Path, message: str):
  """Load a JSON file or raise :class:`OverlayError` with ``message``."""
  try:
    return json.loads(Path(path).read_text())
  except (OSError, json.JSONDecodeError) as exc:
    raise OverlayError(message) from exc


def _validate(field: Field, value: object):
  """Coerce one field, or raise :class:`OverlayError`."""
  if field.kind in ("bool", "slide"):
    return _as_bool(value, field.label)
  if field.kind == "int":
    return _as_int(value, field)
  if field.kind == "float":
    return _as_float(value, field)
  if field.kind == "range":
    return _as_range(value, field)
  if field.kind == "knots":
    return _as_knots(value, field)
  if field.kind == "param_ramps":
    return _as_param_ramps(value, field)
  if field.kind == "reward_scales":
    return _as_reward_scales(value, field)
  if field.kind == "float_list":
    return _as_number_list(value, field, whole=False)
  if field.kind == "int_list":
    return _as_number_list(value, field, whole=True)
  if field.kind == "choice":
    return _as_choice(value, field)
  raise OverlayError(f"Unknown field {field.label}.")


def _as_choice(value: object, field: Field) -> str:
  """One id from the field's option list."""
  allowed = {option_id for option_id, _label in field.options}
  if not isinstance(value, str) or value not in allowed:
    raise OverlayError(f"{field.label} must be one of the listed choices.")
  return value


def _as_bool(value: object, label: str) -> bool:
  """Require a real JSON boolean."""
  if not isinstance(value, bool):
    raise OverlayError(f"{label} must be on or off.")
  return value


def _as_float(value: object, field: Field) -> float:
  """Finite float inside the field bounds."""
  number = _finite(value, field.label)
  _bounds(number, field.label, field.low, field.high)
  return number


def _as_int(value: object, field: Field) -> int:
  """Whole number inside the field bounds."""
  number = _whole(value, field.label)
  _bounds(number, field.label, field.low, field.high)
  return number


def _as_range(value: object, field: Field) -> list:
  """A min/max pair with the minimum first."""
  if not isinstance(value, (list, tuple)) or len(value) != 2:
    raise OverlayError(f"{field.label} needs a minimum and a maximum.")
  if field.whole:
    pair = [_whole(value[0], field.label), _whole(value[1], field.label)]
  else:
    pair = [_finite(value[0], field.label), _finite(value[1], field.label)]
  _bounds(pair[0], field.label, field.low, field.high)
  _bounds(pair[1], field.label, field.low, field.high)
  if pair[0] > pair[1]:
    raise OverlayError(f"{field.label} minimum must not exceed the maximum.")
  return pair


def _as_knots(value: object, field: Field) -> list[list]:
  """Two to eight increasing ``[iteration, value]`` points."""
  if not isinstance(value, list) or not 2 <= len(value) <= 8:
    raise OverlayError(f"{field.label} needs 2 to 8 points.")
  points = []
  for item in value:
    if not isinstance(item, (list, tuple)) or len(item) != 2:
      raise OverlayError("Each ramp point needs an iteration and a value.")
    iteration = _whole(item[0], "Ramp iteration")
    weight = (
      _whole(item[1], "Ramp value") if field.whole else _finite(item[1], "Ramp value")
    )
    _bounds(iteration, "Ramp iteration", 0, 1_000_000)
    _bounds(weight, "Ramp value", field.low, field.high)
    points.append([iteration, weight])
  iterations = [point[0] for point in points]
  if iterations != sorted(set(iterations)):
    raise OverlayError("Ramp iterations must increase.")
  return points


def _as_param_ramps(value: object, field: Field) -> list[dict]:
  """Zero to sixteen unique scheduled parameters with knot lists."""
  if not isinstance(value, list) or len(value) > _MAX_RAMPS:
    raise OverlayError(f"The reward ramp needs at most {_MAX_RAMPS} parameters.")
  catalog = {item["id"]: item for item in ramp_targets()}
  seen: set[str] = set()
  ramps: list[dict] = []
  for item in value:
    if not isinstance(item, dict):
      raise OverlayError("Each ramp needs a target and knot points.")
    target = item.get("target")
    if not isinstance(target, str) or target not in catalog:
      raise OverlayError("Choose a reward or hyperparam from the ramp list.")
    if target in seen:
      raise OverlayError(f"{catalog[target]['label']} is already on the ramp.")
    seen.add(target)
    entry = catalog[target]
    knot_field = replace(
      field,
      label=str(entry["label"]),
      low=float(entry["low"]),
      high=float(entry["high"]),
      whole=bool(entry.get("whole", False)),
    )
    ramps.append({"target": target, "knots": _as_knots(item.get("knots"), knot_field)})
  return ramps


def _as_reward_scales(value: object, field: Field) -> list[dict]:
  """Zero or more unique rewards, each with a scale on every terrain column."""
  if not isinstance(value, list) or len(value) > len(reward_scale_targets()):
    raise OverlayError("The terrain reward scales list is too long.")
  allowed = {item["id"] for item in reward_scale_targets()}
  columns = {name for name, _label in _COLUMNS}
  seen: set[str] = set()
  scales: list[dict] = []
  for item in value:
    if not isinstance(item, dict):
      raise OverlayError("Each terrain reward scale needs a reward and column values.")
    reward = item.get("reward")
    if not isinstance(reward, str) or reward not in allowed:
      raise OverlayError("Choose a reward from the terrain scale list.")
    if reward in seen:
      raise OverlayError(f"{reward} is already scaled by terrain.")
    seen.add(reward)
    raw = item.get("scales")
    if not isinstance(raw, dict):
      raise OverlayError(f"{reward} needs a scale on each terrain column.")
    written = {}
    fill = 0.0 if reward in ("hip_pose", "shin_level") else 1.0
    for column in columns:
      number = _finite(raw.get(column, fill), field.label)
      _bounds(number, field.label, field.low, field.high)
      written[column] = number
    scales.append({"reward": reward, "scales": written})
  return scales


def _as_number_list(value: object, field: Field, whole: bool) -> list:
  """A list whose length and entries stay inside the field bounds."""
  if (
    not isinstance(value, list)
    or len(value) < field.count_min
    or len(value) > field.count_max
  ):
    raise OverlayError(
      f"{field.label} needs {field.count_min} to {field.count_max} numbers."
    )
  numbers = []
  for item in value:
    number = _whole(item, field.label) if whole else _finite(item, field.label)
    _bounds(number, field.label, field.low, field.high)
    numbers.append(number)
  return numbers


def _finite(value: object, label: str) -> float:
  """A finite float. Booleans are rejected because they are integers."""
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    raise OverlayError(f"{label} must be a number.")
  if not math.isfinite(value):
    raise OverlayError(f"{label} must be a finite number.")
  return float(value)


def _whole(value: object, label: str) -> int:
  """An integer, including a float that has no fractional part."""
  if isinstance(value, bool):
    raise OverlayError(f"{label} must be a whole number.")
  if isinstance(value, int):
    return value
  if isinstance(value, float) and value.is_integer():
    return int(value)
  raise OverlayError(f"{label} must be a whole number.")


def _bounds(value: float, label: str, low: float | None, high: float | None) -> None:
  """Reject a number outside the optional inclusive bounds."""
  if low is not None and value < low:
    raise OverlayError(f"{label} must be at least {low:g}.")
  if high is not None and value > high:
    raise OverlayError(f"{label} must be at most {high:g}.")


def _dig(tree: object, path: Sequence[str]):
  """Return the value at ``path``, or :data:`_MISSING` when a level is absent."""
  cursor = tree
  for key in path:
    if not isinstance(cursor, dict) or key not in cursor:
      return _MISSING
    cursor = cursor[key]
  return cursor


def _put(tree: dict, path: Sequence[str], value: object) -> None:
  """Set ``path``, creating intermediate objects."""
  cursor = tree
  for key in path[:-1]:
    found = cursor.get(key)
    if not isinstance(found, dict):
      found = {}
      cursor[key] = found
    cursor = found
  cursor[path[-1]] = value


def _copy(value: object):
  """Copy lists and dicts so a caller cannot mutate the field table."""
  if isinstance(value, list):
    return [_copy(item) for item in value]
  if isinstance(value, dict):
    return {key: _copy(item) for key, item in value.items()}
  return value


def _overlay_from_layout(layout: dict) -> dict:
  """Rebuild actor inputs from a shape fingerprint."""
  overlay = default_overlay()
  listed = {
    item["id"]: item
    for item in layout.get("terms", [])
    if isinstance(item, dict) and "id" in item
  }
  for term in _TERMS:
    entry = overlay["observations"]["terms"][term.id]
    saved = listed.get(term.id)
    entry["enabled"] = saved is not None
    if saved is not None and "history_s" in entry:
      entry["history_s"] = float(saved.get("history_s", entry["history_s"]))
  observations = overlay["observations"]
  actor_mode = layout.get("privileged_actor")
  if actor_mode in (_PRIVILEGED_ACTOR_LATENT, _PRIVILEGED_ACTOR_RAW):
    observations["privileged_actor"] = actor_mode
  for key in ("scan_length", "scan_width", "scan_resolution"):
    if key in layout:
      observations[key] = float(layout[key])
  if "control_hz" in layout:
    overlay["simulation"]["control_hz"] = int(layout["control_hz"])
  hyper = overlay["hyperparams"]
  for key in ("actor_hidden", "critic_hidden", "encoder_hidden"):
    if key in layout:
      hyper[key] = [int(value) for value in layout[key]]
  if "latent_dim" in layout:
    hyper["latent_dim"] = int(layout["latent_dim"])
  if "action_space" in layout:
    overlay["simulation"]["action_space"] = str(layout["action_space"])
  return overlay


def _with_action_space(saved: object) -> object:
  """Treat a fingerprint from before action spaces as the 11-D controller."""
  if not isinstance(saved, dict) or "action_space" in saved:
    return saved
  completed = dict(saved)
  completed["action_space"] = DEFAULT_ACTION_SPACE
  return completed


def _with_privileged_actor(saved: object) -> object:
  """Treat a fingerprint from before the actor switch as the latent encoder."""
  if not isinstance(saved, dict) or "privileged_actor" in saved:
    return saved
  completed = dict(saved)
  completed["privileged_actor"] = _PRIVILEGED_ACTOR_LATENT
  return completed


def _apply_privileged_actor(agent_cfg: dict, mode: str) -> None:
  """Keep the latent encoder, or hand the actor the raw privileged vector.

  The critic is unchanged and still reads proprioception plus raw privileged
  observations. Raw mode drops encoder-only keys so ``MLPModel`` can build.
  """
  actor = agent_cfg["actor"]
  if mode == _PRIVILEGED_ACTOR_LATENT:
    actor["class_name"] = _LATENT_ACTOR_CLASS
    actor["proprio_group"] = "proprio"
    actor["privileged_group"] = "privileged"
    return
  if mode == _PRIVILEGED_ACTOR_RAW:
    actor["class_name"] = _RAW_ACTOR_CLASS
    for key in _ENCODER_ACTOR_KEYS:
      actor.pop(key, None)
    return
  raise OverlayError("Actor input must be latent or raw.")


def _default_appearance() -> dict:
  """Phosphor theme, full brightness, default type, hints on, and both folds left open."""
  return {
    "theme": "green",
    "brightness": _APPEARANCE_BRIGHTNESS,
    "font_scale": _APPEARANCE_FONT_SCALE,
    "font_weight": "regular",
    "hints": True,
    "train_open": True,
    "settings_open": True,
  }


def _coerce_appearance(payload: dict) -> dict:
  """Keep a known theme, brightness, font, hints, and the fold states."""
  appearance = _default_appearance()
  theme = payload.get("theme")
  brightness = payload.get("brightness")
  font_scale = payload.get("font_scale")
  font_weight = payload.get("font_weight")
  font_bold = payload.get("font_bold")
  hints = payload.get("hints")
  train_open = payload.get("train_open")
  settings_open = payload.get("settings_open")
  if theme in _APPEARANCE_THEMES:
    appearance["theme"] = theme
  if isinstance(brightness, (int, float)) and not isinstance(brightness, bool):
    appearance["brightness"] = round(min(100.0, max(0.0, float(brightness))), 1)
  if isinstance(font_scale, (int, float)) and not isinstance(font_scale, bool):
    appearance["font_scale"] = round(
      min(_APPEARANCE_FONT_SCALE_MAX, max(_APPEARANCE_FONT_SCALE_MIN, float(font_scale))),
      1,
    )
  if font_weight in _APPEARANCE_FONT_WEIGHTS:
    appearance["font_weight"] = font_weight
  elif font_bold is True:
    appearance["font_weight"] = "bold"
  if isinstance(hints, bool):
    appearance["hints"] = hints
  if isinstance(train_open, bool):
    appearance["train_open"] = train_open
  elif "train_open" not in payload:
    appearance.pop("train_open")
  if isinstance(settings_open, bool):
    appearance["settings_open"] = settings_open
  elif "settings_open" not in payload:
    appearance.pop("settings_open")
  return appearance


def _default_launch() -> dict:
  """Env count, update count, processor, and the name typed in the panel."""
  return {
    "num_envs": _LAUNCH_ENVS,
    "max_iterations": _LAUNCH_UPDATES,
    "device": "auto",
    "run_name": "",
  }


def _coerce_launch(payload: dict) -> dict:
  """Keep only launch fields that are in range."""
  launch = _default_launch()
  _overlay_launch(launch, payload)
  return launch


def _overlay_launch(launch: dict, payload: dict) -> None:
  """Copy in-range launch fields from ``payload`` onto ``launch``."""
  envs = payload.get("num_envs")
  updates = payload.get("max_iterations")
  device = payload.get("device")
  if isinstance(envs, int) and not isinstance(envs, bool) and 1 <= envs <= 16384:
    launch["num_envs"] = envs
  if isinstance(updates, int) and not isinstance(updates, bool) and 1 <= updates <= 100_000:
    launch["max_iterations"] = updates
  if device in _LAUNCH_DEVICES:
    launch["device"] = device
  if "run_name" in payload and isinstance(payload.get("run_name"), str):
    launch["run_name"] = payload["run_name"].strip()


def _round(value: float) -> float:
  """Stable float for fingerprint comparison."""
  return round(float(value), 6)


def _num(path, tab, group, label, default, step, low, high, hint="", term="", role=""):
  """One float field."""
  return Field(
    path=path, tab=tab, group=group, label=label, kind="float",
    default=default, low=low, high=high, step=step, hint=hint, term=term, role=role,
  )


def _whole_num(path, tab, group, label, default, step, low, high, hint=""):
  """One integer field."""
  return Field(
    path=path, tab=tab, group=group, label=label, kind="int",
    default=default, low=low, high=high, step=step, hint=hint, whole=True,
  )


def _span(path, tab, group, label, default, step, low, high, whole=False, hint=""):
  """One minimum/maximum field."""
  return Field(
    path=path, tab=tab, group=group, label=label, kind="range",
    default=list(default), low=low, high=high, step=step, hint=hint, whole=whole,
  )


def _switch(path, tab, group, label, default, hint="", term="", role=""):
  """One checkbox."""
  return Field(
    path=path, tab=tab, group=group, label=label, kind="bool",
    default=default, hint=hint, term=term, role=role,
  )


def _note(tab, group, label, hint):
  """Text with no stored value."""
  return Field(path=(), tab=tab, group=group, label=label, kind="note", hint=hint)


def _choice(path, tab, group, label, default, options, hint=""):
  """One dropdown. ``options`` is ``(id, label)`` pairs from a registry."""
  return Field(
    path=path, tab=tab, group=group, label=label, kind="choice",
    default=default, options=tuple(options), hint=hint,
  )


def _reward_fields() -> list[Field]:
  """Weights and the kernels already attached to those reward terms."""
  rows = (
    ("track_linear_velocity", "weight", "Tracking", "Forward tracking", TEACHER_FORWARD_TRACK_WEIGHT, _WEIGHT_STEP, -_REWARD_WEIGHT_LIMIT, _REWARD_WEIGHT_LIMIT),
    ("track_linear_velocity", "std", "Tracking", "Forward width", _LIN_VEL_STD, 0.01, 0.01, 5),
    ("track_angular_velocity", "weight", "Tracking", "Yaw tracking", TEACHER_YAW_TRACK_WEIGHT, _WEIGHT_STEP, -_REWARD_WEIGHT_LIMIT, _REWARD_WEIGHT_LIMIT),
    ("track_angular_velocity", "std", "Tracking", "Yaw width", _ANG_VEL_STD, 0.01, 0.01, 5),
    ("combined_tracking", "weight", "Tracking", "Combined tracking", TEACHER_COMBINED_TRACK_WEIGHT, _WEIGHT_STEP, -_REWARD_WEIGHT_LIMIT, _REWARD_WEIGHT_LIMIT),
    ("combined_tracking", "lin_std", "Tracking", "Combined forward width", _LIN_VEL_STD, 0.01, 0.01, 5),
    ("combined_tracking", "ang_std", "Tracking", "Combined yaw width", _ANG_VEL_STD, 0.01, 0.01, 5),
    ("heading_error", "weight", "Tracking", "Heading error", TEACHER_HEADING_WEIGHT, _WEIGHT_STEP, -_REWARD_WEIGHT_LIMIT, _REWARD_WEIGHT_LIMIT),
    ("nominal_ride_height", "weight", "Ride and contact", "Ride height", TEACHER_RIDE_HEIGHT_WEIGHT, _WEIGHT_STEP, -_REWARD_WEIGHT_LIMIT, _REWARD_WEIGHT_LIMIT),
    ("nominal_ride_height", "std", "Ride and contact", "Height width", _RIDE_STD, 0.01, 0.01, 5),
    ("nominal_ride_height", "target_height", "Ride and contact", "Target height", RIDE_HEIGHT_MAX, 0.01, 0.05, 1.5),
    ("wheel_contact", "weight", "Ride and contact", "Wheel contact", TEACHER_WHEEL_CONTACT_WEIGHT, _WEIGHT_STEP, -_REWARD_WEIGHT_LIMIT, _REWARD_WEIGHT_LIMIT),
    ("torso_contact", "weight", "Ride and contact", "Torso contact", TEACHER_TORSO_CONTACT_WEIGHT, _WEIGHT_STEP, -_REWARD_WEIGHT_LIMIT, _REWARD_WEIGHT_LIMIT),
    ("torso_contact", "force_ref", "Ride and contact", "Torso force reference", TEACHER_TORSO_CONTACT_FORCE_REF_N, 1, 1, 200),
    ("wheel_wheel_collision", "weight", "Ride and contact", "Wheel collision", TEACHER_WHEEL_COLLISION_WEIGHT, _WEIGHT_STEP, -_REWARD_WEIGHT_LIMIT, _REWARD_WEIGHT_LIMIT),
    ("wheel_slip", "weight", "Ride and contact", "Wheel slip", TEACHER_SLIP_WEIGHT, _WEIGHT_STEP, -_REWARD_WEIGHT_LIMIT, _REWARD_WEIGHT_LIMIT),
    ("climb_progress", "weight", "Climb and tumble", "Climb progress", TEACHER_CLIMB_PROGRESS_WEIGHT, _WEIGHT_STEP, -_REWARD_WEIGHT_LIMIT, _REWARD_WEIGHT_LIMIT),
    ("climb_progress", "speed", "Climb and tumble", "Climb progress speed", CLIMB_PROGRESS_SPEED, 0.05, 0.05, 3),
    ("climb_progress", "min_height", "Climb and tumble", "Climb progress height", CLIMB_PROGRESS_MIN_HEIGHT, 0.01, 0, 0.5),
    ("predictive_tumble", "weight", "Climb and tumble", "Predictive tumble", TEACHER_PREDICTIVE_TUMBLE_WEIGHT, _WEIGHT_STEP, -_REWARD_WEIGHT_LIMIT, _REWARD_WEIGHT_LIMIT),
    ("predictive_tumble", "action_cap", "Climb and tumble", "Tumble action cap", PREDICTIVE_TUMBLE_ACTION_CAP, 0.1, 0, 6),
    ("predictive_tumble", "step_radii", "Climb and tumble", "Up-step height", PREDICTIVE_TUMBLE_STEP_RADII, 0.01, 0, 4),
    ("flat_tumble", "weight", "Climb and tumble", "Flat tumble", TEACHER_FLAT_TUMBLE_WEIGHT, _WEIGHT_STEP, -_REWARD_WEIGHT_LIMIT, _REWARD_WEIGHT_LIMIT),
    ("flat_tumble", "min_height", "Climb and tumble", "Flat tumble height", CLIMB_PROGRESS_MIN_HEIGHT, 0.01, 0, 0.5),
    ("tumble_switch", "weight", "Climb and tumble", "Tumble switch", TEACHER_TUMBLE_SWITCH_WEIGHT, _WEIGHT_STEP, -_REWARD_WEIGHT_LIMIT, _REWARD_WEIGHT_LIMIT),
    ("tumble_wheel_speed", "weight", "Climb and tumble", "Tumble wheel speed", TEACHER_TUMBLE_WHEEL_SPEED_WEIGHT, _WEIGHT_STEP, -_REWARD_WEIGHT_LIMIT, _REWARD_WEIGHT_LIMIT),
    ("tumble_wheel_speed", "std", "Climb and tumble", "Tumble wheel width", TUMBLE_WHEEL_SPEED_STD, 0.5, 0.5, 60),
    ("tumble_action_rate_l2", "weight", "Climb and tumble", "Tumble action rate", TEACHER_TUMBLE_ACTION_RATE_WEIGHT, _WEIGHT_STEP, -_REWARD_WEIGHT_LIMIT, _REWARD_WEIGHT_LIMIT),
    ("upright", "weight", "Pose", "Upright", TEACHER_UPRIGHT_WEIGHT, _WEIGHT_STEP, -_REWARD_WEIGHT_LIMIT, _REWARD_WEIGHT_LIMIT),
    ("body_roll_l2", "weight", "Pose", "Body roll", TEACHER_BODY_ROLL_WEIGHT, _WEIGHT_STEP, -_REWARD_WEIGHT_LIMIT, _REWARD_WEIGHT_LIMIT),
    ("backward_pitch", "weight", "Pose", "Backward pitch", TEACHER_BACKWARD_PITCH_WEIGHT, _WEIGHT_STEP, -_REWARD_WEIGHT_LIMIT, _REWARD_WEIGHT_LIMIT),
    ("backward_pitch", "deadzone", "Pose", "Backward pitch deadzone", BACKWARD_PITCH_DEADZONE, 0.01, 0, 1.57),
    ("body_ang_vel_xy_l2", "weight", "Pose", "Roll and pitch rate", TEACHER_ROLL_PITCH_WEIGHT, _WEIGHT_STEP, -_REWARD_WEIGHT_LIMIT, _REWARD_WEIGHT_LIMIT),
    ("hip_pose", "weight", "Pose", "Hip pose", TEACHER_HIP_POSE_WEIGHT, _WEIGHT_STEP, -_REWARD_WEIGHT_LIMIT, _REWARD_WEIGHT_LIMIT),
    ("hip_inward", "weight", "Pose", "Hip inward", TEACHER_HIP_INWARD_WEIGHT, _WEIGHT_STEP, -_REWARD_WEIGHT_LIMIT, _REWARD_WEIGHT_LIMIT),
    ("shin_level", "weight", "Pose", "Shin level", TEACHER_SHIN_LEVEL_WEIGHT, _WEIGHT_STEP, -_REWARD_WEIGHT_LIMIT, _REWARD_WEIGHT_LIMIT),
    ("action_rate_l2", "weight", "Effort and smoothness", "Action rate", TEACHER_ACTION_RATE_WEIGHT, _WEIGHT_STEP, -_REWARD_WEIGHT_LIMIT, _REWARD_WEIGHT_LIMIT),
    ("limb_torque_l2", "weight", "Effort and smoothness", "Motor torque", TEACHER_LIMB_TORQUE_WEIGHT, 0.00001, -0.01, 0.01),
    ("cost_of_transport", "weight", "Effort and smoothness", "Cost of transport", TEACHER_COT_WEIGHT, _WEIGHT_STEP, -_REWARD_WEIGHT_LIMIT, _REWARD_WEIGHT_LIMIT),
    ("stand_still", "weight", "Idle and stuck", "Stand still", TEACHER_STAND_STILL_WEIGHT, _WEIGHT_STEP, -_REWARD_WEIGHT_LIMIT, _REWARD_WEIGHT_LIMIT),
    ("stuck", "weight", "Idle and stuck", "Stuck", TEACHER_STUCK_WEIGHT, _WEIGHT_STEP, -_REWARD_WEIGHT_LIMIT, _REWARD_WEIGHT_LIMIT),
    ("reverse_hacking", "weight", "Idle and stuck", "Reverse hacking", TEACHER_REVERSE_HACKING_WEIGHT, _WEIGHT_STEP, -_REWARD_WEIGHT_LIMIT, _REWARD_WEIGHT_LIMIT),
  )
  fields = [
    _note(
      "rewards",
      "Tracking",
      "Widths",
      "A width is the kernel tolerance: larger treats a miss more like a hit. A CURRICULUM badge means the Curriculum tab ramp owns that value.",
    ),
  ]
  hints = {
    ("cost_of_transport", "weight"): "Positive cost of transport, P / (m g max(commanded speed, 0.1)). A negative weight penalizes it. A Curriculum ramp owns the weight while it lists it.",
    ("nominal_ride_height", "target_height"): "Meters of torso clearance the ride-height kernel aims for.",
    ("torso_contact", "force_ref"): "Newtons. The torso-contact penalty saturates at this force.",
    ("action_rate_l2", "weight"): "Sum of squared changes in the raw action. The tumble column is left out.",
    ("tumble_action_rate_l2", "weight"): "Squared change in the raw tumble action. A controller without knee tumble, including the 10-D controller, returns 0.",
    ("climb_progress", "weight"): "Scales a term that rises toward 1 while the raw tumble action is above the knee tumble threshold from the Simulation tab, on a bump, a barrier, inverse stairs, the terrace, or the cube field, with a positive forward command and an upward step under the robot or one scan cell outside it. At or below that threshold, including while the knees coast, it pays nothing. A drop pays nothing. Speed is along the integrated heading, so a swerve does not count. A stair still farther ahead pays nothing, and stairs down pay nothing.",
    ("climb_progress", "speed"): "Forward speed, in m/s. The term is about 0.6 here and near 1 at a few times this speed.",
    ("climb_progress", "min_height"): "Meters. A forward-adjacent ray pair under the robot, or one scan cell outside it, must rise by at least this. A drop does not count. One wheel radius is 0.11 m. Rays farther ahead are ignored.",
    ("predictive_tumble", "weight"): "Raw tumble action, capped at the tumble action cap, minus the knee tumble threshold. Positive only above that threshold. On the 10-D controller the mean of the four signed knee actions is capped the same way and is not shifted, so it is 0 at a zero mean, positive for a forward tumble, and negative for an anti-tumble. Front-left and back-right need a negative action. On while the forward command is at least 0.2 m/s and the height scan shows an upward step. Downward steps return 0.",
    ("predictive_tumble", "action_cap"): "Raw tumble action stops growing here. Past this the bonus is flat at the cap minus the knee tumble threshold. On the 10-D controller each signed knee action stops growing here before the four are averaged, and the flat bonus is the cap. Below zero that mean stays negative.",
    ("predictive_tumble", "step_radii"): "Wheel radii. Forward-adjacent rays ahead of the torso must rise by at least this much. Two thirds of the 0.11 m wheel is about 0.073 m. A step already behind the torso does not count.",
    ("track_linear_velocity", "weight"): "Ground speed along the integrated heading, compared with the forward command. A swerve off that heading drops the kernel until the robot turns back.",
    ("heading_error", "weight"): "1 − cos of the heading error. Zero when the robot faces the integrated yaw reference, and 2 when it faces the opposite way. Near vertical the term is 0.",
    ("combined_tracking", "weight"): "Scales the product of the forward and yaw kernels. Forward speed is along the integrated heading. Either miss drives the bonus toward zero.",
    ("combined_tracking", "lin_std"): "Forward-speed tolerance of the combined bonus, in m/s. Matches the forward tracking width.",
    ("combined_tracking", "ang_std"): "Yaw-rate tolerance of the combined bonus, in rad/s. Matches the yaw tracking width.",
    ("hip_pose", "weight"): "Mean squared hip angle from the thigh-down T-pose. Zero while the knees are tumbling. The Terrain tab starts this reward at scale 0 on every column.",
    ("hip_inward", "weight"): "Mean squared inward hip angle. Outward splay and a vertical thigh return 0. Front hips count a positive angle as inward. Rear hips count a negative angle as inward.",
    ("shin_level", "weight"): "Mean squared shin tilt from horizontal. Zero when each shin is parallel to the ground, including after a half turn. Zero while the knees are tumbling. The Terrain tab starts this reward at scale 0 on every column.",
    ("flat_tumble", "weight"): "Absolute tumble action on every terrain when the action is above the knee tumble threshold from the Simulation tab and the height scan under the robot, one scan cell outside it, and three scan cells farther forward, does not see a tall object. A stair beyond that window does not count. Always on for the wave column once the action is above that threshold. At or below it, and a tall object in that window, returns 0.",
    ("flat_tumble", "min_height"): "Meters. The penalty applies when hits under the robot, one scan cell outside that planform, and three scan cells farther forward, span less than this, except on waves, where it always applies. One wheel radius is 0.11 m. Rays beyond those three cells are ignored.",
    ("tumble_switch", "weight"): "1 when the tumble action crosses the spin threshold, otherwise 0. A noisy action that crosses every step pays every step. A committed switch pays once.",
    ("tumble_wheel_speed", "weight"): "Rises from 0 toward 1 as the commanded wheel speeds leave 0, and only while the tumble action is above the knee tumble threshold. At or below that threshold the term is 0.",
    ("tumble_wheel_speed", "std"): "rad/s of the wheel velocity command. The penalty is about 0.6 times the weight when the root-mean-square command equals this width.",
    ("stand_still", "weight"): "Sum of absolute raw actions while the linear and yaw commands are both zero. A yaw-in-place command returns 0.",
    ("stuck", "weight"): "1 when the forward command is above 0.2 m/s and body forward speed is below 0.1 m/s. Otherwise 0.",
    ("reverse_hacking", "weight"): "Ground speed along the integrated heading that opposes the forward command, in m/s. A forward command penalizes backward speed. A reverse command penalizes forward speed. Speed with the command, and a command near zero, return 0.",
    ("upright", "weight"): "1 + g_z on the torso: 0 when level, 1 on its side, 2 inverted. The 12-D controller reads the front torso. The other controllers read the rear torso.",
    ("body_roll_l2", "weight"): "Squared roll from upright, in rad². The 12-D controller reads the front torso. The other controllers read the rear torso.",
    ("backward_pitch", "weight"): "Squared nose-up pitch past the deadzone, on the back torso. Nose-down pitch is 0. Active only while tumbling on stairs, the terrace, a speed bump, or a barrier.",
    ("backward_pitch", "deadzone"): "Radians of nose-up pitch ignored before the penalty. π/6 rad is 30 degrees.",
  }
  for name, key, group, label, default, step, low, high in rows:
    fields.append(_num(
      ("rewards", name, key), "rewards", group, label, default, step, low, high,
      hints.get((name, key), ""),
    ))
  return fields


def _curriculum_fields() -> list[Field]:
  """Scheduled parameter ramps, the column gate, and the row-promotion rule."""
  ramps = Field(
    path=("curriculum", "ramps"),
    tab="curriculum",
    group="Reward ramp",
    label="Scheduled parameters",
    kind="param_ramps",
    default=_default_ramps(),
    low=0,
    high=_REWARD_WEIGHT_LIMIT,
    step=0.001,
    hint="Add a reward or hyperparam, then edit its iteration points. The line between two points is a ramp. The last value is held. Remove a parameter to use its Rewards or Hyperparams tab value instead.",
  )
  return [
    ramps,
    _whole_num(
      ("curriculum", "unlock_iteration"), "curriculum", "Terrain unlock",
      "Column unlock iteration", PHASE_A_END, 10, 0, 1_000_000,
      "Learning iteration when stairs, rough, cubes, and other non-bump columns open.",
    ),
    _whole_num(
      ("curriculum", "speed_bump_unlock_iteration"),
      "curriculum",
      "Terrain unlock",
      "Speed bump unlock",
      DEFAULT_SPEED_BUMP_UNLOCK,
      10,
      0,
      1_000_000,
      "Learning iteration when round bumps, square bumps, and barriers open.",
    ),
    _num(
      ("curriculum", "promote_distance_m"), "curriculum", "Level advancement",
      "Promote distance", _TEACHER_TILE_SIZE[0] / 4, 0.1, 0.1, 8,
      "Meters along the spawn heading before the robot moves up a row.",
    ),
    _num(
      ("curriculum", "demote_fraction"), "curriculum", "Level advancement",
      "Demote fraction", 0.25, 0.05, 0, 1,
      "Fraction of the commanded distance. Below this, the robot moves down a row.",
    ),
  ]


def _observation_fields() -> list[Field]:
  """Active terms, the actor's privileged path, and the height scan."""
  fields = [
    _note(
      "observations",
      "Proprio",
      "Shape",
      "History is seconds of past samples. Turning a term off, or changing history, the scan, the actor input, or the control rate, starts a new network.",
    ),
    _choice(
      ("observations", "privileged_actor"),
      "observations",
      "Privileged",
      "Actor input",
      _PRIVILEGED_ACTOR_LATENT,
      _ACTOR_INPUTS,
      "Latent compresses privileged observations in the encoder before the policy. Raw concatenates them with proprioception. The critic always sees the raw privileged vector.",
    ),
  ]
  for term in _TERMS:
    group = "Privileged" if term.group == "privileged" else "Proprio"
    base = ("observations", "terms", term.id)
    fields.append(_switch(
      (*base, "enabled"), "observations", group, term.label, term.enabled,
      term=term.id, role="enabled",
    ))
    if term.noise is not None:
      fields.append(replace(
        _num(
          (*base, "noise"), "observations", group, f"{term.label} noise",
          term.noise, 0.01, 0, 1,
        ),
        role="noise",
        term=term.id,
      ))
    if term.history_s is not None:
      fields.append(replace(
        _num(
          (*base, "history_s"), "observations", group, f"{term.label} history",
          term.history_s, 0.05, 0, 2,
          "Seconds of history, including the current step.",
        ),
        role="history",
        term=term.id,
      ))
  fields.extend((
    _num(("observations", "scan_length"), "observations", "Height scan", "Scan length", _TEACHER_SCAN_LENGTH, 0.05, 0.4, 3, "Meters along the robot. The grid stays centered on the front body, so a longer scan reaches farther ahead and behind."),
    _num(("observations", "scan_width"), "observations", "Height scan", "Scan width", _TEACHER_SCAN_WIDTH, 0.05, 0.2, 2, "Meters, across the robot."),
    _num(("observations", "scan_resolution"), "observations", "Height scan", "Scan resolution", _TEACHER_SCAN_RESOLUTION, 0.01, 0.02, 0.2, "Meters between rays. Finer makes a larger network."),
  ))
  return fields


def _randomization_fields() -> list[Field]:
  """Reset ranges for friction, mass, COM, effort, delay, bias, and pushes."""
  fields = [
    Field(
      path=("randomization", "enabled"),
      tab="randomization",
      group="Master",
      label="Randomization",
      kind="slide",
      default=True,
      hint="1 draws a new value each reset. 0 holds friction, mass, center of mass, effort, delay, encoder bias, and pushes at their nominal values.",
    ),
    _note(
      "randomization", "Body", "Sampling",
      "Each pair is a minimum and a maximum. One value is drawn inside it on every reset.",
    ),
    _span(("randomization", "friction"), "randomization", "Body", "Wheel friction", _TEACHER_FRICTION, 0.05, 0, 3, hint="Sliding friction coefficient. The same draw is used on every wheel."),
    _span(("randomization", "mass_scale"), "randomization", "Body", "Torso mass scale", _TEACHER_MASS_SCALE, 0.05, 0.2, 2, hint="Multiplier on back-torso mass. Inertia is not scaled."),
    _span(("randomization", "effort_scale"), "randomization", "Body", "Effort scale", _TEACHER_EFFORT_SCALE, 0.05, 0.2, 2, hint="Multiplier on every motor's torque limit."),
    _span(("randomization", "com_x"), "randomization", "Body", "COM x", _COM["com_x"], 0.005, -0.2, 0.2, hint="Meters added to the torso center of mass, forward."),
    _span(("randomization", "com_y"), "randomization", "Body", "COM y", _COM["com_y"], 0.005, -0.2, 0.2, hint="Meters added to the torso center of mass, to the left."),
    _span(("randomization", "com_z"), "randomization", "Body", "COM z", _COM["com_z"], 0.005, -0.2, 0.2, hint="Meters added to the torso center of mass, up."),
    _span(("randomization", "delay_lags"), "randomization", "Body", "Command delay", _COMMAND_DELAY_LAGS, 1, 0, 20, whole=True, hint="Physics steps the motor command is late. Each step is 5 ms."),
    _note(
      "randomization", "Pushes", "Sampling",
      "A push replaces the torso velocity for one instant, every 1 to 3 seconds. The first number is the minimum and the second is the maximum.",
    ),
    _switch(("randomization", "push_enabled"), "randomization", "Pushes", "Push robot", True),
  ]
  push_hints = {
    "x": "Forward speed, m/s.",
    "y": "Sideways speed, m/s.",
    "z": "Upward speed, m/s.",
    "roll": "Roll rate, rad/s.",
    "pitch": "Pitch rate, rad/s.",
    "yaw": "Yaw rate, rad/s.",
  }
  for axis, pair in _PUSH.items():
    fields.append(_span(
      ("randomization", f"push_{axis}"), "randomization", "Pushes",
      f"Push {axis}", pair, 0.05, -2, 2, hint=push_hints[axis],
    ))
  return fields


def _terrain_fields() -> list[Field]:
  """Which columns exist, reward scales, command ceilings, and their shape."""
  fields = [
    _note(
      "terrain",
      "Columns",
      "Command ceilings",
      "Reward scales sit to the left of the two command ceilings. "
      "Each scale multiplies that reward on the column. "
      "The velocity ceiling is the fastest forward command there, in m/s. "
      "The yaw ceiling is the fastest yaw command, in rad/s. "
      "Draws stay uniform inside the Simulation ranges, and these ceilings cut those windows. "
      "Hip pose and shin level start at scale 0. A newly added reward starts at scale 1.",
    ),
    Field(
      path=("terrain", "reward_scales"),
      tab="terrain",
      group="Columns",
      label="Reward scales",
      kind="reward_scales",
      default=_default_reward_scales(),
      low=0,
      high=_REWARD_WEIGHT_LIMIT,
      step=0.05,
      hint="Add a reward to give it a scale on every terrain column. Remove it to leave that reward unscaled.",
    ),
  ]
  for name, label in _COLUMNS:
    fields.append(_switch(
      ("terrain", "columns", name), "terrain", "Columns", label, True,
      term=name, role="enabled",
    ))
    fields.append(_num(
      ("terrain", "velocity_ceiling", name), "terrain", "Columns",
      f"{label} velocity ceiling", _VELOCITY_COMMAND_CEILING_M_S, 0.05, 0, 20,
      term=name, role="ceiling",
    ))
    fields.append(_num(
      ("terrain", "angular_velocity_ceiling", name), "terrain", "Columns",
      f"{label} angular velocity ceiling", _ANGULAR_VELOCITY_COMMAND_CEILING_RAD_S,
      0.05, 0, 20, term=name, role="yaw_ceiling",
    ))
  fields.extend((
    Field(
      path=("terrain", "bump_radii"), tab="terrain", group="Shape", label="Bump heights",
      kind="float_list", default=list(TEACHER_BUMP_HEIGHT_R), low=0, high=6, step=0.05,
      count_min=10, count_max=10, hint="Bump height in wheel radii. Ten values, from the easiest row to the hardest.",
    ),
    Field(
      path=("terrain", "barrier_heights"), tab="terrain", group="Shape", label="Barrier heights",
      kind="float_list", default=list(TEACHER_BARRIER_HEIGHT_M), low=0, high=2, step=0.01,
      count_min=10, count_max=10, hint="Barrier height in meters. Ten values, from the easiest row to the hardest. Each row is one 1 m deep box.",
    ),
    _span(("terrain", "wave_amplitude"), "terrain", "Shape", "Wave amplitude", _WAVE_AMPLITUDE, 0.01, 0, 1, hint="Meters, from the easiest row to the hardest."),
    _num(("terrain", "wave_scale"), "terrain", "Shape", "Wave scale", TEACHER_WAVE_SCALE_M, 0.05, 0.2, 8, "Wavelength in meters. Larger values stretch the waves horizontally."),
    _span(("terrain", "stair_height"), "terrain", "Shape", "Stair height", _ROUGH_TRAIN_STAIR_HEIGHT, 0.01, 0, 0.5, hint="Step height in meters for the pyramids and the terrace, easiest row to hardest."),
    _whole_num(("terrain", "terrace_steps"), "terrain", "Shape", "Terrace steps", TERRACE_FLIGHT_STEPS, 1, 1, 16, "Steps in one flight. The landing follows, then the flight repeats, climbing along the drive direction."),
    _num(("terrain", "terrace_landing_m"), "terrain", "Shape", "Terrace landing", TERRACE_LANDING_M, 0.1, 0, 20, "Meters of flat ground between flights."),
    _num(("terrain", "terrace_step_width"), "terrain", "Shape", "Terrace tread", TERRACE_STEP_WIDTH_M, 0.05, 0.05, 2, "Depth of one step along the drive direction, in meters."),
    _num(("terrain", "cube_height_scale"), "terrain", "Shape", "Cube height scale", _CUBE_FIELD_HEIGHT_SCALE, 0.05, 0, 2, "Fraction of the stock cube-field height on the hardest row."),
    _num(("terrain", "cube_width"), "terrain", "Shape", "Cube width", _CUBE_FIELD_WIDTH_M, 0.05, 0.1, 2, "Side length of each cube cell, in meters."),
    _whole_num(("terrain", "num_rows"), "terrain", "Shape", "Rows", _TEACHER_ROWS, 1, 1, 20, "Difficulty levels in each column. Row 0 is the easiest."),
    _num(("terrain", "tile_x"), "terrain", "Shape", "Tile length", _TEACHER_TILE_SIZE[0], 0.5, 2, 20, "Meters along the direction the robot drives."),
    _num(("terrain", "tile_y"), "terrain", "Shape", "Tile width", _TEACHER_TILE_SIZE[1], 0.5, 2, 20, "Meters across the tile."),
  ))
  return fields


def _simulation_fields() -> list[Field]:
  """Action space, timing, servo gains, action scales, and the command ranges."""
  return [
    _choice(
      ("simulation", "action_space"), "simulation", "Action space", "Controller",
      DEFAULT_ACTION_SPACE,
      tuple((space.id, space.label) for space in ACTION_SPACES),
      "11-D commands hip position, four knee sin poses, one shared tumble speed, and two wheel velocities. "
      "Those hips command outward splay only: front hips at or below straight down, rear hips at or above it. "
      "11-D+ uses that same tumble plant, but the tumble holds all four shins on one angle while they rotate, "
      "and each hip commands both sides of straight down out to the ±70° stop. "
      "10-D commands the same outward hips and wheels plus four knee angular velocities, with no tumble and no sin pose. "
      "12-D is the 11-D+ knee plant plus a waist position, and it keeps the outward hip clip: "
      "0 keeps the front body in line, and ±1 twists it ±45°. "
      "Projected gravity, the upright penalty, and the body-roll penalty use the front torso.",
    ),
    _whole_num(
      ("simulation", "control_hz"), "simulation", "Timing", "Control rate",
      _TEACHER_CONTROL_HZ, 1, 1, 200, "Hertz. The 5 ms physics step must divide it.",
    ),
    _num(("simulation", "episode_length_s"), "simulation", "Timing", "Episode length", _EPISODE_LENGTH_S, 1, 1, 120, "Seconds before a reset."),
    _num(("simulation", "hip_stiffness"), "simulation", "Actuators", "Hip stiffness", HIP_SERVO_STIFFNESS, 10, 0, 5000, "N·m per radian of hip position error."),
    _num(("simulation", "hip_damping"), "simulation", "Actuators", "Hip damping", HIP_SERVO_DAMPING, 1, 0, 1000, "N·m per rad/s of hip speed."),
    _num(("simulation", "knee_position_gain"), "simulation", "Actuators", "Knee position gain", KNEE_POSE_STIFFNESS, 1, 0, 500, "N·m per radian of knee position error. Holds the sin pose, and on 11-D+ holds the shared tumble angle. The 10-D controller ignores this and holds knee stiffness at 0."),
    _num(("simulation", "knee_velocity_gain"), "simulation", "Actuators", "Knee velocity gain", KNEE_VELOCITY_GAIN, 1, 0, 500, "N·m per rad/s of knee speed error. Tracks tumble speed, and the 10-D knee velocity command."),
    _num(("simulation", "waist_stiffness"), "simulation", "Actuators", "Waist stiffness", WAIST_POSITION_GAIN, 10, 0, 5000, "N·m per radian of waist position error. The 11-D and 10-D controllers lock the waist and ignore this."),
    _num(("simulation", "waist_damping"), "simulation", "Actuators", "Waist damping", WAIST_VELOCITY_GAIN, 1, 0, 1000, "N·m per rad/s of waist speed error. The 11-D and 10-D controllers lock the waist and ignore this."),
    _num(("simulation", "hip_action_scale"), "simulation", "Actuators", "Hip action scale", HIP_ACTION_SCALE, 0.01, 0.01, 20, "Radians commanded by an action of 1."),
    _num(("simulation", "knee_action_scale"), "simulation", "Actuators", "Knee action scale", KNEE_VELOCITY_ACTION_SCALE, 0.1, 0.01, 100, "11-D and 11-D+: rad/s of shared knee spin for each unit the tumble action sits above the threshold. 11-D+ uses that rate to advance one shin angle. 10-D: rad/s of each knee for one unit of its velocity action."),
    _num(("simulation", "knee_tumble_threshold"), "simulation", "Actuators", "Knee tumble threshold", KNEE_TUMBLE_THRESHOLD, 0.05, 0.05, 6, "Raw tumble action that starts the shared knee spin. Speed is zero here and rises with the knee action scale above it. Rewards that test a spin use this same value. The 10-D controller ignores it."),
    _num(("simulation", "wheel_action_scale"), "simulation", "Actuators", "Wheel action scale", WHEEL_ACTION_SCALE, 0.5, 0.01, 100, "rad/s commanded by an action of 1."),
    _span(("simulation", "lin_vel_x"), "simulation", "Commands", "Forward speed", _TRAIN_LIN_VEL_X, 0.05, -20, 20, hint="Commanded forward speed, m/s."),
    _span(("simulation", "command_interval"), "simulation", "Commands", "Command interval", _COMMAND_RESAMPLE_S, 1, 1, 120, whole=True, hint="Seconds until the next command. Each draw picks a new wait in this window."),
    _span(("simulation", "ang_vel_z"), "simulation", "Commands", "Yaw rate", _TRAIN_ANG_VEL_Z, 0.05, -20, 20, hint="Commanded yaw rate, rad/s."),
    _num(("simulation", "standing_fraction"), "simulation", "Commands", "Standing fraction", _TRAIN_STANDING_PROB, 0.01, 0, 1, "Chance a new command has zero linear speed."),
    _num(("simulation", "standing_yaw_fraction"), "simulation", "Commands", "Standing yaw fraction", _TRAIN_STANDING_YAW_FRACTION, 0.01, 0, 1, "Share of those zero-linear commands that keep a yaw rate. The rest are a full stop."),
    _num(("simulation", "heading_fraction"), "simulation", "Commands", "Heading fraction", 0.0, 0.01, 0, 1, "Unused. This teacher does not track a heading."),
    _num(("simulation", "forward_fraction"), "simulation", "Commands", "Forward fraction", 0.0, 0.01, 0, 1, "Chance a command is forced straight ahead, at least 0.3 m/s."),
  ]


def _hyper_fields() -> list[Field]:
  """Optimizer and network numbers from the privileged PPO config."""
  algo = _PPO["algorithm"]
  actor = _PPO["actor"]
  return [
    _num(("hyperparams", "learning_rate"), "hyperparams", "Optimizer", "Learning rate", algo["learning_rate"], 0.0001, 1e-6, 0.1, "Adam step size. The adaptive schedule moves it to hold the KL target."),
    _num(("hyperparams", "entropy_coef"), "hyperparams", "Optimizer", "Entropy", algo["entropy_coef"], 0.001, 0, 0.1, "Bonus for keeping the action distribution wide."),
    _num(("hyperparams", "clip_param"), "hyperparams", "Optimizer", "Clip", algo["clip_param"], 0.01, 0.01, 1, "PPO limits the policy ratio to 1 ± this."),
    _num(("hyperparams", "gamma"), "hyperparams", "Optimizer", "Discount", algo["gamma"], 0.001, 0.8, 0.999, "How much a reward one step later is worth."),
    _num(("hyperparams", "lam"), "hyperparams", "Optimizer", "GAE lambda", algo["lam"], 0.001, 0.8, 1, "Advantage smoothing. Lower is more biased and less noisy."),
    _whole_num(("hyperparams", "epochs"), "hyperparams", "Optimizer", "Epochs", algo["num_learning_epochs"], 1, 1, 20, "Passes through the collected rollout on each update."),
    _whole_num(("hyperparams", "minibatches"), "hyperparams", "Optimizer", "Minibatches", algo["num_mini_batches"], 1, 1, 32, "How many pieces that rollout is split into."),
    _num(("hyperparams", "desired_kl"), "hyperparams", "Optimizer", "Desired KL", algo["desired_kl"], 0.001, 0.001, 0.1, "The adaptive learning rate aims for this policy change."),
    _whole_num(("hyperparams", "steps_per_env"), "hyperparams", "Optimizer", "Steps per env", _PPO["num_steps_per_env"], 1, 1, 400, "Environment steps gathered before each update. This is also the curriculum clock."),
    _whole_num(("hyperparams", "save_interval"), "hyperparams", "Optimizer", "Save interval", _PPO["save_interval"], 1, 1, 1000, "Updates between checkpoints."),
    _note(
      "hyperparams", "Network", "Resume",
      "Widths and the latent size cannot resume an older checkpoint.",
    ),
    _num(("hyperparams", "init_std_hip"), "hyperparams", "Network", "Hip initial std", INIT_STD_HIP, 0.01, 0.01, 2, "Hips. Starting standard deviation of the four hip actions."),
    _num(("hyperparams", "std_floor_hip"), "hyperparams", "Network", "Hip std floor", STD_FLOOR_HIP, 0.01, 0.01, 2, "Hips. The learned standard deviation cannot fall below this.", role="floor"),
    _num(("hyperparams", "init_std_knee"), "hyperparams", "Network", "Knee initial std", INIT_STD_KNEE, 0.01, 0.01, 2, "Knees. Starting standard deviation of the four knee actions."),
    _num(("hyperparams", "std_floor_knee"), "hyperparams", "Network", "Knee std floor", STD_FLOOR_KNEE, 0.01, 0.01, 2, "Knees. The learned standard deviation cannot fall below this.", role="floor"),
    _num(("hyperparams", "init_std_tumble"), "hyperparams", "Network", "Tumble initial std", INIT_STD_TUMBLE, 0.01, 0.01, 2, "Tumble. Starting standard deviation of the tumble action. The 10-D controller ignores it."),
    _num(("hyperparams", "std_floor_tumble"), "hyperparams", "Network", "Tumble std floor", STD_FLOOR_TUMBLE, 0.01, 0.01, 2, "Tumble. The learned standard deviation cannot fall below this. The 10-D controller ignores it.", role="floor"),
    _num(("hyperparams", "init_std_waist"), "hyperparams", "Network", "Waist initial std", INIT_STD_WAIST, 0.01, 0.01, 2, "Waist. Starting standard deviation of the waist action. The 11-D and 10-D controllers ignore it."),
    _num(("hyperparams", "std_floor_waist"), "hyperparams", "Network", "Waist std floor", STD_FLOOR_WAIST, 0.01, 0.01, 2, "Waist. The learned standard deviation cannot fall below this. The 11-D and 10-D controllers ignore it.", role="floor"),
    _num(("hyperparams", "init_std_wheel"), "hyperparams", "Network", "Wheel initial std", INIT_STD_WHEEL, 0.01, 0.01, 2, "Wheels. Starting standard deviation of the two wheel actions."),
    _num(("hyperparams", "std_floor_wheel"), "hyperparams", "Network", "Wheel std floor", STD_FLOOR_WHEEL, 0.01, 0.01, 2, "Wheels. The learned standard deviation cannot fall below this.", role="floor"),
    _whole_num(("hyperparams", "latent_dim"), "hyperparams", "Network", "Latent size", actor["latent_dim"], 1, 1, 256, "Width of the vector the privileged encoder hands the actor."),
    Field(
      path=("hyperparams", "actor_hidden"), tab="hyperparams", group="Network",
      label="Actor widths", kind="int_list", default=list(actor["hidden_dims"]),
      low=8, high=2048, step=16, count_min=1, count_max=6,
      hint="Hidden layer sizes of the policy MLP.",
    ),
    Field(
      path=("hyperparams", "critic_hidden"), tab="hyperparams", group="Network",
      label="Critic widths", kind="int_list", default=list(_PPO["critic"]["hidden_dims"]),
      low=8, high=2048, step=16, count_min=1, count_max=6,
      hint="Hidden layer sizes of the value MLP.",
    ),
    Field(
      path=("hyperparams", "encoder_hidden"), tab="hyperparams", group="Network",
      label="Encoder widths", kind="int_list", default=list(actor["encoder_hidden_dims"]),
      low=8, high=2048, step=16, count_min=1, count_max=6,
      hint="Hidden layer sizes of the privileged encoder.",
    ),
  ]


def _all_fields() -> tuple[Field, ...]:
  """Every field, in the order the page shows them."""
  fields: list[Field] = []
  for group in (
    _reward_fields(),
    _curriculum_fields(),
    _observation_fields(),
    _randomization_fields(),
    _terrain_fields(),
    _simulation_fields(),
    _hyper_fields(),
  ):
    fields.extend(group)
  return tuple(fields)


def _ramp_target_from_field(field: Field) -> dict | None:
  """One catalog entry for a numeric reward or hyperparam field."""
  if field.kind not in ("float", "int") or not field.path:
    return None
  if field.path[0] == "rewards" and len(field.path) == 3:
    target_id = ".".join(field.path)
  elif (
    field.path[0] == "hyperparams"
    and len(field.path) == 2
    and field.path[1] in _RAMP_HYPER_KEYS
  ):
    target_id = ".".join(field.path)
  else:
    return None
  return {
    "id": target_id,
    "label": field.label,
    "tab": field.tab,
    "low": field.low,
    "high": field.high,
    "step": field.step,
    "whole": field.whole,
  }


FIELDS = _all_fields()
_RAMP_TARGETS = tuple(
  item
  for field in FIELDS
  if (item := _ramp_target_from_field(field)) is not None
)
