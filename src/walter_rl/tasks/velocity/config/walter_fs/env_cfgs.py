"""Full-scale WaLTER velocity environment configurations."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import torch
from dataclasses import replace
from itertools import combinations
from typing import Literal

from mjlab.actuator import DcMotorActuatorCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import (
  JointPositionActionCfg,
  JointVelocityActionCfg,
  RelativeJointPositionActionCfg,
)
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  GridPatternCfg,
  ObjRef,
  RayCastSensorCfg,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.terrains.config import (
  box_random_grid,
  flat,
  pyramid_stairs,
  pyramid_stairs_inv,
  random_rough,
  wave_terrain,
)
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from walter_rl.tasks.velocity.mdp.curriculums import (
  face_tile_forward,
  gate_phase_a_columns,
  latch_spawn_yaw,
  log_teacher_schedule,
  terrain_levels_with_bump_gate,
  update_bump_wheel_phase,
  write_cot_weight,
)
from walter_rl.tasks.velocity.mdp.wheel_lock import LockableWheelVelocityActionCfg
from walter_rl.tasks.velocity.mdp.course import course_generator_cfg
from walter_rl.tasks.velocity.mdp.speed_bump import BoxSpeedBumpCfg, HfSpeedBumpRoundCfg
from walter_rl.assets.walter_fs.walter_constants import (
  HIP_ACTION_SCALE,
  HIP_ANGLE_LIMIT,
  KNEE_ACTION_SCALE,
  KNEE_VELOCITY_ACTION_SCALE,
  KNEE_VELOCITY_GAIN,
  RIDE_HEIGHT_MAX,
  RIDE_HEIGHT_MIN,
  WHEEL_ACTION_SCALE,
  get_walter_fs_robot_cfg,
)
from walter_rl.tasks.velocity.mdp import (
  climb_vz,
  drive_forward,
  drive_state_outside_band,
  drive_state_rate_l2,
  body_ang_vel_xy_l2,
  clipped_height_scan,
  cost_of_transport,
  cost_of_transport_metric,
  body_roll_l2,
  hip_inward,
  hip_outward_stance,
  finite_builtin_sensor,
  finite_height_scan,
  finite_joint_pos_rel,
  finite_joint_vel_rel,
  finite_projected_gravity,
  mechanical_power,
  motor_torques,
  physics_parameters,
  KneeStuckTumble,
  track_body_forward,
  reverse_drive,
  stuck_x_velocity,
  track_yaw_rate,
  gated_track_teacher_action,
  head_level,
  hold_spawn_heading,
  orientation_error,
  joint_pos_sincos,
  teacher_policy_action,
  predictive_knee_tumble,
  torso_contact_flag,
  spawn_heading_error,
  teacher_action_mse,
  SkillTerrainCurriculum,
  accumulate_skill_progress,
  spawn_skill_pose,
  TraversalTerrainCurriculum,
  accumulate_traversal_progress,
  spawn_traversal_pose,
  terrain_levels_along_spawn,
  terrain_levels_hold_max,
  wheel_contact_flags,
  wheel_contact_force,
  wheel_contact_fraction,
  wheel_slip,
  track_lin_vel_xy,
  wrap_terrain_levels,
  nominal_ride_height,
  track_ride_height,
  limb_torque_l2,
  wheel_wheel_collision,
  tumble_applied,
  non_finite_root,
  knee_tumble,
  knee_tumble_reverse,
  knee_waste,
)

# ---------------------------------------------------------------------------
# Reward weights — tune here. Weight 0 keeps the term registered but pays nothing.
# ---------------------------------------------------------------------------

# Privileged 16-D teacher (--teacher training).
TEACHER_FORWARD_TRACK_WEIGHT = 2.0
TEACHER_YAW_TRACK_WEIGHT = 1.5
TEACHER_UPRIGHT_WEIGHT = -1.0  # 1 + g_z is 0 level, 1 on the side.
TEACHER_WHEEL_CONTACT_WEIGHT = 1.5  # Eight of eight wheels on ground → full weight.
TEACHER_ACTION_RATE_WEIGHT = -0.1
TEACHER_LIMB_TORQUE_WEIGHT = -1.0e-4
TEACHER_ROLL_PITCH_WEIGHT = -0.01
# Raw term is ``min(1, (F/25)²)``; weight scales the capped penalty.
TEACHER_TORSO_CONTACT_WEIGHT = -0.5
TEACHER_TORSO_CONTACT_FORCE_REF_N = 25.0
TEACHER_SLIP_WEIGHT = -0.5
TEACHER_HIP_STANCE_WEIGHT = -0.5
TEACHER_BODY_ROLL_WEIGHT = -2.0
TEACHER_WHEEL_COLLISION_WEIGHT = -1.0
TEACHER_COT_WEIGHT = 0.0  # Scheduled via curriculum; base registration weight.
TEACHER_RIDE_HEIGHT_WEIGHT = 0.2

# 17-D student (TeacherStudentEnv) and shared simple velocity rewards.
FORWARD_TRACK_WEIGHT = 2.0  # Body-x speed vs command.
HEADING_HOLD_WEIGHT = 0.0  # Spawn heading, except while tumbling.
YAW_TRACK_WEIGHT = 1.0
UPRIGHT_WEIGHT = 0.2
ACTION_RATE_WEIGHT = -1.0  # Joint command changes (50 Hz policy).
HEAD_LEVEL_WEIGHT = -0.01
WHEEL_COLLISION_WEIGHT = -1.0
KNEE_STUCK_TUMBLE_WEIGHT = 0.0
TRACK_TEACHER_WEIGHT = 1.0  # Match PD teacher; kernel in [0, 1], peak ~0.5.
PREDICTIVE_KNEE_TUMBLE_WEIGHT = 2.0
STUCK_SPEED_WEIGHT = -1.0
REVERSE_DRIVE_WEIGHT = -5.0  # Squared backward speed while commanded forward.
DRIVE_STATE_RATE_WEIGHT = -0.05
DRIVE_STATE_BAND_WEIGHT = -0.2  # Raw drive_state outside ±0.5.

# Base rough velocity scene (PD play and scene builders).
ROUGH_TRACK_LIN_VEL_XY_WEIGHT = 2.0
ROUGH_YAW_TRACK_WEIGHT = 1.0
ROUGH_UPRIGHT_WEIGHT = 0.1
ROUGH_ACTION_RATE_WEIGHT = -0.02
ROUGH_RIDE_HEIGHT_WEIGHT = 0.2
ROUGH_HEAD_LEVEL_WEIGHT = -1.0
ROUGH_KNEE_TUMBLE_WEIGHT = 3.0
ROUGH_KNEE_TUMBLE_REVERSE_WEIGHT = -2.0
ROUGH_KNEE_WASTE_WEIGHT = -6.0
ROUGH_CLIMB_VZ_WEIGHT = 1.5
ROUGH_DRIVE_FORWARD_WEIGHT = 1.0

# Kernel widths (not reward weights).
HEADING_HOLD_STD = 0.5
TRACK_TEACHER_STD = 1.0
_LIN_VEL_STD = math.sqrt(0.25)
_ANG_VEL_STD = math.sqrt(0.5)
_STUCK_SPEED_STD = 0.1

_HIP_WAIST_JOINTS = (r".*_hip", "waist")
_KNEE_JOINTS = (r".*_knee",)
_LEGGED_REWARD_TERMS = (
  "pose",
  "body_ang_vel",
  "angular_momentum",
  "dof_pos_limits",
  "air_time",
  "foot_clearance",
  "foot_swing_height",
  "foot_slip",
  "soft_landing",
)
_WHEEL_GEOMS = (
  "fr_wheel1_col",
  "fr_wheel2_col",
  "fl_wheel1_col",
  "fl_wheel2_col",
  "br_wheel1_col",
  "br_wheel2_col",
  "bl_wheel1_col",
  "bl_wheel2_col",
)
_CRITIC_FOOT_TERMS = (
  "foot_height",
  "foot_air_time",
  "foot_contact",
  "foot_contact_forces",
)

# Stair-heavy curriculum. Flat is only a soft landing pad between climbs.
_WALTER_FS_STAIRS_TERRAINS_CFG = TerrainGeneratorCfg(
  size=(8.0, 8.0),
  border_width=20.0,
  num_rows=10,
  num_cols=3,
  curriculum=True,
  sub_terrains={
    "flat": flat(proportion=0.15),
    "pyramid_stairs": pyramid_stairs(
      proportion=0.425, step_height_range=(0.06, 0.18)
    ),
    "pyramid_stairs_inv": pyramid_stairs_inv(
      proportion=0.425, step_height_range=(0.06, 0.18)
    ),
  },
  add_lights=True,
)


def walter_fs_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the rough-terrain WaLTER velocity config, with an optional play mode."""
  cfg = make_velocity_env_cfg()
  _configure_sim(cfg)
  _configure_scene(cfg)
  _configure_actions(cfg)
  _configure_commands(cfg)
  _configure_observations(cfg)
  _configure_rewards(cfg)
  _configure_terminations(cfg)
  if play:
    _apply_play_mode(cfg)
  return cfg


def walter_fs_rough_test_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Rough terrain with every third difficulty row, including both ends.

  Training starts every environment in the drive pool on row 0. Leaving a
  tile does not end the episode. Climb rows spawn on an approach.
  """
  cfg = walter_fs_rough_env_cfg(play=play)
  _keep_every_third_terrain_row(cfg)
  _scale_stairs(cfg, 1.5)
  _swap_noise_for_random_grid(cfg)
  cfg.terminations.pop("out_of_terrain_bounds", None)
  if not play:
    assert cfg.scene.terrain is not None
    cfg.scene.terrain.max_init_terrain_level = 0
    _configure_rough_test_curriculum(cfg)
  return cfg


def walter_fs_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the flat-ground WaLTER velocity config used for early smoke tests."""
  cfg = walter_fs_rough_env_cfg(play=play)
  _switch_to_flat_terrain(cfg)
  return cfg


def walter_fs_stairs_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the stair-heavy WaLTER velocity config for climb finetuning."""
  cfg = make_velocity_env_cfg()
  _configure_sim(cfg)
  _configure_scene(cfg)
  _switch_to_stairs_terrain(cfg)
  _configure_actions(cfg)
  _configure_commands(cfg)
  # Bias stairs practice toward driving forward into climbs.
  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.rel_forward_envs = 0.8
  # Hold at hardest row when cleared so curriculum means can max out.
  cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
    func=terrain_levels_hold_max,
    params={"command_name": "twist"},
  )
  _configure_observations(cfg)
  _configure_rewards(cfg)
  _configure_terminations(cfg)
  if play:
    _apply_play_mode(cfg)
  return cfg


_COURSE_SPEED_M_S = 1.0


def walter_fs_course_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Straight evaluation lane. The command is 1 m/s with no yaw."""
  cfg = walter_fs_rough_env_cfg(play=play)
  _install_course_terrain(cfg)
  _pin_course_command(cfg)
  return cfg


def _install_course_terrain(cfg: ManagerBasedRlEnvCfg) -> None:
  """Replace the grid with the single course tile and spawn on the run-up."""
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "generator"
  cfg.scene.terrain.terrain_generator = course_generator_cfg()
  cfg.scene.terrain.max_init_terrain_level = 0
  cfg.curriculum.pop("terrain_levels", None)
  cfg.terminations.pop("out_of_terrain_bounds", None)
  cfg.viewer.distance = 6.0
  cfg.viewer.elevation = -15.0
  _pin_course_spawn(cfg)


def _pin_course_spawn(cfg: ManagerBasedRlEnvCfg) -> None:
  """Keep the reset on the run-up, facing tile +x."""
  pose = cfg.events["reset_base"].params["pose_range"]
  pose["x"] = (0.0, 0.0)
  pose["y"] = (0.0, 0.0)
  pose["yaw"] = (0.0, 0.0)


def _pin_course_command(cfg: ManagerBasedRlEnvCfg) -> None:
  """Hold a 1 m/s forward command. Lateral speed and yaw stay at zero."""
  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.heading_command = False
  twist.rel_standing_envs = 0.0
  twist.rel_heading_envs = 0.0
  twist.rel_forward_envs = 0.0
  twist.rel_world_envs = 0.0
  twist.rel_max_ride_height_envs = 1.0
  twist.lin_vel_x_power = 1.0
  twist.zero_ang_vel_prob = 1.0
  twist.resampling_time_range = (1.0e6, 1.0e6 + 1.0)
  twist.ranges.lin_vel_x = (_COURSE_SPEED_M_S, _COURSE_SPEED_M_S)
  twist.ranges.lin_vel_y = (0.0, 0.0)
  twist.ranges.ang_vel_z = (0.0, 0.0)
  twist.ranges.heading = None
  if twist.ranges.ride_height is not None:
    twist.ranges.ride_height = (1.0, 1.0)


RlSceneName = Literal["flat", "rough", "rough-test", "stairs", "teacher", "course"]


def walter_fs_rl_env_cfg(
  play: bool = False,
  task: RlSceneName = "flat",
) -> ManagerBasedRlEnvCfg:
  """Forward task on ``task`` terrain, with the trained action layout.

  Yaw rate is zero on three quarters of commands. The rest are drawn from
  the yaw range.

  Hips, absolute knees, and wheels match ``FullBodyPdController``.
  ``waist`` is fixed at 0 degrees and is not an action.
  Actor and critic both include the torso terrain-height scan. Flat ground
  keeps that sensor too, so the observation width matches the rough scenes.
  """
  scenes = {
    "flat": walter_fs_flat_env_cfg,
    "rough": walter_fs_rough_env_cfg,
    "rough-test": walter_fs_rough_test_env_cfg,
    "stairs": walter_fs_stairs_env_cfg,
    "teacher": walter_fs_teacher_terrain_env_cfg,
    "course": walter_fs_course_env_cfg,
  }
  cfg = scenes[task](play=play)
  _configure_simple_commands(cfg)
  _configure_simple_rewards(cfg)
  _add_terrain_scan_observation(cfg)
  # Imported inside the function. The PD env module imports this one.
  from walter_rl.control.full_body_pd.env import _add_waist_lock
  from walter_rl.control.full_body_pd.gains import default_gains

  _add_waist_lock(cfg, default_gains())
  # Rough-test installs its own level curriculum in the scene config.
  if task != "rough-test":
    _track_spawn_heading(cfg)
    _pin_hard_inverted_stairs(cfg)
  if task == "course":
    _pin_course_command(cfg)
  return cfg


def _configure_traversal_curriculum(cfg: ManagerBasedRlEnvCfg) -> None:
  """Replace the frozen heading curriculum with fixed-column traversal."""
  cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
    func=TraversalTerrainCurriculum,
  )
  cfg.events["traversal_progress"] = EventTermCfg(
    func=accumulate_traversal_progress,
    mode="step",
  )
  cfg.events["traversal_spawn"] = EventTermCfg(
    func=spawn_traversal_pose,
    mode="reset",
  )


def _configure_rough_test_curriculum(cfg: ManagerBasedRlEnvCfg) -> None:
  """Drive on low rows, climb from an approach on the tall rows."""
  cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
    func=SkillTerrainCurriculum,
    params={"command_name": "twist"},
  )
  cfg.events["skill_progress"] = EventTermCfg(
    func=accumulate_skill_progress,
    mode="step",
  )
  cfg.events["skill_spawn"] = EventTermCfg(
    func=spawn_skill_pose,
    mode="reset",
  )


def _configure_rough_training_scene(
  cfg: ManagerBasedRlEnvCfg,
  *,
  play: bool,
) -> None:
  """Rough training mix and fixed-column traversal curriculum."""
  _configure_rough_training_terrain(cfg)
  if not play:
    _configure_traversal_curriculum(cfg)


def _terrain_scene_cfg(task: RlSceneName, *, play: bool) -> ManagerBasedRlEnvCfg:
  """Ground layout for ``task``, including the rough training column mix."""
  scenes = {
    "flat": walter_fs_flat_env_cfg,
    "rough": walter_fs_rough_env_cfg,
    "rough-test": walter_fs_rough_test_env_cfg,
    "stairs": walter_fs_stairs_env_cfg,
    "teacher": walter_fs_teacher_terrain_env_cfg,
    "course": walter_fs_course_env_cfg,
  }
  cfg = scenes[task](play=play)
  if task == "rough":
    _configure_rough_training_scene(cfg, play=play)
  return cfg


def _track_spawn_heading(cfg: ManagerBasedRlEnvCfg) -> None:
  """Promote terrain only for travel along the spawn yaw."""
  term = cfg.curriculum.get("terrain_levels")
  if term is None:
    return
  term.func = terrain_levels_along_spawn


def _pin_hard_inverted_stairs(cfg: ManagerBasedRlEnvCfg) -> None:
  """Keep 80% of inverted-stair environments on the hardest row."""
  term = cfg.curriculum.get("terrain_levels")
  if term is None:
    return
  term.func = wrap_terrain_levels(term.func)


def walter_fs_teacher_env_cfg(
  play: bool = False,
  task: RlSceneName = "flat",
) -> ManagerBasedRlEnvCfg:
  """Velocity task on ``task`` terrain, matching a scan-conditioned PD target.

  Actor and critic share front and rear height grids, proprioception, the
  twist command, and the applied tumble bit over 0.5 s. The action term is
  the 17-D student command; the env decodes it into the 16-D plant command.

  On a flat scan the stored teacher action is the reactive PD. When the
  match gate is off, that action is the same PD command with tumble forced
  on. ``track_teacher`` matches it at ``TRACK_TEACHER_WEIGHT`` either way.
  ``predictive_knee_tumble`` still pays for knee rate when an upward step is ahead.
  ``knee_stuck_tumble`` remains the lag recovery signal.   ``drive_state_rate_l2``
  and ``drive_state_outside_band`` charge the raw sample so a tumble can leave
  the wheeled band and stay there. ``reverse_drive`` charges backward body
  speed while the command is forward.
  """
  cfg = walter_fs_rl_env_cfg(play=play, task=task)
  if task == "rough":
    _configure_rough_training_scene(cfg, play=play)
  _install_split_scans(cfg)
  _configure_teacher_observations(cfg)
  cfg.rewards["track_teacher"] = RewardTermCfg(
    func=gated_track_teacher_action,
    weight=TRACK_TEACHER_WEIGHT,
    params={"std": TRACK_TEACHER_STD, "sensor_name": "terrain_scan_front"},
  )
  cfg.rewards["predictive_knee_tumble"] = RewardTermCfg(
    func=predictive_knee_tumble,
    weight=PREDICTIVE_KNEE_TUMBLE_WEIGHT,
    params={
      "command_name": "twist",
      "asset_cfg": SceneEntityCfg("robot", joint_names=_KNEE_JOINTS),
    },
  )
  cfg.rewards["drive_state_rate_l2"] = RewardTermCfg(
    func=drive_state_rate_l2,
    weight=DRIVE_STATE_RATE_WEIGHT,
  )
  cfg.rewards["drive_state_outside_band"] = RewardTermCfg(
    func=drive_state_outside_band,
    weight=DRIVE_STATE_BAND_WEIGHT,
  )
  cfg.rewards["reverse_drive"] = RewardTermCfg(
    func=reverse_drive,
    weight=REVERSE_DRIVE_WEIGHT,
    params={
      "command_name": "twist",
      "asset_cfg": SceneEntityCfg("robot"),
    },
  )
  cfg.metrics["teacher_action_mse"] = MetricsTermCfg(func=teacher_action_mse)
  cfg.metrics["spawn_heading_error"] = MetricsTermCfg(
    func=spawn_heading_error,
    params={"asset_cfg": SceneEntityCfg("robot")},
  )
  return cfg


_HIP_JOINTS = (r".*_hip",)
_ACTUATED_JOINTS = (r".*_hip", r".*_knee", r".*_axle[12]")


def _configure_teacher_observations(cfg: ManagerBasedRlEnvCfg) -> None:
  """Split height scans and proprioception for actor and critic."""
  cfg.observations["actor"].terms = _teacher_student_terms(cfg, noisy=True)
  cfg.observations["critic"].terms = _teacher_student_terms(cfg, noisy=False)


def _teacher_student_terms(
  cfg: ManagerBasedRlEnvCfg,
  *,
  noisy: bool,
) -> dict[str, ObservationTermCfg]:
  """17-D student observations: split scans plus the decoded plant command."""
  return _scan_policy_terms(cfg, noisy=noisy)


def _scan_policy_terms(
  cfg: ManagerBasedRlEnvCfg,
  *,
  noisy: bool,
) -> dict[str, ObservationTermCfg]:
  """Front and rear height grids, proprioception, command, and tumble memory."""
  return {
    "height_scan_front": _split_height_scan_term("terrain_scan_front", noisy=noisy),
    "height_scan_rear": _split_height_scan_term("terrain_scan_rear", noisy=noisy),
    "projected_gravity": _projected_gravity_term(noisy=noisy),
    "base_ang_vel": _gyro_term(noisy=noisy),
    "hip_pos": _hip_pos_term(noisy=noisy),
    "knee_sincos": ObservationTermCfg(
      func=joint_pos_sincos,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=_KNEE_JOINTS)},
    ),
    "command": ObservationTermCfg(
      func=mdp.generated_commands,
      params={"command_name": "twist"},
    ),
    "actions": ObservationTermCfg(func=teacher_policy_action),
    "tumble_applied": _tumble_memory_term(cfg),
  }


def _gyro_term(*, noisy: bool) -> ObservationTermCfg:
  """IMU angular velocity. The actor term gets the velocity-task gyro noise."""
  return ObservationTermCfg(
    func=finite_builtin_sensor,
    params={"sensor_name": "robot/imu_ang_vel"},
    noise=Unoise(n_min=-0.2, n_max=0.2) if noisy else None,
  )


def _hip_pos_term(*, noisy: bool) -> ObservationTermCfg:
  """Hip angle relative to the default pose. Actor encoders are biased."""
  return ObservationTermCfg(
    func=finite_joint_pos_rel,
    params={
      "biased": noisy,
      "asset_cfg": SceneEntityCfg("robot", joint_names=_HIP_JOINTS),
    },
  )


# Outward face distance in each segment's body frame (+x forward).
# The long box ends 0.46 m ahead of the waist. The short box ends 0.15 m aft of the root.
_FRONT_FACE_X = 0.46
_BACK_FACE_X = 0.15
_SPLIT_SCAN_GAP = 0.1
_SPLIT_SCAN_SIZE = (1.0, 1.0)
# Eight samples along each axis on a 1 m field (64 rays total).
_SPLIT_SCAN_RESOLUTION = _SPLIT_SCAN_SIZE[0] / 7.0
_FRONT_SCAN_OFFSET_X = _FRONT_FACE_X + _SPLIT_SCAN_GAP + _SPLIT_SCAN_SIZE[0] / 2
_REAR_SCAN_OFFSET_X = -(_BACK_FACE_X + _SPLIT_SCAN_GAP + _SPLIT_SCAN_SIZE[0] / 2)


def _install_split_scans(cfg: ManagerBasedRlEnvCfg) -> None:
  """Replace the torso height grid with the front and rear fields."""
  sensors = [
    sensor
    for sensor in (cfg.scene.sensors or ())
    if sensor.name != "terrain_scan"
  ]
  names = {sensor.name for sensor in sensors}
  if "terrain_scan_front" not in names:
    sensors.append(
      _split_scan_sensor("terrain_scan_front", "front_torso", _FRONT_SCAN_OFFSET_X)
    )
  if "terrain_scan_rear" not in names:
    sensors.append(
      _split_scan_sensor("terrain_scan_rear", "back_torso", _REAR_SCAN_OFFSET_X)
    )
  cfg.scene.sensors = tuple(sensors)


def _split_scan_sensor(name: str, body: str, offset_x: float) -> RayCastSensorCfg:
  """One yaw-aligned 1 m × 1 m height grid with 64 rays."""
  return RayCastSensorCfg(
    name=name,
    frame=ObjRef(type="body", name=body, entity="robot"),
    ray_alignment="yaw",
    pattern=GridPatternCfg(
      size=_SPLIT_SCAN_SIZE,
      resolution=_SPLIT_SCAN_RESOLUTION,
      offset=(offset_x, 0.0),
    ),
    max_distance=_TERRAIN_SCAN_MAX_DISTANCE,
    exclude_parent_body=True,
    include_geom_groups=(0,),
    debug_vis=True,
    debug_vis_enabled=True,
  )


_TUMBLE_MEMORY_S = 0.5


def _tumble_memory_term(cfg: ManagerBasedRlEnvCfg) -> ObservationTermCfg:
  """Applied tumble bit for the last ``_TUMBLE_MEMORY_S``, oldest first."""
  step_dt = cfg.sim.mujoco.timestep * cfg.decimation
  return ObservationTermCfg(
    func=tumble_applied,
    history_length=max(1, math.ceil(_TUMBLE_MEMORY_S / step_dt)),
  )


def _projected_gravity_term(*, noisy: bool) -> ObservationTermCfg:
  """Torso gravity direction. The actor term gets the velocity-task IMU noise."""
  return ObservationTermCfg(
    func=finite_projected_gravity,
    params={"asset_cfg": SceneEntityCfg("robot")},
    noise=Unoise(n_min=-0.05, n_max=0.05) if noisy else None,
  )


def _split_height_scan_term(sensor_name: str, *, noisy: bool) -> ObservationTermCfg:
  """Height of one split scan, scaled by the ray max distance."""
  return ObservationTermCfg(
    func=finite_height_scan,
    params={"sensor_name": sensor_name},
    noise=Unoise(n_min=-0.1, n_max=0.1) if noisy else None,
    scale=1.0 / _TERRAIN_SCAN_MAX_DISTANCE,
  )


_TERRAIN_SCAN_SIZE = (2.4, 1.2)
_TERRAIN_SCAN_RESOLUTION = 0.1
_TERRAIN_SCAN_OFFSET = (0.4, 0.0)
_TERRAIN_SCAN_MAX_DISTANCE = 5.0


def _add_terrain_scan_observation(cfg: ManagerBasedRlEnvCfg) -> None:
  """Put the torso terrain-height grid in the actor and the critic.

  Flat scenes drop the scan because the PD task never reads it. The policy
  needs the same grid on every scene, placed just before the knee encoding.
  """
  _ensure_terrain_scan_sensor(cfg)
  for group_name in ("actor", "critic"):
    _install_height_scan(cfg, group_name)


def _ensure_terrain_scan_sensor(cfg: ManagerBasedRlEnvCfg) -> None:
  """Restore the torso scan when a flat scene has removed it."""
  sensors = list(cfg.scene.sensors or ())
  if any(sensor.name == "terrain_scan" for sensor in sensors):
    return
  sensors.append(_terrain_scan_sensor())
  cfg.scene.sensors = tuple(sensors)


def _install_height_scan(cfg: ManagerBasedRlEnvCfg, group_name: str) -> None:
  """Insert ``height_scan`` immediately before ``knee_sincos``."""
  terms = cfg.observations[group_name].terms
  existing = terms.pop("height_scan", None)
  knee = terms.pop("knee_sincos", None)
  terms["height_scan"] = existing if existing is not None else _height_scan_term(
    noisy=group_name == "actor"
  )
  if knee is not None:
    terms["knee_sincos"] = knee


def _height_scan_term(*, noisy: bool) -> ObservationTermCfg:
  """Terrain height above each ray, scaled by the scan's max distance."""
  return ObservationTermCfg(
    func=finite_height_scan,
    params={"sensor_name": "terrain_scan"},
    noise=Unoise(n_min=-0.1, n_max=0.1) if noisy else None,
    scale=1.0 / _TERRAIN_SCAN_MAX_DISTANCE,
  )


def _terrain_scan_sensor() -> RayCastSensorCfg:
  """Torso grid looking 1.6 m ahead and 0.8 m behind."""
  return RayCastSensorCfg(
    name="terrain_scan",
    frame=ObjRef(type="body", name="back_torso", entity="robot"),
    ray_alignment="yaw",
    pattern=GridPatternCfg(
      size=_TERRAIN_SCAN_SIZE,
      resolution=_TERRAIN_SCAN_RESOLUTION,
      offset=_TERRAIN_SCAN_OFFSET,
    ),
    max_distance=_TERRAIN_SCAN_MAX_DISTANCE,
    exclude_parent_body=True,
    include_geom_groups=(0,),
    debug_vis=True,
    debug_vis_enabled=True,
  )


# Cube root of a unit uniform draw on [-1, 1] m/s body-frame forward.
_TRAIN_LIN_VEL_X = (-1.0, 1.0)
_TRAIN_LIN_VEL_X_POWER = 1.0 / 3.0
# Uniform yaw rate, rad/s. One quarter of resamples are forced to zero.
_TRAIN_ANG_VEL_Z = (-1.0, 1.0)
_TRAIN_ZERO_YAW_PROB = 0.25
_TRAIN_STANDING_PROB = 0.15


def _configure_simple_commands(cfg: ManagerBasedRlEnvCfg) -> None:
  """Sample body-frame forward speed, and a yaw rate on three quarters of draws.

  Forward speed is drawn from -1 to 1 m/s with a cube-root bias. Yaw rate
  is uniform on ±1 rad/s, then set to zero on 25% of resamples. Fifteen
  percent of resamples are a full stop, which also zeros yaw.
  """
  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.heading_command = False
  twist.rel_standing_envs = _TRAIN_STANDING_PROB
  twist.rel_heading_envs = 0.0
  twist.rel_forward_envs = 0.0
  twist.rel_world_envs = 0.0
  twist.rel_max_ride_height_envs = 0.0
  twist.lin_vel_x_power = _TRAIN_LIN_VEL_X_POWER
  twist.zero_ang_vel_prob = _TRAIN_ZERO_YAW_PROB
  twist.ranges.lin_vel_x = _TRAIN_LIN_VEL_X
  twist.ranges.lin_vel_y = (0.0, 0.0)
  twist.ranges.ang_vel_z = _TRAIN_ANG_VEL_Z
  twist.ranges.heading = None
  twist.ranges.ride_height = None
  cfg.curriculum.pop("command_vel", None)


def _configure_simple_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
  """Track body forward speed and yaw rate, and pay for a tumble while stuck."""
  cfg.rewards = {
    "track_linear_velocity": RewardTermCfg(
      func=track_body_forward,
      weight=FORWARD_TRACK_WEIGHT,
      params={
        "command_name": "twist",
        "std": _LIN_VEL_STD,
        "asset_cfg": SceneEntityCfg("robot"),
      },
    ),
    "hold_spawn_heading": RewardTermCfg(
      func=hold_spawn_heading,
      weight=HEADING_HOLD_WEIGHT,
      params={"std": HEADING_HOLD_STD, "asset_cfg": SceneEntityCfg("robot")},
    ),
    "track_angular_velocity": RewardTermCfg(
      func=track_yaw_rate,
      weight=YAW_TRACK_WEIGHT,
      params={"command_name": "twist", "std": _ANG_VEL_STD},
    ),
    "upright": RewardTermCfg(
      func=mdp.upright,
      weight=UPRIGHT_WEIGHT,
      params={
        "std": math.sqrt(0.2),
        "asset_cfg": SceneEntityCfg("robot", body_names=("back_torso",)),
      },
    ),
    "action_rate_l2": RewardTermCfg(
      func=mdp.action_rate_l2,
      weight=ACTION_RATE_WEIGHT,
    ),
    "head_level": RewardTermCfg(
      func=head_level,
      weight=HEAD_LEVEL_WEIGHT,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=("waist",))},
    ),
    "wheel_wheel_collision": RewardTermCfg(
      func=wheel_wheel_collision,
      weight=WHEEL_COLLISION_WEIGHT,
    ),
    "knee_stuck_tumble": RewardTermCfg(
      func=KneeStuckTumble,
      weight=KNEE_STUCK_TUMBLE_WEIGHT,
      params={
        "command_name": "twist",
        "asset_cfg": SceneEntityCfg("robot", joint_names=_KNEE_JOINTS),
      },
    ),
    "stuck_x_velocity": RewardTermCfg(
      func=stuck_x_velocity,
      weight=STUCK_SPEED_WEIGHT,
      params={
        "command_name": "twist",
        "std": _STUCK_SPEED_STD,
        "asset_cfg": SceneEntityCfg("robot"),
      },
    ),
  }


def _configure_sim(cfg: ManagerBasedRlEnvCfg) -> None:
  """Give the wheel contacts a bit more solver budget than the factory default."""
  cfg.sim.mujoco.ccd_iterations = 100
  cfg.sim.mujoco.impratio = 10
  cfg.sim.mujoco.cone = "elliptic"
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.nconmax = 256


def _configure_scene(cfg: ManagerBasedRlEnvCfg) -> None:
  """Attach the FS robot, terrain scan, and a torso/head ground-contact sensor."""
  cfg.scene.entities = {"robot": get_walter_fs_robot_cfg()}
  cfg.scene.extent = 3.0
  _point_terrain_scan_at_torso(cfg)
  cfg.scene.sensors = tuple(
    sensor
    for sensor in (cfg.scene.sensors or ())
    if sensor.name != "foot_height_scan"
  ) + (_torso_ground_sensor(), _body_height_scan(), *_wheel_pair_sensors())

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    generator = cfg.scene.terrain.terrain_generator
    generator.curriculum = True
    # Start on the easier rows. Curriculum still promotes robots that drive far.
    cfg.scene.terrain.max_init_terrain_level = 2
    # Copy before editing so the shared mjlab preset dict stays intact.
    # Rise/run of 1 is a 45 deg face and tips this body. Cap near 24 deg.
    sub_terrains = dict(generator.sub_terrains)
    sub_terrains["hf_pyramid_slope"] = replace(
      sub_terrains["hf_pyramid_slope"], slope_range=(0.0, 0.45)
    )
    sub_terrains["hf_pyramid_slope_inv"] = replace(
      sub_terrains["hf_pyramid_slope_inv"], slope_range=(0.0, 0.45)
    )
    sub_terrains["wave_terrain"] = replace(
      sub_terrains["wave_terrain"], amplitude_range=(0.0, 0.12)
    )
    sub_terrains["pyramid_stairs"] = replace(
      sub_terrains["pyramid_stairs"], step_height_range=(0.0, 0.12)
    )
    sub_terrains["pyramid_stairs_inv"] = replace(
      sub_terrains["pyramid_stairs_inv"], step_height_range=(0.0, 0.12)
    )
    generator.sub_terrains = sub_terrains

  cfg.viewer.body_name = "back_torso"
  cfg.viewer.distance = 2.8
  cfg.viewer.elevation = -10.0

  # The factory foot-friction event has empty geom names and randomizes every
  # friction axis, which would wipe the low wheel rolling friction.
  cfg.events.pop("foot_friction", None)
  cfg.events["base_com"].params["asset_cfg"].body_names = ("back_torso",)


def _point_terrain_scan_at_torso(cfg: ManagerBasedRlEnvCfg) -> None:
  for sensor in cfg.scene.sensors or ():
    if sensor.name != "terrain_scan":
      continue
    assert isinstance(sensor, RayCastSensorCfg)
    assert isinstance(sensor.frame, ObjRef)
    sensor.debug_vis = True
    sensor.debug_vis_enabled = True
    sensor.frame.name = "back_torso"
    # Rear edge stays at -0.8 m. The extra length and a forward shift look
    # out to 1.6 m in front of the torso.
    sensor.pattern = GridPatternCfg(
      size=_TERRAIN_SCAN_SIZE,
      resolution=_TERRAIN_SCAN_RESOLUTION,
      offset=_TERRAIN_SCAN_OFFSET,
    )


def _body_height_scan() -> RayCastSensorCfg:
  """Small downward grid under the torso, used only by the ride-height reward."""
  return RayCastSensorCfg(
    name="body_height_scan",
    frame=ObjRef(type="body", name="back_torso", entity="robot"),
    ray_alignment="yaw",
    pattern=GridPatternCfg(size=(0.3, 0.2), resolution=0.1),
    max_distance=1.0,
    exclude_parent_body=True,
    include_geom_groups=(0,),
    debug_vis=False,
  )


def _wheel_pair_sensors() -> tuple[ContactSensorCfg, ...]:
  """One contact sensor for each unordered pair of wheel geoms."""
  sensors = []
  for index, (left, right) in enumerate(combinations(_WHEEL_GEOMS, 2)):
    sensors.append(
      ContactSensorCfg(
        name=f"wheel_pair_{index}",
        primary=ContactMatch(mode="geom", pattern=left, entity="robot"),
        secondary=ContactMatch(mode="geom", pattern=right, entity="robot"),
        fields=("found",),
        reduce="maxforce",
        num_slots=1,
        secondary_policy="error",
      )
    )
  return tuple(sensors)


def _torso_ground_sensor() -> ContactSensorCfg:
  return ContactSensorCfg(
    name="torso_ground_touch",
    primary=ContactMatch(
      mode="geom",
      pattern=(r"back_torso_bump_.*", r"front_torso_bump_.*"),
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
  )


def _configure_actions(cfg: ManagerBasedRlEnvCfg) -> None:
  """Hips hold a stance, knees wind, and wheels take a velocity command."""
  cfg.actions = {
    "hip_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=(r".*_hip",),
      scale=HIP_ACTION_SCALE,
      use_default_offset=True,
      clip={r".*_hip": (-HIP_ANGLE_LIMIT, HIP_ANGLE_LIMIT)},
    ),
    "knee_pos": RelativeJointPositionActionCfg(
      entity_name="robot",
      actuator_names=(r".*_knee",),
      scale=KNEE_ACTION_SCALE,
    ),
    "wheel_vel": JointVelocityActionCfg(
      entity_name="robot",
      actuator_names=(r".*_axle[12]",),
      scale=WHEEL_ACTION_SCALE,
      use_default_offset=False,
    ),
  }


def _configure_commands(cfg: ManagerBasedRlEnvCfg) -> None:
  """Track forward speed, yaw, and ride height. Lateral speed stays at zero."""
  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.rel_standing_envs = 0.02
  twist.rel_heading_envs = 0.2
  twist.rel_forward_envs = 0.55
  twist.rel_max_ride_height_envs = 0.65
  twist.heading_command = True
  twist.heading_control_stiffness = 0.5
  twist.ranges.lin_vel_x = (0.3, 1.0)
  twist.ranges.lin_vel_y = (0.0, 0.0)
  twist.ranges.ang_vel_z = (-1.0, 1.0)
  twist.ranges.heading = (-math.pi, math.pi)
  twist.ranges.ride_height = (0.0, 1.0)

  cfg.curriculum["command_vel"].params["velocity_stages"] = [
    {
      "step": 0,
      "lin_vel_x": (0.3, 1.0),
      "lin_vel_y": (0.0, 0.0),
      "ang_vel_z": (-1.0, 1.0),
    },
    {
      "step": 5000 * 24,
      "lin_vel_x": (-0.8, 1.5),
      "lin_vel_y": (0.0, 0.0),
      "ang_vel_z": (-1.2, 1.2),
    },
  ]


def _configure_observations(cfg: ManagerBasedRlEnvCfg) -> None:
  """Hide unbounded wheel and knee positions. Knees are reported as sin/cos."""
  for group_name in ("actor", "critic"):
    terms = cfg.observations[group_name].terms
    biased = group_name == "actor"
    terms["joint_pos"] = ObservationTermCfg(
      func=finite_joint_pos_rel,
      params={
        "biased": biased,
        "asset_cfg": SceneEntityCfg("robot", joint_names=_HIP_WAIST_JOINTS),
      },
      noise=Unoise(n_min=-0.01, n_max=0.01) if biased else None,
    )
    terms["knee_sincos"] = ObservationTermCfg(
      func=joint_pos_sincos,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=_KNEE_JOINTS)},
    )
    terms["joint_vel"].func = finite_joint_vel_rel
    terms["base_lin_vel"].func = finite_builtin_sensor
    terms["base_ang_vel"].func = finite_builtin_sensor
    terms["projected_gravity"].func = finite_projected_gravity
    if "height_scan" in terms:
      terms["height_scan"].func = finite_height_scan
  for term_name in _CRITIC_FOOT_TERMS:
    cfg.observations["critic"].terms.pop(term_name, None)


def _configure_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
  """Keep velocity tracking and uprightness. Drop legged-gait terms."""
  for term_name in _LEGGED_REWARD_TERMS:
    cfg.rewards.pop(term_name, None)
  # XY-only tracking: factory term also squares vz, which fights stair climbs.
  lin_std = cfg.rewards["track_linear_velocity"].params["std"]
  cfg.rewards["track_linear_velocity"] = RewardTermCfg(
    func=track_lin_vel_xy,
    weight=ROUGH_TRACK_LIN_VEL_XY_WEIGHT,
    params={"command_name": "twist", "std": lin_std},
  )
  cfg.rewards["track_angular_velocity"].weight = ROUGH_YAW_TRACK_WEIGHT
  cfg.rewards["upright"].weight = ROUGH_UPRIGHT_WEIGHT
  cfg.rewards["upright"].params["asset_cfg"].body_names = ("back_torso",)
  cfg.rewards["upright"].params["terrain_sensor_names"] = ("terrain_scan",)
  cfg.rewards["action_rate_l2"].weight = ROUGH_ACTION_RATE_WEIGHT
  cfg.rewards["track_ride_height"] = RewardTermCfg(
    func=track_ride_height,
    weight=ROUGH_RIDE_HEIGHT_WEIGHT,
    params={
      "command_name": "twist",
      "std": 0.05,
      "sensor_name": "body_height_scan",
      "height_range": (RIDE_HEIGHT_MIN, RIDE_HEIGHT_MAX),
    },
  )
  cfg.rewards["head_level"] = RewardTermCfg(
    func=head_level,
    weight=ROUGH_HEAD_LEVEL_WEIGHT,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=("waist",)),
    },
  )
  cfg.rewards["wheel_wheel_collision"] = RewardTermCfg(
    func=wheel_wheel_collision,
    weight=WHEEL_COLLISION_WEIGHT,
  )
  # Oriented, terrain+command gated tumble. Prefer front-down (+qdot when
  # driving forward). Penalize reverse tumble; waste only on the flat column.
  _knee_params = {
    "velocity_scale": 6.0,
    "command_name": "twist",
    "sensor_name": "terrain_scan",
    "rough_eps": 0.04,
    "min_forward_cmd": 0.2,
    "min_terrain_level": 2,
    "min_body_vx": 0.2,
    "asset_cfg": SceneEntityCfg("robot", joint_names=_KNEE_JOINTS),
  }
  cfg.rewards["knee_tumble"] = RewardTermCfg(
    func=knee_tumble,
    weight=ROUGH_KNEE_TUMBLE_WEIGHT,
    params=dict(_knee_params),
  )
  cfg.rewards["knee_tumble_reverse"] = RewardTermCfg(
    func=knee_tumble_reverse,
    weight=ROUGH_KNEE_TUMBLE_REVERSE_WEIGHT,
    params=dict(_knee_params),
  )
  cfg.rewards["knee_waste"] = RewardTermCfg(
    func=knee_waste,
    weight=ROUGH_KNEE_WASTE_WEIGHT,
    params=dict(_knee_params),
  )
  cfg.rewards["climb_vz"] = RewardTermCfg(
    func=climb_vz,
    weight=ROUGH_CLIMB_VZ_WEIGHT,
    params={
      "sensor_name": "terrain_scan",
      "rise_eps": 0.04,
    },
  )
  cfg.rewards["drive_forward"] = RewardTermCfg(
    func=drive_forward,
    weight=ROUGH_DRIVE_FORWARD_WEIGHT,
    params={"command_name": "twist"},
  )


def _configure_terminations(cfg: ManagerBasedRlEnvCfg) -> None:
  # World-frame tilt. Steep slopes legitimately pitch the body, so this only
  # catches a near-flip. Belly bumps cover a face-plant on the rough task.
  cfg.terminations["fell_over"].params["limit_angle"] = math.radians(100.0)
  cfg.terminations["torso_contact"] = TerminationTermCfg(
    func=mdp.illegal_contact,
    params={"sensor_name": "torso_ground_touch", "force_threshold": 20.0},
  )
  cfg.terminations["non_finite"] = TerminationTermCfg(
    func=non_finite_root,
    params={"asset_cfg": SceneEntityCfg("robot")},
  )


# Rough training stairs. Row 0 is 6 cm and row 9 is 22 cm. The generator
# interpolates the rows between. rough-test tops out at 0.18 m.
_ROUGH_TRAIN_STAIR_HEIGHT = (0.06, 0.22)
# One column per type. Proportions only set how many robots spawn there.
_ROUGH_TRAIN_PROPORTIONS = {
  "pyramid_stairs_inv": 0.30,
  "random_grid": 0.20,
  "pyramid_stairs": 0.15,
  "hf_pyramid_slope_inv": 0.125,
  "hf_pyramid_slope": 0.075,
  "flat": 0.05,
  "random_rough": 0.05,
  "wave_terrain": 0.05,
}
# Four fifths of the preset cube-field height is the hard row. Easier rows
# keep the same linear ramp, so they land at 0, 1/3, and 2/3 of that cap.
_CUBE_FIELD_HEIGHT_SCALE = 4.0 / 5.0
# The generator turns this into a 1.6 m flat apron. The head wheels sit 0.64 m
# ahead of the root and the tail 0.32 m behind, so the stock 0.4 m apron
# cannot hold an approach without standing in the cubes or the next tile.
_CUBE_APPROACH_BORDER_M = 1.5


def _configure_rough_training_terrain(cfg: ManagerBasedRlEnvCfg) -> None:
  """Raise rough stairs past rough-test and add a cube column.

  Stair height is 6 cm on row 0 and 22 cm on row 9. The shared rough scene
  stays at 0.12 m stairs. rough-test multiplies those by 1.5, so writing
  0.22 m there would push the benchmark to 0.33 m.
  """
  assert cfg.scene.terrain is not None
  generator = cfg.scene.terrain.terrain_generator
  assert generator is not None
  sub_terrains = dict(generator.sub_terrains)
  for name in ("pyramid_stairs", "pyramid_stairs_inv"):
    sub_terrains[name] = replace(
      sub_terrains[name], step_height_range=_ROUGH_TRAIN_STAIR_HEIGHT
    )
  sub_terrains["random_rough"] = replace(
    sub_terrains["random_rough"], scale_with_difficulty=True
  )
  grid = box_random_grid(proportion=_ROUGH_TRAIN_PROPORTIONS["random_grid"])
  low, high = grid.grid_height_range
  sub_terrains["random_grid"] = replace(
    grid,
    platform_width=2.0,
    border_width=1.0,
    grid_height_range=(low, low + (high - low) * _CUBE_FIELD_HEIGHT_SCALE),
  )
  ordered = {}
  for name, proportion in _ROUGH_TRAIN_PROPORTIONS.items():
    ordered[name] = replace(sub_terrains[name], proportion=proportion)
  generator.sub_terrains = ordered


def _swap_noise_for_random_grid(cfg: ManagerBasedRlEnvCfg) -> None:
  """Replace the uniform-noise column with a difficulty-scaled cube field.

  Cell height interpolates ``grid_height_range`` by row difficulty. The hard
  row stops at four fifths of the preset height, and the easier rows scale
  by the same factor.
  """
  assert cfg.scene.terrain is not None
  generator = cfg.scene.terrain.terrain_generator
  assert generator is not None
  replaced = {}
  for name, sub in generator.sub_terrains.items():
    if name != "random_rough":
      replaced[name] = sub
      continue
    grid = box_random_grid(proportion=sub.proportion)
    low, high = grid.grid_height_range
    replaced["random_grid"] = replace(
      grid,
      border_width=_CUBE_APPROACH_BORDER_M,
      grid_height_range=(low, low + (high - low) * _CUBE_FIELD_HEIGHT_SCALE),
    )
  generator.sub_terrains = replaced


def _scale_stairs(cfg: ManagerBasedRlEnvCfg, scale: float) -> None:
  """Multiply pyramid stair step heights. The other columns stay as they are."""
  assert cfg.scene.terrain is not None
  generator = cfg.scene.terrain.terrain_generator
  assert generator is not None
  sub_terrains = dict(generator.sub_terrains)
  for name in ("pyramid_stairs", "pyramid_stairs_inv"):
    stair = sub_terrains[name]
    low, high = stair.step_height_range
    sub_terrains[name] = replace(
      stair, step_height_range=(low * scale, high * scale)
    )
  generator.sub_terrains = sub_terrains


def _keep_every_third_terrain_row(cfg: ManagerBasedRlEnvCfg) -> None:
  """Drop to rows 0, 3, 6, and 9 of the 10-row rough grid.

  Difficulty is ``row / (num_rows - 1)``. Those four rows are the same
  difficulties as a 4-row grid, so the easiest and hardest patches stay
  and the map is shorter.
  """
  assert cfg.scene.terrain is not None
  generator = cfg.scene.terrain.terrain_generator
  assert generator is not None
  stride = 3
  generator.num_rows = (generator.num_rows - 1) // stride + 1


def _apply_play_mode(cfg: ManagerBasedRlEnvCfg) -> None:
  """Infinite episode, no pushes, and the full training difficulty grid.

  A torso or head bump on the terrain does not reset the episode.
  """
  cfg.episode_length_s = int(1e9)
  cfg.observations["actor"].enable_corruption = False
  cfg.events.pop("push_robot", None)
  cfg.terminations.pop("out_of_terrain_bounds", None)
  cfg.terminations.pop("torso_contact", None)
  cfg.curriculum = {}
  # Reset may land on any row (difficulty) and any terrain column.
  cfg.events["randomize_terrain"] = EventTermCfg(
    func=envs_mdp.randomize_terrain,
    mode="reset",
    params={},
  )
  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    generator = cfg.scene.terrain.terrain_generator
    # Keep the training layout: 10 difficulty rows, one column per terrain type.
    # Shrinking to 5x5 dropped the hard half of the curriculum.
    generator.curriculum = True
    generator.num_rows = 10
    cfg.scene.terrain.max_init_terrain_level = None
    generator.border_width = 10.0


def _switch_to_stairs_terrain(cfg: ManagerBasedRlEnvCfg) -> None:
  """Replace the rough mix with a flat-plus-stairs curriculum grid."""
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "generator"
  cfg.scene.terrain.terrain_generator = replace(_WALTER_FS_STAIRS_TERRAINS_CFG)
  cfg.scene.terrain.max_init_terrain_level = 6


def _switch_to_flat_terrain(cfg: ManagerBasedRlEnvCfg) -> None:
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.scene.sensors = tuple(
    sensor
    for sensor in (cfg.scene.sensors or ())
    if sensor.name not in ("terrain_scan", "body_height_scan")
  )
  for group_name in ("actor", "critic"):
    cfg.observations[group_name].terms.pop("height_scan", None)
  cfg.rewards["upright"].params.pop("terrain_sensor_names", None)
  cfg.curriculum.pop("terrain_levels", None)
  cfg.terminations.pop("out_of_terrain_bounds", None)


# Privileged height scan, in the back_torso frame. The waist is 0.164942 m
# forward of that origin, and the nose is _FRONT_FACE_X ahead of the waist.
# The front ray is 0.5 m past the nose. Length is a whole number of 5 cm
# cells, so that ray lands on the lookahead and the rear ray stays behind
# the rear face.
_WAIST_FROM_ROOT_X = 0.164942
_TEACHER_SCAN_LOOKAHEAD_M = 0.5
_TEACHER_SCAN_RESOLUTION = 0.05
_TEACHER_SCAN_WIDTH = 0.6
_TEACHER_SCAN_LENGTH = 1.3
_TEACHER_SCAN_FRONT_X = (
  _WAIST_FROM_ROOT_X + _FRONT_FACE_X + _TEACHER_SCAN_LOOKAHEAD_M
)
_TEACHER_SCAN_SIZE = (_TEACHER_SCAN_LENGTH, _TEACHER_SCAN_WIDTH)
_TEACHER_SCAN_OFFSET = (_TEACHER_SCAN_FRONT_X - _TEACHER_SCAN_LENGTH / 2, 0.0)
# The 1.0 m by 0.6 m grid used before the lookahead was extended. Checkpoints
# from that run have a 298-wide privileged encoder and cannot see the new rays.
_LEGACY_SCAN_SIZE = (1.0, 0.6)
_LEGACY_SCAN_OFFSET = (0.35, 0.0)
# Body velocity, eight contact flags, eight forces, and the 6-D physics vector.
_PRIVILEGED_FIXED_DIM = 3 + 8 + 8 + 6
_TEACHER_ROWS = 10
_TEACHER_TILE_SIZE = (8.0, 8.0)
# Bump height in wheel radii. Row 0 is 0.5 R. Row 2 is 1 R, where a wheel
# can no longer roll the crest, and later rows keep climbing.
TEACHER_BUMP_HEIGHT_R = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75)
_TEACHER_FRICTION = (0.4, 1.2)
_TEACHER_MASS_SCALE = (0.8, 1.2)
_TEACHER_EFFORT_SCALE = (0.8, 1.2)
_COMMAND_DELAY_LAGS = (0, 4)
_TORQUE_NOISE = 0.01
# Policy rate for the privileged teacher. Physics timestep stays 5 ms.
_TEACHER_CONTROL_HZ = 10


def walter_fs_privileged_teacher_env_cfg(
  play: bool = False,
  task: RlSceneName = "teacher",
) -> ManagerBasedRlEnvCfg:
  """Privileged teacher. ``task`` picks the ground and the observation stays.

  ``teacher`` is the speed-bump curriculum this policy trains on. Any other
  scene name uses that scene's terrain with this same 16-D plant, scan, and
  privileged vector, so a checkpoint can play there. Training ignores
  ``--task`` and keeps the default.
  """
  cfg = walter_fs_rough_env_cfg(play=False)
  _set_teacher_control_rate(cfg)
  _configure_simple_commands(cfg)
  from walter_rl.control.full_body_pd.env import _add_waist_lock
  from walter_rl.control.full_body_pd.gains import default_gains

  _add_waist_lock(cfg, default_gains())
  _set_command_delay(cfg)
  # Waist lock installs an absolute knee angle. The plant below replaces it
  # with an unbounded knee velocity and a wheel brake for bump tiles.
  _configure_actions(cfg)
  _install_teacher_knee_velocity(cfg)
  _install_scene_terrain(cfg, task, play=play)
  _install_teacher_sensors(cfg)
  _install_teacher_observations(cfg)
  _install_teacher_rewards(cfg)
  _install_teacher_events(cfg)
  _install_teacher_curriculum(cfg)
  # A belly or head bump is a reward penalty. It does not end the episode.
  cfg.terminations.pop("torso_contact", None)
  if play:
    _apply_teacher_play(cfg)
  if task == "course":
    _pin_course_command(cfg)
  return cfg


def walter_fs_teacher_terrain_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Speed-bump curriculum grid, on the shared velocity scene.

  Flat, waves, round and square bumps, both stair pyramids, rough noise,
  and the cube column. Playback may spawn on any row.
  """
  cfg = walter_fs_rough_env_cfg(play=play)
  _install_teacher_terrain(cfg)
  if play and cfg.scene.terrain is not None:
    cfg.scene.terrain.max_init_terrain_level = None
  return cfg


def _install_scene_terrain(
  cfg: ManagerBasedRlEnvCfg,
  task: RlSceneName,
  *,
  play: bool,
) -> None:
  """Put ``task`` ground on ``cfg`` without changing sensors or rewards."""
  if task == "teacher":
    _install_teacher_terrain(cfg)
    if play and cfg.scene.terrain is not None:
      cfg.scene.terrain.max_init_terrain_level = None
    return
  if task == "course":
    _install_course_terrain(cfg)
    return
  source = _terrain_scene_cfg(task, play=play)
  assert source.scene.terrain is not None
  cfg.scene.terrain = source.scene.terrain


def _set_teacher_control_rate(cfg: ManagerBasedRlEnvCfg) -> None:
  """Run the privileged teacher at 10 Hz. Physics stays at the scene timestep.

  Decimation is the number of 5 ms steps inside one policy step. Other
  scenes keep the 50 Hz default from ``make_velocity_env_cfg``.
  """
  physics_dt = cfg.sim.mujoco.timestep
  decimation = int(round(1.0 / (_TEACHER_CONTROL_HZ * physics_dt)))
  if decimation < 1 or abs(decimation * physics_dt - 1.0 / _TEACHER_CONTROL_HZ) > 1e-9:
    raise ValueError(
      f"Physics dt {physics_dt} does not divide a {_TEACHER_CONTROL_HZ} Hz step."
    )
  cfg.decimation = decimation


def _install_teacher_terrain(cfg: ManagerBasedRlEnvCfg) -> None:
  """One column per terrain, ten rows, starting on the easiest row."""
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "generator"
  cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
    seed=42,
    size=_TEACHER_TILE_SIZE,
    border_width=20.0,
    num_rows=_TEACHER_ROWS,
    num_cols=8,
    curriculum=True,
    sub_terrains=_teacher_sub_terrains(),
    add_lights=True,
  )
  cfg.scene.terrain.max_init_terrain_level = 0


def _teacher_sub_terrains() -> dict:
  """Flat, waves, both speed bumps, stairs, and the rough-training cubes."""
  rough = replace(random_rough(proportion=1.0), scale_with_difficulty=True)
  return {
    "flat": flat(proportion=1.0),
    "wave": wave_terrain(proportion=1.0, amplitude_range=(0.0, 0.12)),
    "speed_bump_round": HfSpeedBumpRoundCfg(
      proportion=1.0,
      terrain_name="speed_bump_round",
      height_radii=TEACHER_BUMP_HEIGHT_R,
    ),
    "speed_bump_square": BoxSpeedBumpCfg(
      proportion=1.0,
      terrain_name="speed_bump_square",
      height_radii=TEACHER_BUMP_HEIGHT_R,
    ),
    "pyramid_stairs": pyramid_stairs(
      proportion=1.0, step_height_range=_ROUGH_TRAIN_STAIR_HEIGHT
    ),
    "pyramid_stairs_inv": pyramid_stairs_inv(
      proportion=1.0, step_height_range=_ROUGH_TRAIN_STAIR_HEIGHT
    ),
    "random_rough": rough,
    "random_grid": _teacher_cube_grid(),
  }


def _teacher_cube_grid():
  """Cube column using the rough-training height scale, not a new one."""
  grid = box_random_grid(proportion=1.0)
  low, high = grid.grid_height_range
  return replace(
    grid,
    platform_width=2.0,
    border_width=1.0,
    grid_height_range=(low, low + (high - low) * _CUBE_FIELD_HEIGHT_SCALE),
  )


def _install_teacher_sensors(cfg: ManagerBasedRlEnvCfg) -> None:
  """Wheel-ground contacts plus one forward height scan. No split 8x8 grids."""
  cfg.scene.sensors = (
    _torso_ground_sensor(),
    _body_height_scan(),
    *_wheel_pair_sensors(),
    *_wheel_ground_sensors(),
    _privileged_height_scan(),
  )


def _wheel_ground_sensors() -> tuple[ContactSensorCfg, ...]:
  """One terrain contact sensor per wheel, in ``wheel_ground_0`` order."""
  sensors = []
  for index, geom in enumerate(_WHEEL_GEOMS):
    sensors.append(
      ContactSensorCfg(
        name=f"wheel_ground_{index}",
        primary=ContactMatch(mode="geom", pattern=geom, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="maxforce",
        num_slots=1,
      )
    )
  return tuple(sensors)


def apply_checkpoint_height_scan(
  cfg: ManagerBasedRlEnvCfg,
  checkpoint: Path,
) -> None:
  """Use the height grid this checkpoint's encoder was trained on.

  A newer run reaches 0.5 m past the nose. An older checkpoint still expects
  the 1.0 m by 0.6 m grid. The scan is swapped before the environment is
  built so the encoder width matches ``encoder.0.weight``.
  """
  privileged_dim = _encoder_privileged_dim(checkpoint)
  size, offset = _scan_layout_for_dim(privileged_dim)
  sensor = _privileged_scan_sensor(cfg)
  sensor.pattern = GridPatternCfg(
    size=size,
    resolution=_TEACHER_SCAN_RESOLUTION,
    offset=offset,
  )
  if size != _TEACHER_SCAN_SIZE:
    print(
      "[INFO] Checkpoint height scan is 1.0 m by 0.6 m. "
      "New training uses the 1.3 m scan that reaches 0.5 m past the nose."
    )


def _encoder_privileged_dim(checkpoint: Path) -> int:
  """Input width of the privileged encoder saved in ``checkpoint``."""
  loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
  state = loaded.get("actor_state_dict")
  if not isinstance(state, dict) or "encoder.0.weight" not in state:
    raise SystemExit(f"No privileged encoder in {checkpoint}.")
  return int(state["encoder.0.weight"].shape[1])


def _scan_layout_for_dim(privileged_dim: int) -> tuple[tuple[float, float], tuple[float, float]]:
  """Grid size and offset whose ray count plus the fixed terms equals ``privileged_dim``."""
  layouts = (
    (_TEACHER_SCAN_SIZE, _TEACHER_SCAN_OFFSET),
    (_LEGACY_SCAN_SIZE, _LEGACY_SCAN_OFFSET),
  )
  for size, offset in layouts:
    if _PRIVILEGED_FIXED_DIM + _scan_ray_count(size, offset) == privileged_dim:
      return size, offset
  raise SystemExit(
    f"Checkpoint privileged width {privileged_dim} does not match a known height scan."
  )


def _scan_ray_count(
  size: tuple[float, float],
  offset: tuple[float, float],
) -> int:
  """How many rays ``GridPatternCfg`` emits for this size and offset."""
  pattern = GridPatternCfg(
    size=size,
    resolution=_TEACHER_SCAN_RESOLUTION,
    offset=offset,
  )
  rays, _directions = pattern.generate_rays(None, "cpu")
  return int(rays.shape[0])


def _privileged_scan_sensor(cfg: ManagerBasedRlEnvCfg) -> RayCastSensorCfg:
  """The privileged height scan already installed on ``cfg``."""
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "privileged_height_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      return sensor
  raise SystemExit("Privileged teacher config has no height scan.")


def _privileged_height_scan() -> RayCastSensorCfg:
  """Yaw-aligned scan on the back torso, covering the body and 0.5 m past the nose."""
  return RayCastSensorCfg(
    name="privileged_height_scan",
    frame=ObjRef(type="body", name="back_torso", entity="robot"),
    ray_alignment="yaw",
    pattern=GridPatternCfg(
      size=_TEACHER_SCAN_SIZE,
      resolution=_TEACHER_SCAN_RESOLUTION,
      offset=_TEACHER_SCAN_OFFSET,
    ),
    max_distance=2.0,
    exclude_parent_body=True,
    include_geom_groups=(0,),
    debug_vis=True,
  )


def _install_teacher_observations(cfg: ManagerBasedRlEnvCfg) -> None:
  """Noisy proprio for the actor, a clean copy for the critic, and sim-only terms."""
  cfg.observations = {
    "proprio": ObservationGroupCfg(
      terms=_teacher_proprio_terms(noisy=True),
      concatenate_terms=True,
      enable_corruption=True,
    ),
    "proprio_clean": ObservationGroupCfg(
      terms=_teacher_proprio_terms(noisy=False),
      concatenate_terms=True,
      enable_corruption=False,
    ),
    "privileged": ObservationGroupCfg(
      terms=_teacher_privileged_terms(),
      concatenate_terms=True,
      enable_corruption=False,
    ),
  }


def _teacher_proprio_terms(*, noisy: bool) -> dict[str, ObservationTermCfg]:
  """Command, IMU, hips, knees, the 16 joint rates, torques, and the last action."""
  return {
    "command": ObservationTermCfg(
      func=mdp.generated_commands,
      params={"command_name": "twist"},
    ),
    "projected_gravity": _projected_gravity_term(noisy=noisy),
    "base_ang_vel": _gyro_term(noisy=noisy),
    "hip_pos": _hip_pos_term(noisy=noisy),
    "knee_sincos": ObservationTermCfg(
      func=joint_pos_sincos,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=_KNEE_JOINTS)},
    ),
    "joint_vel": ObservationTermCfg(
      func=finite_joint_vel_rel,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=_ACTUATED_JOINTS)},
    ),
    "motor_torques": ObservationTermCfg(
      func=motor_torques,
      noise=Unoise(n_min=-_TORQUE_NOISE, n_max=_TORQUE_NOISE) if noisy else None,
    ),
    "actions": ObservationTermCfg(func=envs_mdp.last_action),
  }


def _teacher_privileged_terms() -> dict[str, ObservationTermCfg]:
  """Clean body velocity, forward height scan, wheel contact, and physics."""
  return {
    "base_lin_vel": ObservationTermCfg(
      func=finite_builtin_sensor,
      params={"sensor_name": "robot/imu_lin_vel"},
    ),
    "height_scan": ObservationTermCfg(
      func=clipped_height_scan,
      params={"sensor_name": "privileged_height_scan"},
    ),
    "wheel_contact_flags": ObservationTermCfg(func=wheel_contact_flags),
    "wheel_contact_force": ObservationTermCfg(func=wheel_contact_force),
    "physics_parameters": ObservationTermCfg(func=physics_parameters),
  }


def _install_teacher_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
  """Tracking plus the COT schedule and small regularizers. No teacher match."""
  robot = SceneEntityCfg("robot")
  cfg.rewards = {
    "track_linear_velocity": RewardTermCfg(
      func=track_body_forward,
      weight=TEACHER_FORWARD_TRACK_WEIGHT,
      params={"command_name": "twist", "std": _LIN_VEL_STD, "asset_cfg": robot},
    ),
    "track_angular_velocity": RewardTermCfg(
      func=track_yaw_rate,
      weight=TEACHER_YAW_TRACK_WEIGHT,
      params={"command_name": "twist", "std": _ANG_VEL_STD},
    ),
    "nominal_ride_height": RewardTermCfg(
      func=nominal_ride_height,
      weight=TEACHER_RIDE_HEIGHT_WEIGHT,
      params={
        "std": 0.05,
        "target_height": RIDE_HEIGHT_MAX,
        "sensor_name": "body_height_scan",
        "asset_cfg": robot,
      },
    ),
    "upright": RewardTermCfg(
      func=orientation_error,
      weight=TEACHER_UPRIGHT_WEIGHT,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("back_torso",)),
      },
    ),
    "wheel_contact": RewardTermCfg(
      func=wheel_contact_fraction,
      weight=TEACHER_WHEEL_CONTACT_WEIGHT,
      params={"asset_cfg": SceneEntityCfg("robot")},
    ),
    "wheel_wheel_collision": RewardTermCfg(
      func=wheel_wheel_collision,
      weight=TEACHER_WHEEL_COLLISION_WEIGHT,
    ),
    "cost_of_transport": RewardTermCfg(
      func=cost_of_transport,
      weight=TEACHER_COT_WEIGHT,
      params={"command_name": "twist", "asset_cfg": robot},
    ),
    "action_rate_l2": RewardTermCfg(
      func=mdp.action_rate_l2,
      weight=TEACHER_ACTION_RATE_WEIGHT,
    ),
    "limb_torque_l2": RewardTermCfg(
      func=limb_torque_l2,
      weight=TEACHER_LIMB_TORQUE_WEIGHT,
      params={"asset_cfg": robot},
    ),
    "body_ang_vel_xy_l2": RewardTermCfg(
      func=body_ang_vel_xy_l2,
      weight=TEACHER_ROLL_PITCH_WEIGHT,
      params={"asset_cfg": robot},
    ),
    "torso_contact": RewardTermCfg(
      func=torso_contact_flag,
      weight=TEACHER_TORSO_CONTACT_WEIGHT,
      params={
        "sensor_name": "torso_ground_touch",
        "force_ref": TEACHER_TORSO_CONTACT_FORCE_REF_N,
      },
    ),
    "wheel_slip": RewardTermCfg(
      func=wheel_slip_in_contact,
      weight=TEACHER_SLIP_WEIGHT,
      params={"asset_cfg": robot},
    ),
    "hip_outward_stance": RewardTermCfg(
      func=hip_outward_stance,
      weight=TEACHER_HIP_STANCE_WEIGHT,
      params={"asset_cfg": robot},
    ),
    "body_roll_l2": RewardTermCfg(
      func=body_roll_l2,
      weight=TEACHER_BODY_ROLL_WEIGHT,
      params={"asset_cfg": robot},
    ),
  }
  cfg.metrics = {
    "mechanical_power": MetricsTermCfg(
      func=mechanical_power, params={"asset_cfg": robot}
    ),
    "cost_of_transport_metric": MetricsTermCfg(
      func=cost_of_transport_metric,
      params={"command_name": "twist", "asset_cfg": robot},
    ),
    "hip_inward": MetricsTermCfg(func=hip_inward, params={"asset_cfg": robot}),
    "body_roll_l2": MetricsTermCfg(func=body_roll_l2, params={"asset_cfg": robot}),
  }


def wheel_slip_in_contact(
  env,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
  """Wheel slip using ground-contact flags, in axle order.

  ``wheel_contact_flags`` follows the same corner order as the axle joints
  in the MJCF, so the mask lines up with ``wheel_slip`` columns.
  """
  env.wheel_contact = wheel_contact_flags(env, asset_cfg)
  return wheel_slip(env, asset_cfg)


def _install_teacher_events(cfg: ManagerBasedRlEnvCfg) -> None:
  """Reset-sampled friction, mass, COM, and effort, plus 0–4 step delay."""
  cfg.events["base_com"].mode = "reset"
  robot = SceneEntityCfg("robot")
  cfg.events["wheel_friction"] = EventTermCfg(
    func=envs_mdp.dr.geom_friction,
    mode="reset",
    params={
      "asset_cfg": SceneEntityCfg("robot", geom_names=_WHEEL_GEOMS),
      "operation": "abs",
      "ranges": _TEACHER_FRICTION,
      "axes": [0],
      "shared_random": True,
    },
  )
  cfg.events["torso_mass"] = EventTermCfg(
    func=scale_teacher_torso_mass,
    mode="reset",
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=("back_torso",)),
      "ranges": _TEACHER_MASS_SCALE,
    },
  )
  cfg.events["motor_effort"] = EventTermCfg(
    func=scale_teacher_effort,
    mode="reset",
    params={
      "asset_cfg": robot,
      "effort_limit_range": _TEACHER_EFFORT_SCALE,
    },
  )
  cfg.events["face_tile_forward"] = EventTermCfg(
    func=face_tile_forward,
    mode="reset",
  )
  cfg.events["latch_spawn_yaw"] = EventTermCfg(
    func=latch_spawn_yaw,
    mode="reset",
  )
  cfg.events["cot_weight"] = EventTermCfg(
    func=write_cot_weight,
    mode="step",
  )
  _order_teacher_events(cfg)


def scale_teacher_torso_mass(env, env_ids, asset_cfg: SceneEntityCfg, ranges) -> None:
  """Scale ``back_torso`` mass. The dr helper warns that inertia is unchanged."""
  with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    envs_mdp.dr.body_mass(
      env,
      env_ids,
      ranges=ranges,
      asset_cfg=asset_cfg,
      operation="scale",
    )


def scale_teacher_effort(
  env,
  env_ids,
  effort_limit_range: tuple[float, float] = _TEACHER_EFFORT_SCALE,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
  """Scale motor effort and store the live ratio for ``physics_parameters``.

  ``dr.effort_limits`` accepts ``DcMotorActuator`` because it is an
  ``IdealPdActuator``. It does not return the sample, so the stored scale
  is the applied limit divided by the nominal limit.
  """
  try:
    envs_mdp.dr.effort_limits(
      env,
      env_ids,
      effort_limit_range=effort_limit_range,
      asset_cfg=asset_cfg,
      operation="scale",
    )
  except TypeError:
    _scale_effort_directly(env, env_ids, effort_limit_range, asset_cfg)
  _store_effort_scale(env, env_ids, _mean_effort_ratio(env, env_ids))


def _scale_effort_directly(env, env_ids, effort_limit_range, asset_cfg) -> None:
  """Apply one scale per env when ``dr.effort_limits`` rejects the actuator."""
  asset = env.scene[asset_cfg.name]
  low, high = effort_limit_range
  scale = torch.empty(len(env_ids), device=env.device).uniform_(low, high)
  for actuator in asset.actuators:
    default = getattr(actuator, "default_force_limit", None)
    setter = getattr(actuator, "set_effort_limit", None)
    if default is None or setter is None:
      continue
    setter(env_ids, default[env_ids] * scale.unsqueeze(-1))
  _store_effort_scale(env, env_ids, scale)


def _mean_effort_ratio(env, env_ids) -> torch.Tensor:
  """Mean of live effort limit over the nominal limit, per environment."""
  asset = env.scene["robot"]
  ratios = []
  for actuator in asset.actuators:
    limit = getattr(actuator, "force_limit", None)
    default = getattr(actuator, "default_force_limit", None)
    if limit is None or default is None:
      continue
    ratio = limit[env_ids] / default[env_ids].clamp_min(1.0e-6)
    ratios.append(ratio.reshape(len(env_ids), -1).mean(dim=-1))
  if not ratios:
    return torch.ones(len(env_ids), device=env.device)
  return torch.stack(ratios, dim=0).mean(dim=0)


def _store_effort_scale(env, env_ids, scale) -> None:
  """Save a ``(num_envs,)`` effort scale for the privileged physics vector."""
  stored = getattr(env, "physics_param_raw", None)
  if not isinstance(stored, torch.Tensor) or stored.shape != (env.num_envs,):
    stored = torch.zeros(env.num_envs, device=env.device)
    env.physics_param_raw = stored
  stored[env_ids] = scale.to(device=stored.device, dtype=stored.dtype)


def _order_teacher_events(cfg: ManagerBasedRlEnvCfg) -> None:
  """Physics randomization, then the pose write, then the yaw latch.

  Mass and COM recompute derived constants. Doing that before ``reset_base``
  leaves the spawn pose as the last write.
  """
  lead = (
    "wheel_friction",
    "torso_mass",
    "motor_effort",
    "base_com",
    "reset_base",
    "reset_robot_joints",
    "face_tile_forward",
    "latch_spawn_yaw",
  )
  ordered = {}
  for name in lead:
    if name in cfg.events:
      ordered[name] = cfg.events.pop(name)
  ordered.update(cfg.events)
  cfg.events = ordered


def _set_command_delay(cfg: ManagerBasedRlEnvCfg) -> None:
  """Copy actuator cfgs so the shared PD robot stays at zero delay."""
  robot = cfg.scene.entities["robot"]
  assert robot.articulation is not None
  low, high = _COMMAND_DELAY_LAGS
  robot.articulation.actuators = tuple(
    replace(act, delay_min_lag=low, delay_max_lag=high)
    for act in robot.articulation.actuators
  )


def _install_teacher_knee_velocity(cfg: ManagerBasedRlEnvCfg) -> None:
  """Replace the knee position step with an unbounded velocity target.

  Old 16-D plant, same indices as the new one:
  ``[0:4]`` hip position, scale ±70 deg, position PD.
  ``[4:8]`` knee position step, scale 0.03 rad each 5 ms (about 6 rad/s),
  position PD. A held action walked a position setpoint.
  ``[8:16]`` wheel velocity, scale 30 rad/s, velocity PD.

  New plant:
  ``[0:4]`` hip position, unchanged.
  ``[4:8]`` knee velocity, scale 6 rad/s, no clip and no angle wrap.
  The knee servo stiffness is 0 and the damping is the velocity gain, so
  the hinge can pass through more than one full turn.
  ``[8:16]`` wheel velocity, unchanged, except bump tiles in the knee-only
  phase write a zero velocity target.
  """
  cfg.actions["knee_pos"] = JointVelocityActionCfg(
    entity_name="robot",
    actuator_names=(r".*_knee",),
    scale=KNEE_VELOCITY_ACTION_SCALE,
    use_default_offset=False,
  )
  wheel = cfg.actions["wheel_vel"]
  cfg.actions["wheel_vel"] = LockableWheelVelocityActionCfg(
    entity_name=wheel.entity_name,
    actuator_names=wheel.actuator_names,
    scale=wheel.scale,
    use_default_offset=False,
  )
  robot = cfg.scene.entities["robot"]
  assert robot.articulation is not None
  robot.articulation.actuators = tuple(
    _knee_velocity_servo(act) for act in robot.articulation.actuators
  )


def _knee_velocity_servo(cfg):
  """Drop knee position stiffness so the velocity gain is the whole servo."""
  if not isinstance(cfg, DcMotorActuatorCfg):
    return cfg
  names = cfg.target_names_expr
  if not any(str(name).endswith("_knee") for name in names):
    return cfg
  return replace(cfg, stiffness=0.0, damping=KNEE_VELOCITY_GAIN)


def _install_teacher_curriculum(cfg: ManagerBasedRlEnvCfg) -> None:
  """Row progress, the phase-A column gate, the wheel lock, and the log."""
  cfg.curriculum = {
    "terrain_levels": CurriculumTermCfg(
      func=terrain_levels_with_bump_gate,
      params={"command_name": "twist"},
    ),
    "terrain_columns": CurriculumTermCfg(func=gate_phase_a_columns),
    "bump_wheel_phase": CurriculumTermCfg(func=update_bump_wheel_phase),
    "teacher_schedule": CurriculumTermCfg(func=log_teacher_schedule),
  }


def _apply_teacher_play(cfg: ManagerBasedRlEnvCfg) -> None:
  """Infinite episode and a random tile. Falls still reset the viewer."""
  cfg.episode_length_s = int(1e9)
  cfg.observations["proprio"].enable_corruption = False
  cfg.events.pop("push_robot", None)
  cfg.curriculum = {}
  cfg.terminations.pop("out_of_terrain_bounds", None)
  _insert_event_before(
    cfg,
    "randomize_terrain",
    EventTermCfg(func=envs_mdp.randomize_terrain, mode="reset", params={}),
    before="reset_base",
  )
  if cfg.scene.terrain is not None:
    cfg.scene.terrain.max_init_terrain_level = None


def _insert_event_before(
  cfg: ManagerBasedRlEnvCfg,
  name: str,
  term: EventTermCfg,
  *,
  before: str,
) -> None:
  """Place ``name`` immediately before ``before`` in the event dict."""
  ordered = {}
  inserted = False
  for key, value in cfg.events.items():
    if key == before:
      ordered[name] = term
      inserted = True
    ordered[key] = value
  if not inserted:
    ordered[name] = term
  cfg.events = ordered
