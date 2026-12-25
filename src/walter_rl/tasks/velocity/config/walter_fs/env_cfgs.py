"""Full-scale WaLTER velocity environment configurations."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import torch
from dataclasses import replace
from itertools import combinations
from typing import Literal

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import (
  JointPositionActionCfg,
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
from walter_rl.assets.walter_fs.waist import lock_waist
from walter_rl.tasks.velocity.mdp.curriculums import (
  face_tile_forward,
  gate_phase_a_columns,
  latch_spawn_yaw,
  log_teacher_schedule,
  terrain_levels_with_bump_gate,
  write_scheduled_params,
)
from walter_rl.tasks.velocity.config.walter_fs.action_spaces import (
  DEFAULT_ACTION_SPACE,
  install_action_space,
)
from walter_rl.tasks.velocity.mdp.velocity_command import walter_twist_cfg
from walter_rl.tasks.velocity.mdp.wheel_lock import SideCoupledWheelVelocityActionCfg
from walter_rl.tasks.velocity.mdp.course import course_generator_cfg
from walter_rl.tasks.velocity.mdp.barriers import BarrierCfg
from walter_rl.tasks.velocity.mdp.speed_bump import BoxSpeedBumpCfg, HfSpeedBumpRoundCfg
from walter_rl.tasks.velocity.mdp.terrace_stairs import TerraceStairsCfg
from walter_rl.assets.walter_fs.walter_constants import (
  HIP_ACTION_SCALE,
  HIP_COMMAND_CLIP_FRONT,
  HIP_COMMAND_CLIP_REAR,
  KNEE_ACTION_SCALE,
  RIDE_HEIGHT_MAX,
  WHEEL_ACTION_SCALE,
  get_walter_fs_robot_cfg,
)
from walter_rl.tasks.velocity.mdp import (
  BACKWARD_PITCH_DEADZONE,
  CLIMB_PROGRESS_MIN_HEIGHT,
  CLIMB_PROGRESS_SPEED,
  PREDICTIVE_TUMBLE_ACTION_CAP,
  PREDICTIVE_TUMBLE_COMMAND_MIN,
  PREDICTIVE_TUMBLE_STEP_RADII,
  TUMBLE_CLIMB_COMMAND_MIN,
  TUMBLE_CLIMB_STALL_SPEED,
  TUMBLE_WHEEL_SPEED_STD,
  action_rate_l2,
  actual_linear_velocity,
  actual_yaw_rate,
  backward_pitch,
  body_ang_vel_xy_l2,
  body_roll_l2,
  climb_progress,
  clipped_height_scan,
  combined_tracking,
  cost_of_transport,
  cost_of_transport_metric,
  finite_builtin_sensor,
  finite_joint_pos_rel,
  finite_joint_vel_rel,
  finite_projected_gravity,
  flat_tumble,
  heading_error,
  heading_sincos,
  hip_inward,
  hip_pose,
  wrap_terrain_scale,
  joint_pos_sincos,
  left_spawn_tile,
  limb_torque_l2,
  mechanical_power,
  motor_torques,
  nominal_ride_height,
  non_finite_root,
  orientation_error,
  physics_parameters,
  predictive_tumble,
  reverse_hacking,
  shin_level,
  stand_still,
  stuck,
  torso_contact_flag,
  track_body_forward,
  track_yaw_rate,
  tumble_action_rate_l2,
  tumble_climb,
  tumble_switch,
  tumble_wheel_speed,
  wheel_contact_flags,
  wheel_contact_force,
  wheel_contact_fraction,
  wheel_slip,
  wheel_wheel_collision,
)

# ---------------------------------------------------------------------------
# Reward weights — tune here. Weight 0 keeps the term registered but pays nothing.
# ---------------------------------------------------------------------------

# Privileged 11-D teacher (--teacher training). Hips 4, knee sin 4, tumble 1, wheels 2.
TEACHER_FORWARD_TRACK_WEIGHT = 2.0
TEACHER_YAW_TRACK_WEIGHT = 1.5
# 1 - cos(heading error): 0 aligned, 1 at 90 degrees, 2 reversed.
TEACHER_HEADING_WEIGHT = -1.0
# Product of the forward and yaw kernels. Full weight only when both match.
TEACHER_COMBINED_TRACK_WEIGHT = 2.0
TEACHER_UPRIGHT_WEIGHT = -1.0  # 1 + g_z is 0 level, 1 on the side.
# Squared nose-up pitch past 30 degrees, while tumbling on a climb.
TEACHER_BACKWARD_PITCH_WEIGHT = -4.0
TEACHER_WHEEL_CONTACT_WEIGHT = 1.5  # Eight of eight wheels on ground → full weight.
TEACHER_ACTION_RATE_WEIGHT = -0.1
# Squared change of the raw tumble action. 0 when knee_tumble is absent.
TEACHER_TUMBLE_ACTION_RATE_WEIGHT = -0.1
TEACHER_LIMB_TORQUE_WEIGHT = -1.0e-4
TEACHER_ROLL_PITCH_WEIGHT = -0.01
# Raw term is ``min(1, (F/25)²)``; weight scales the capped penalty.
TEACHER_TORSO_CONTACT_WEIGHT = -0.5
TEACHER_TORSO_CONTACT_FORCE_REF_N = 25.0
TEACHER_SLIP_WEIGHT = -0.5
TEACHER_BODY_ROLL_WEIGHT = -2.0
TEACHER_WHEEL_COLLISION_WEIGHT = -1.0
TEACHER_COT_WEIGHT = 0.0  # Default weight; the panel curriculum ramp overrides when listed.
TEACHER_RIDE_HEIGHT_WEIGHT = 0.2
# Raw tumble action, capped at the spin threshold, while stalled on a climb.
TEACHER_TUMBLE_CLIMB_WEIGHT = 0.15
# Capped tumble action minus the spin threshold, on an upward step.
TEACHER_PREDICTIVE_TUMBLE_WEIGHT = 0.15
# Ground speed along the integrated heading while tumbling on a bump, inverse stairs, or cubes.
TEACHER_CLIMB_PROGRESS_WEIGHT = 2.0
# Mean squared hip angle from the thigh-down T-pose.
TEACHER_HIP_POSE_WEIGHT = -0.5
# Mean squared inward hip angle. Outward splay and a vertical thigh are 0.
TEACHER_HIP_INWARD_WEIGHT = -0.5
# Mean squared world shin angle from the T-pose horizontal.
TEACHER_SHIN_LEVEL_WEIGHT = -0.1
# Per-column multiplier on hip pose and shin level. 0 leaves both terms off.
TEACHER_T_POSE_REWARD_SCALE = 0.0
# Absolute tumble action above the panel spin threshold when the forward window is short, and always on waves.
TEACHER_FLAT_TUMBLE_WEIGHT = -0.5
# 1 when the tumble action crosses the spin threshold. Chatter pays every step.
TEACHER_TUMBLE_SWITCH_WEIGHT = -0.5
# 1 - exp(-mean axle rate² / std²) while the tumble action is above 1.
TEACHER_TUMBLE_WHEEL_SPEED_WEIGHT = -0.5
# Sum of absolute actions while linear and yaw commands are both zero.
TEACHER_STAND_STILL_WEIGHT = -0.1
TEACHER_STUCK_WEIGHT = -10.0  # 1 while commanded forward and barely moving.
# Ground speed along the heading that opposes the forward command, in m/s.
TEACHER_REVERSE_HACKING_WEIGHT = -2.0

# Kernel widths (not reward weights).
_LIN_VEL_STD = math.sqrt(0.25)
_ANG_VEL_STD = math.sqrt(0.5)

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
  if not play and cfg.scene.terrain is not None:
    cfg.scene.terrain.max_init_terrain_level = 0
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


def _terrain_scene_cfg(task: RlSceneName, *, play: bool) -> ManagerBasedRlEnvCfg:
  """Ground layout for ``task``. Rough playback uses the training column mix."""
  scenes = {
    "flat": walter_fs_flat_env_cfg,
    "rough": walter_fs_rough_env_cfg,
    "rough-test": walter_fs_rough_test_env_cfg,
    "stairs": walter_fs_stairs_env_cfg,
    "course": walter_fs_course_env_cfg,
  }
  cfg = scenes[task](play=play)
  if task == "rough":
    _configure_rough_training_terrain(cfg)
  return cfg


_HIP_JOINTS = (r".*_hip",)
_ACTUATED_JOINTS = (r".*_hip", r".*_knee", r".*_axle[12]")


def _gyro_term(*, history_length: int = 0) -> ObservationTermCfg:
  """IMU angular velocity, without sensor noise."""
  return ObservationTermCfg(
    func=finite_builtin_sensor,
    params={"sensor_name": "robot/imu_ang_vel"},
    history_length=history_length,
  )


def _hip_pos_term() -> ObservationTermCfg:
  """Hip angle relative to the default pose. The true joint angle, not the encoder."""
  return ObservationTermCfg(
    func=finite_joint_pos_rel,
    params={
      "biased": False,
      "asset_cfg": SceneEntityCfg("robot", joint_names=_HIP_JOINTS),
    },
  )


# Nose of the long box, in the waist frame. The privileged scan reaches past it.
_FRONT_FACE_X = 0.46


# Locked schemes read attitude on the rear root. The 12-D waist scheme
# reads the front torso, which can twist away from that root.
_REAR_TORSO = "back_torso"
_FRONT_TORSO = "front_torso"


def _projected_gravity_term() -> ObservationTermCfg:
  """Torso gravity direction, without IMU noise."""
  return ObservationTermCfg(
    func=finite_projected_gravity,
    params={"asset_cfg": SceneEntityCfg("robot")},
  )


# Factory torso scan, retargeted onto the back torso before the teacher replaces it.
_TERRAIN_SCAN_SIZE = (2.4, 1.2)
_TERRAIN_SCAN_RESOLUTION = 0.1
_TERRAIN_SCAN_OFFSET = (0.4, 0.0)


# Uniform draw on [-1, 1] m/s body-frame forward.
_TRAIN_LIN_VEL_X = (-1.0, 1.0)
# Per-column cap on that draw. The default matches the range, so it does not cut.
_VELOCITY_COMMAND_CEILING_M_S = max(abs(_TRAIN_LIN_VEL_X[0]), abs(_TRAIN_LIN_VEL_X[1]))
_TRAIN_LIN_VEL_X_POWER = 1.0
# Uniform yaw rate, rad/s. One quarter of resamples are forced to zero.
_TRAIN_ANG_VEL_Z = (-1.0, 1.0)
# Per-column cap on yaw. The default matches the range, so it does not cut.
_ANGULAR_VELOCITY_COMMAND_CEILING_RAD_S = max(abs(_TRAIN_ANG_VEL_Z[0]), abs(_TRAIN_ANG_VEL_Z[1]))
_TRAIN_ZERO_YAW_PROB = 0.25
_TRAIN_STANDING_PROB = 0.15
# Share of those zero-linear commands that still yaw. The rest are a full stop.
_TRAIN_STANDING_YAW_FRACTION = 0.5
# Seconds until the next command. Each draw picks a new wait in this window.
_COMMAND_RESAMPLE_S = (10.0, 15.0)


def _configure_simple_commands(cfg: ManagerBasedRlEnvCfg) -> None:
  """Sample body-frame forward speed, and a yaw rate on three quarters of draws.

  Forward speed is drawn uniformly from -1 to 1 m/s. Yaw rate
  is uniform on ±1 rad/s, then set to zero on 25% of resamples. Fifteen
  percent of resamples have zero linear speed. Half of those keep a yaw
  rate, and the other half are a full stop. The next draw waits 10 to 15
  seconds.
  """
  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.heading_command = False
  twist.rel_standing_envs = _TRAIN_STANDING_PROB
  twist.standing_yaw_fraction = _TRAIN_STANDING_YAW_FRACTION
  twist.rel_heading_envs = 0.0
  twist.rel_forward_envs = 0.0
  twist.rel_world_envs = 0.0
  twist.rel_max_ride_height_envs = 0.0
  twist.lin_vel_x_power = _TRAIN_LIN_VEL_X_POWER
  twist.zero_ang_vel_prob = _TRAIN_ZERO_YAW_PROB
  twist.ranges.lin_vel_x = _TRAIN_LIN_VEL_X
  twist.ranges.lin_vel_y = (0.0, 0.0)
  twist.ranges.ang_vel_z = _TRAIN_ANG_VEL_Z
  twist.resampling_time_range = _COMMAND_RESAMPLE_S
  twist.ranges.heading = None
  twist.ranges.ride_height = None
  cfg.curriculum.pop("command_vel", None)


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
      clip={
        "fl_hip": HIP_COMMAND_CLIP_FRONT,
        "fr_hip": HIP_COMMAND_CLIP_FRONT,
        "bl_hip": HIP_COMMAND_CLIP_REAR,
        "br_hip": HIP_COMMAND_CLIP_REAR,
      },
    ),
    "knee_pos": RelativeJointPositionActionCfg(
      entity_name="robot",
      actuator_names=(r".*_knee",),
      scale=KNEE_ACTION_SCALE,
    ),
    "wheel_vel": SideCoupledWheelVelocityActionCfg(
      entity_name="robot",
      actuator_names=(r".*_axle[12]",),
      scale=WHEEL_ACTION_SCALE,
      use_default_offset=False,
    ),
  }


def _configure_commands(cfg: ManagerBasedRlEnvCfg) -> None:
  """Track forward speed, yaw, and ride height. Lateral speed stays at zero."""
  cfg.commands["twist"] = walter_twist_cfg(cfg.commands["twist"])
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
  """Drop critic foot terms. The teacher replaces both observation groups."""
  for term_name in _CRITIC_FOOT_TERMS:
    cfg.observations["critic"].terms.pop(term_name, None)


def _configure_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
  """Drop legged-gait terms. The teacher replaces this dictionary."""
  for term_name in _LEGGED_REWARD_TERMS:
    cfg.rewards.pop(term_name, None)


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
# Side of one cube cell. The panel writes this length directly.
_CUBE_FIELD_WIDTH_M = 0.4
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


# Privileged height scan, yaw-aligned on the back torso. The waist is
# 0.164942 m forward of that origin. The front collision box runs from that
# waist to the nose, so its center is halfway to _FRONT_FACE_X. The grid
# stays on that center for every length: a longer scan reaches farther
# ahead and behind.
_WAIST_FROM_ROOT_X = 0.164942
_FRONT_BODY_CENTER_X = _WAIST_FROM_ROOT_X + _FRONT_FACE_X / 2
_TEACHER_SCAN_RESOLUTION = 0.05
_TEACHER_SCAN_WIDTH = 0.6
_TEACHER_SCAN_LENGTH = 1.3
_TEACHER_SCAN_SIZE = (_TEACHER_SCAN_LENGTH, _TEACHER_SCAN_WIDTH)
_TEACHER_SCAN_OFFSET = (_FRONT_BODY_CENTER_X, 0.0)
# Rays start this far above the torso, along yaw Z. A body-fixed mast would
# swing the grid across the ground when the torso pitches or rolls.
_TEACHER_SCAN_ORIGIN_Z = 0.6
# Previous 2.0 m reach, plus the raised origin, so the rays still hit the floor.
_TEACHER_SCAN_MAX_DISTANCE = 2.0 + _TEACHER_SCAN_ORIGIN_Z
# The 1.0 m by 0.6 m grid from before the scan grew to 1.3 m. Checkpoints
# from that run have a 298-wide privileged encoder and cannot see the new rays.
_LEGACY_SCAN_SIZE = (1.0, 0.6)
_LEGACY_SCAN_OFFSET = (0.35, 0.0)
# Body velocity, eight contact flags, eight forces, and the 6-D physics vector.
_PRIVILEGED_FIXED_DIM = 3 + 8 + 8 + 6
_TEACHER_ROWS = 10
_TEACHER_TILE_SIZE = (8.0, 8.0)
# Four waves across the inner 7.6 m of the default 8 m tile, with a 0.25 m border.
TEACHER_WAVE_SCALE_M = 1.9
# Bump height in wheel radii. Row 0 is 0.5 R. Row 2 is 1 R, where a wheel
# can no longer roll the crest, and later rows keep climbing.
TEACHER_BUMP_HEIGHT_R = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75)
# Barrier height in meters. One box per row, 1 m deep along the drive direction.
TEACHER_BARRIER_HEIGHT_M = (0.06, 0.09, 0.12, 0.15, 0.18, 0.21, 0.24, 0.27, 0.30, 0.33)
_TEACHER_FRICTION = (0.4, 1.2)
_TEACHER_MASS_SCALE = (0.8, 1.2)
_TEACHER_EFFORT_SCALE = (0.8, 1.2)
_COMMAND_DELAY_LAGS = (0, 4)
# Policy rate for the privileged teacher. Physics timestep stays 5 ms.
_TEACHER_CONTROL_HZ = 50
# Fast proprio terms keep this much time, oldest sample to newest.
_TEACHER_HISTORY_S = 0.4


def walter_fs_privileged_teacher_env_cfg(
  play: bool = False,
  task: RlSceneName = "teacher",
) -> ManagerBasedRlEnvCfg:
  """Privileged teacher. ``task`` picks the ground and the observation stays.

  ``teacher`` is the speed-bump curriculum this policy trains on. Any other
  scene name uses that scene's terrain with this same 11-D plant, scan, and
  privileged vector, so a checkpoint can play there. Training keeps the
  default grid.
  """
  cfg = walter_fs_rough_env_cfg(play=False)
  _set_teacher_control_rate(cfg)
  _configure_simple_commands(cfg)
  lock_waist(cfg)
  _set_command_delay(cfg)
  _configure_actions(cfg)
  install_action_space(cfg, DEFAULT_ACTION_SPACE)
  _install_scene_terrain(cfg, task, play=play)
  _install_teacher_sensors(cfg)
  _install_teacher_observations(cfg)
  _install_teacher_rewards(cfg)
  # Viser keeps the first 20 bars and drops the rest. Show every teacher term.
  cfg.viewer.reward_bar_max_terms = len(cfg.rewards)
  _install_teacher_events(cfg)
  _install_teacher_curriculum(cfg)
  # A belly or head bump is a reward penalty. It does not end the episode.
  cfg.terminations.pop("torso_contact", None)
  _install_tile_timeout(cfg)
  # Live worlds sit near 12 contacts. 64 covers a fall on every wheel and
  # bump without the 256-wide contact buffers the solver still allocates.
  cfg.sim.nconmax = 64
  if play:
    _apply_teacher_play(cfg)
  if task == "course":
    _pin_course_command(cfg)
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
  """Run the privileged teacher at ``_TEACHER_CONTROL_HZ``. Physics stays at 5 ms.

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
    num_cols=10,
    curriculum=True,
    sub_terrains=_teacher_sub_terrains(),
    add_lights=True,
  )
  cfg.scene.terrain.max_init_terrain_level = 0
  _install_velocity_ceilings(cfg)


def _install_velocity_ceilings(cfg: ManagerBasedRlEnvCfg) -> None:
  """Cap each column's forward and yaw commands at the global ranges until the panel edits them."""
  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  generator = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
  if generator is None:
    return
  twist.lin_vel_x_ceiling = {
    name: _VELOCITY_COMMAND_CEILING_M_S for name in generator.sub_terrains
  }
  twist.ang_vel_z_ceiling = {
    name: _ANGULAR_VELOCITY_COMMAND_CEILING_RAD_S for name in generator.sub_terrains
  }


def _teacher_sub_terrains() -> dict:
  """Flat, waves, bumps, barriers, stairs, the terrace, rough, and cubes."""
  rough = replace(random_rough(proportion=1.0), scale_with_difficulty=True)
  return {
    "flat": flat(proportion=1.0),
    "wave": wave_terrain(
      proportion=1.0,
      amplitude_range=(0.0, 0.12),
      wavelength=TEACHER_WAVE_SCALE_M,
    ),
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
    "terrace_stairs": TerraceStairsCfg(
      proportion=1.0,
      step_height_range=_ROUGH_TRAIN_STAIR_HEIGHT,
    ),
    "random_rough": rough,
    "random_grid": _teacher_cube_grid(),
    "barriers": BarrierCfg(
      proportion=1.0,
      terrain_name="barriers",
      height_m=TEACHER_BARRIER_HEIGHT_M,
    ),
  }


def _teacher_cube_grid():
  """Cube column using the rough-training height scale, not a new one."""
  grid = box_random_grid(proportion=1.0)
  low, high = grid.grid_height_range
  return replace(
    grid,
    platform_width=2.0,
    border_width=1.0,
    grid_width=_CUBE_FIELD_WIDTH_M,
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

  A newer run centers a 1.3 m scan on the front body. An older checkpoint
  still expects the 1.0 m by 0.6 m grid. The scan is swapped before the
  environment is built so the encoder width matches ``encoder.0.weight``.
  """
  privileged_dim = _encoder_privileged_dim(checkpoint)
  size, offset = _scan_layout_for_dim(privileged_dim)
  sensor = _privileged_scan_sensor(cfg)
  sensor.pattern = _teacher_scan_pattern(size, offset)
  if size != _TEACHER_SCAN_SIZE:
    print(
      "[INFO] Checkpoint height scan is 1.0 m by 0.6 m. "
      "New training uses the 1.3 m scan centered on the front body."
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
  pattern = _teacher_scan_pattern(size, offset)
  rays, _directions = pattern.generate_rays(None, "cpu")
  return int(rays.shape[0])


def _privileged_scan_sensor(cfg: ManagerBasedRlEnvCfg) -> RayCastSensorCfg:
  """The privileged height scan already installed on ``cfg``."""
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "privileged_height_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      return sensor
  raise SystemExit("Privileged teacher config has no height scan.")


def _teacher_scan_pattern(
  size: tuple[float, float],
  offset: tuple[float, float],
  resolution: float = _TEACHER_SCAN_RESOLUTION,
) -> GridPatternCfg:
  """Yaw-aligned grid on the torso, with rays lifted by ``_TEACHER_SCAN_ORIGIN_Z``."""
  return GridPatternCfg(
    size=size,
    resolution=resolution,
    offset=offset,
    offset_z=_TEACHER_SCAN_ORIGIN_Z,
  )


def _privileged_height_scan() -> RayCastSensorCfg:
  """Yaw-aligned scan on the back torso, centered on the front body.

  Ray origins sit ``_TEACHER_SCAN_ORIGIN_Z`` above the torso along yaw Z,
  so a tall bump is hit from above and pitch does not slide the grid.
  """
  return RayCastSensorCfg(
    name="privileged_height_scan",
    frame=ObjRef(type="body", name="back_torso", entity="robot"),
    ray_alignment="yaw",
    pattern=_teacher_scan_pattern(_TEACHER_SCAN_SIZE, _TEACHER_SCAN_OFFSET),
    max_distance=_TEACHER_SCAN_MAX_DISTANCE,
    exclude_parent_body=True,
    include_geom_groups=(0,),
    debug_vis=True,
  )


def _teacher_history_length(cfg: ManagerBasedRlEnvCfg) -> int:
  """Samples that span ``_TEACHER_HISTORY_S``, including the current step.

  The count is ``round(duration / step_dt) + 1``. When the policy step divides
  0.4 s, the oldest sample is exactly 0.4 s behind the newest. Changing
  ``decimation`` changes the count and leaves the time window alone.
  """
  step_dt = cfg.sim.mujoco.timestep * cfg.decimation
  if step_dt <= 0.0:
    raise ValueError(f"Policy step dt must be positive, got {step_dt}.")
  return max(1, round(_TEACHER_HISTORY_S / step_dt) + 1)


def _install_teacher_observations(cfg: ManagerBasedRlEnvCfg) -> None:
  """Clean proprio for the actor and the critic, plus sim-only privileged terms."""
  history = _teacher_history_length(cfg)
  cfg.observations = {
    "proprio": ObservationGroupCfg(
      terms=_teacher_proprio_terms(history_length=history),
      concatenate_terms=True,
      enable_corruption=False,
    ),
    "privileged": ObservationGroupCfg(
      terms=_teacher_privileged_terms(),
      concatenate_terms=True,
      enable_corruption=False,
    ),
  }


_WAIST_JOINT = ("waist",)


def sync_attitude_body(cfg: ManagerBasedRlEnvCfg, use_front: bool) -> None:
  """Point the upright vector and the roll penalty at one torso.

  The 12-D scheme uses ``front_torso``. Locked schemes keep the rear root.
  A config that has not installed observations or rewards yet is left alone.
  """
  body = _FRONT_TORSO if use_front else _REAR_TORSO
  _set_projected_gravity_body(cfg, body if use_front else None)
  _set_term_body(getattr(cfg, "rewards", None), "upright", body)
  roll_body = body if use_front else None
  _set_term_body(getattr(cfg, "rewards", None), "body_roll_l2", roll_body)
  _set_term_body(getattr(cfg, "metrics", None), "body_roll_l2", roll_body)


def _set_projected_gravity_body(cfg: ManagerBasedRlEnvCfg, body: str | None) -> None:
  """Write the projected-gravity body, or the root when ``body`` is None."""
  observations = getattr(cfg, "observations", None)
  if not isinstance(observations, dict) or "proprio" not in observations:
    return
  term = observations["proprio"].terms.get("projected_gravity")
  if term is None:
    return
  term.params["asset_cfg"] = _attitude_asset(body)


def _set_term_body(terms: dict | None, name: str, body: str | None) -> None:
  """Write one reward or metric body. Missing managers are left alone."""
  if not isinstance(terms, dict) or name not in terms:
    return
  terms[name].params["asset_cfg"] = _attitude_asset(body)


def _attitude_asset(body: str | None) -> SceneEntityCfg:
  """Robot asset, optionally pinned to one torso link."""
  if body is None:
    return SceneEntityCfg("robot")
  return SceneEntityCfg("robot", body_names=(body,))


def sync_waist_proprio(cfg: ManagerBasedRlEnvCfg, enabled: bool) -> None:
  """Add or remove waist position and velocity on the proprio group.

  The 12-D scheme needs both, placed just before the last action. Locked
  schemes omit them so the 11-D observation stays the same width. A config
  that has not installed observations yet is left alone.
  """
  observations = getattr(cfg, "observations", None)
  if not isinstance(observations, dict) or "proprio" not in observations:
    return
  terms = observations["proprio"].terms
  terms.pop("waist_pos", None)
  terms.pop("waist_vel", None)
  if not enabled:
    return
  history = terms["joint_vel"].history_length if "joint_vel" in terms else 1
  _insert_before_actions(terms, _waist_pos_term(), _waist_vel_term(history))


def _insert_before_actions(terms: dict, waist_pos: ObservationTermCfg, waist_vel: ObservationTermCfg) -> None:
  """Place the waist terms immediately before ``actions``, or at the end."""
  inserted: dict[str, ObservationTermCfg] = {}
  placed = False
  for key, term in terms.items():
    if key == "actions":
      inserted["waist_pos"] = waist_pos
      inserted["waist_vel"] = waist_vel
      placed = True
    inserted[key] = term
  if not placed:
    inserted["waist_pos"] = waist_pos
    inserted["waist_vel"] = waist_vel
  terms.clear()
  terms.update(inserted)


def _waist_pos_term() -> ObservationTermCfg:
  """Waist angle relative to the aligned pose."""
  return ObservationTermCfg(
    func=finite_joint_pos_rel,
    params={
      "biased": False,
      "asset_cfg": SceneEntityCfg("robot", joint_names=_WAIST_JOINT),
    },
  )


def _waist_vel_term(history_length: int) -> ObservationTermCfg:
  """Waist rate, with the same history window as the other joint velocities."""
  return ObservationTermCfg(
    func=finite_joint_vel_rel,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=_WAIST_JOINT)},
    history_length=history_length,
  )


def _teacher_proprio_terms(
  *,
  history_length: int,
) -> dict[str, ObservationTermCfg]:
  """Command, heading error, IMU, hips, knees, rates, torques, and the last action.

  Joint velocity, gyro, motor torque, and the last action keep
  ``history_length`` samples, oldest first. The other terms stay one frame.
  Sensor noise stays off. The student is the policy that should see it.
  """
  return {
    "command": ObservationTermCfg(
      func=mdp.generated_commands,
      params={"command_name": "twist"},
    ),
    "heading_sincos": ObservationTermCfg(
      func=heading_sincos,
      params={"command_name": "twist"},
    ),
    "projected_gravity": _projected_gravity_term(),
    "base_ang_vel": _gyro_term(history_length=history_length),
    "hip_pos": _hip_pos_term(),
    "knee_sincos": ObservationTermCfg(
      func=joint_pos_sincos,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=_KNEE_JOINTS)},
    ),
    "joint_vel": ObservationTermCfg(
      func=finite_joint_vel_rel,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=_ACTUATED_JOINTS)},
      history_length=history_length,
    ),
    "motor_torques": ObservationTermCfg(
      func=motor_torques,
      history_length=history_length,
    ),
    "actions": ObservationTermCfg(
      func=envs_mdp.last_action,
      history_length=history_length,
    ),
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


def _default_terrain_scales() -> dict[str, float]:
  """Zero scale on every teacher column until the Terrain tab raises it."""
  return {name: TEACHER_T_POSE_REWARD_SCALE for name in _teacher_sub_terrains()}


def _install_default_terrain_scales(cfg: ManagerBasedRlEnvCfg) -> None:
  """Hip pose and shin level start scaled to 0 on every column."""
  scales = _default_terrain_scales()
  for name in ("hip_pose", "shin_level"):
    term = cfg.rewards[name]
    term.func = wrap_terrain_scale(term.func)
    term.params["terrain_scale"] = dict(scales)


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
    "heading_error": RewardTermCfg(
      func=heading_error,
      weight=TEACHER_HEADING_WEIGHT,
      params={"command_name": "twist", "asset_cfg": robot},
    ),
    "combined_tracking": RewardTermCfg(
      func=combined_tracking,
      weight=TEACHER_COMBINED_TRACK_WEIGHT,
      params={
        "command_name": "twist",
        "lin_std": _LIN_VEL_STD,
        "ang_std": _ANG_VEL_STD,
        "asset_cfg": robot,
      },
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
    "backward_pitch": RewardTermCfg(
      func=backward_pitch,
      weight=TEACHER_BACKWARD_PITCH_WEIGHT,
      params={
        "deadzone": BACKWARD_PITCH_DEADZONE,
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
      func=action_rate_l2,
      weight=TEACHER_ACTION_RATE_WEIGHT,
    ),
    "tumble_action_rate_l2": RewardTermCfg(
      func=tumble_action_rate_l2,
      weight=TEACHER_TUMBLE_ACTION_RATE_WEIGHT,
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
    "tumble_climb": RewardTermCfg(
      func=tumble_climb,
      weight=TEACHER_TUMBLE_CLIMB_WEIGHT,
      params={
        "command_name": "twist",
        "command_min": TUMBLE_CLIMB_COMMAND_MIN,
        "stall_speed": TUMBLE_CLIMB_STALL_SPEED,
        "asset_cfg": robot,
      },
    ),
    "predictive_tumble": RewardTermCfg(
      func=predictive_tumble,
      weight=TEACHER_PREDICTIVE_TUMBLE_WEIGHT,
      params={
        "command_name": "twist",
        "step_radii": PREDICTIVE_TUMBLE_STEP_RADII,
        "command_min": PREDICTIVE_TUMBLE_COMMAND_MIN,
        "action_cap": PREDICTIVE_TUMBLE_ACTION_CAP,
        "sensor_name": "privileged_height_scan",
      },
    ),
    "climb_progress": RewardTermCfg(
      func=climb_progress,
      weight=TEACHER_CLIMB_PROGRESS_WEIGHT,
      params={
        "command_name": "twist",
        "speed": CLIMB_PROGRESS_SPEED,
        "min_height": CLIMB_PROGRESS_MIN_HEIGHT,
        "sensor_name": "privileged_height_scan",
        "asset_cfg": robot,
      },
    ),
    "body_roll_l2": RewardTermCfg(
      func=body_roll_l2,
      weight=TEACHER_BODY_ROLL_WEIGHT,
      params={"asset_cfg": robot},
    ),
    "hip_pose": RewardTermCfg(
      func=hip_pose,
      weight=TEACHER_HIP_POSE_WEIGHT,
      params={"asset_cfg": robot},
    ),
    "hip_inward": RewardTermCfg(
      func=hip_inward,
      weight=TEACHER_HIP_INWARD_WEIGHT,
      params={"asset_cfg": robot},
    ),
    "shin_level": RewardTermCfg(
      func=shin_level,
      weight=TEACHER_SHIN_LEVEL_WEIGHT,
      params={"asset_cfg": robot},
    ),
    "flat_tumble": RewardTermCfg(
      func=flat_tumble,
      weight=TEACHER_FLAT_TUMBLE_WEIGHT,
      params={
        "min_height": CLIMB_PROGRESS_MIN_HEIGHT,
        "sensor_name": "privileged_height_scan",
      },
    ),
    "tumble_switch": RewardTermCfg(
      func=tumble_switch,
      weight=TEACHER_TUMBLE_SWITCH_WEIGHT,
    ),
    "tumble_wheel_speed": RewardTermCfg(
      func=tumble_wheel_speed,
      weight=TEACHER_TUMBLE_WHEEL_SPEED_WEIGHT,
      params={"std": TUMBLE_WHEEL_SPEED_STD},
    ),
    "stand_still": RewardTermCfg(
      func=stand_still,
      weight=TEACHER_STAND_STILL_WEIGHT,
      params={"command_name": "twist"},
    ),
    "stuck": RewardTermCfg(
      func=stuck,
      weight=TEACHER_STUCK_WEIGHT,
      params={"command_name": "twist"},
    ),
    "reverse_hacking": RewardTermCfg(
      func=reverse_hacking,
      weight=TEACHER_REVERSE_HACKING_WEIGHT,
      params={"command_name": "twist", "asset_cfg": robot},
    ),
  }
  cfg.metrics = {
    "actual_linear_velocity": MetricsTermCfg(
      func=actual_linear_velocity, params={"asset_cfg": robot}
    ),
    "actual_yaw_rate": MetricsTermCfg(
      func=actual_yaw_rate, params={"asset_cfg": robot}
    ),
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
  _install_default_terrain_scales(cfg)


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
  """Reset-sampled friction, mass, COM, and effort, plus 0–4 step delay.

  Encoder bias is dropped. It offsets hip position targets, and the teacher
  reads the true joint angle.
  """
  cfg.events.pop("encoder_bias", None)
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
    func=write_scheduled_params,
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
  """Copy actuator cfgs so the shared robot config stays at zero delay."""
  robot = cfg.scene.entities["robot"]
  assert robot.articulation is not None
  low, high = _COMMAND_DELAY_LAGS
  robot.articulation.actuators = tuple(
    replace(act, delay_min_lag=low, delay_max_lag=high)
    for act in robot.articulation.actuators
  )


def _install_teacher_curriculum(cfg: ManagerBasedRlEnvCfg) -> None:
  """Row progress, the column gates, and the schedule log."""
  cfg.curriculum = {
    "terrain_levels": CurriculumTermCfg(
      func=terrain_levels_with_bump_gate,
      params={"command_name": "twist"},
    ),
    "terrain_columns": CurriculumTermCfg(func=gate_phase_a_columns),
    "teacher_schedule": CurriculumTermCfg(func=log_teacher_schedule),
  }


def _install_tile_timeout(cfg: ManagerBasedRlEnvCfg) -> None:
  """Reset when the root leaves its spawn tile, and count that as a timeout.

  Playback removes this. The viewer is meant to keep running after the robot
  leaves the tile.
  """
  cfg.terminations["left_spawn_tile"] = TerminationTermCfg(
    func=left_spawn_tile,
    time_out=True,
  )


def _apply_teacher_play(cfg: ManagerBasedRlEnvCfg) -> None:
  """No episode clock and a random tile. Leaving the tile does not reset."""
  cfg.episode_length_s = int(1e9)
  cfg.observations["proprio"].enable_corruption = False
  cfg.events.pop("push_robot", None)
  cfg.curriculum = {}
  cfg.terminations.pop("out_of_terrain_bounds", None)
  cfg.terminations.pop("left_spawn_tile", None)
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
