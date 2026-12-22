"""Lock or command the waist, and stiffen the hip servos on a velocity scene.

The 11-D and 10-D teachers do not command ``waist``. An equality holds that
hinge at zero. The 12-D scheme drops the equality and drives the hinge with
a position servo. The nominal hip stiffness folds under wheel torque, so the
hip position servo is raised when the scene is built.
"""

from __future__ import annotations

from dataclasses import replace

import mujoco
import numpy as np

from mjlab.actuator import BuiltinPositionActuatorCfg, DcMotorActuatorCfg
from mjlab.envs import ManagerBasedRlEnvCfg

from walter_rl.assets.walter_fs.walter_constants import (
  WAIST_ACTION_SCALE,
  WALTER_FS_ARTICULATION,
  get_spec,
  get_walter_fs_robot_cfg,
)

# N·m/rad and N·m·s/rad. The asset default (20, 10) cannot hold a thigh
# against wheel torque, so a zero hip target folds to the stop.
HIP_SERVO_STIFFNESS = 800.0
HIP_SERVO_DAMPING = 100.0

# Short enough that a large moment leaves the waist within about 0.01 deg of 0.
_WAIST_LOCK_SOLREF = (0.002, 1.0)
# N·m/rad and N·m·s/rad. Same order as the hip servo so a twist command holds
# against the front body instead of sagging back toward zero.
WAIST_POSITION_GAIN = 800.0
WAIST_VELOCITY_GAIN = 80.0
# N·m. The torque observation divides waist effort by this limit.
WAIST_EFFORT_LIMIT = 200.0
# The articulation soft-limit factor pulls the usable range inside the hard
# stop. Widen the stop so a command of ±1, which is ±π/4, sits on the soft
# limit and the constraint does not fight the servo.
_WAIST_HARD_RANGE = WAIST_ACTION_SCALE / WALTER_FS_ARTICULATION.soft_joint_pos_limit_factor


def lock_waist(cfg: ManagerBasedRlEnvCfg) -> None:
  """Fix ``waist`` at 0 and raise the hip position servo on a copied articulation.

  The shared robot config is copied before the gains change, so other scenes
  keep the asset defaults. Knee actuators are left for the caller.
  """
  robot = get_walter_fs_robot_cfg()
  assert robot.articulation is not None
  robot.articulation = replace(robot.articulation)
  robot.spec_fn = _spec_with_fixed_waist
  robot.articulation.actuators = tuple(
    _stiff_hip(actuator) for actuator in robot.articulation.actuators
  )
  cfg.scene.entities["robot"] = robot
  cfg.actions.pop("waist", None)


def use_locked_waist(cfg: ManagerBasedRlEnvCfg) -> None:
  """Put the equality back and drop a waist position servo, if one was installed.

  Hip and knee actuators stay as they are. A second call is a no-op aside
  from rebuilding the actuator tuple.
  """
  robot = cfg.scene.entities["robot"]
  assert robot.articulation is not None
  robot.spec_fn = _spec_with_fixed_waist
  robot.articulation.actuators = tuple(
    actuator for actuator in robot.articulation.actuators if not is_waist_actuator(actuator)
  )


def use_commanded_waist(
  cfg: ManagerBasedRlEnvCfg,
  stiffness: float = WAIST_POSITION_GAIN,
  damping: float = WAIST_VELOCITY_GAIN,
) -> None:
  """Free ``waist`` and attach one position servo. A second call replaces it.

  Command delay is copied from the hip servo so this actuator matches the
  plant the scene already built. The caller can still overwrite the delay.
  """
  robot = cfg.scene.entities["robot"]
  assert robot.articulation is not None
  robot.spec_fn = _spec_with_commanded_waist
  kept = tuple(
    actuator for actuator in robot.articulation.actuators if not is_waist_actuator(actuator)
  )
  low, high = _hip_delay(kept)
  servo = replace(
    _waist_actuator(stiffness, damping),
    delay_min_lag=low,
    delay_max_lag=high,
  )
  robot.articulation.actuators = (*kept, servo)


def write_waist_servo(cfg: ManagerBasedRlEnvCfg, stiffness: float, damping: float) -> None:
  """Set waist position and velocity gains. Other actuators stay as they are."""
  robot = cfg.scene.entities["robot"]
  assert robot.articulation is not None
  robot.articulation.actuators = tuple(
    _retune_waist(actuator, stiffness, damping)
    for actuator in robot.articulation.actuators
  )


def is_waist_actuator(cfg) -> bool:
  """True when this actuator targets the waist hinge."""
  names = getattr(cfg, "target_names_expr", ())
  return any(str(name) == "waist" for name in names)


def _spec_with_fixed_waist() -> mujoco.MjSpec:
  """Drop the waist spring and constrain ``waist`` to 0."""
  spec = get_spec()
  for joint in spec.joints:
    if joint.name != "waist":
      continue
    joint.stiffness[:] = 0.0
    joint.damping[:] = 0.0
  equality = spec.add_equality(
    name="waist_fixed",
    type=mujoco.mjtEq.mjEQ_JOINT,
    name1="waist",
  )
  # a0 + a1 q = 0, with a1 = 1, so the joint angle is 0.
  equality.data[:5] = np.array([0.0, 1.0, 0.0, 0.0, 0.0])
  equality.solref[:] = np.array(_WAIST_LOCK_SOLREF)
  return spec


def _spec_with_commanded_waist() -> mujoco.MjSpec:
  """Drop the waist spring and open the hinge to the commanded twist.

  The passive spring would pull a nonzero command back toward zero. The
  position servo is the only torque on this hinge.
  """
  spec = get_spec()
  for joint in spec.joints:
    if joint.name != "waist":
      continue
    joint.stiffness[:] = 0.0
    joint.damping[:] = 0.0
    joint.limited = mujoco.mjtLimited.mjLIMITED_TRUE
    joint.range[:] = np.array([-_WAIST_HARD_RANGE, _WAIST_HARD_RANGE])
  return spec


def _waist_actuator(stiffness: float, damping: float) -> BuiltinPositionActuatorCfg:
  """Position PD on ``waist``. Effort is capped so a missed command cannot wind up."""
  return BuiltinPositionActuatorCfg(
    target_names_expr=("waist",),
    stiffness=stiffness,
    damping=damping,
    effort_limit=WAIST_EFFORT_LIMIT,
  )


def _retune_waist(cfg, stiffness: float, damping: float):
  """Write position and velocity gains onto the waist servo only."""
  if not is_waist_actuator(cfg):
    return cfg
  return replace(cfg, stiffness=float(stiffness), damping=float(damping))


def _hip_delay(actuators) -> tuple[int, int]:
  """Command delay already installed on a hip, or zeros when no hip is present."""
  for actuator in actuators:
    names = getattr(actuator, "target_names_expr", ())
    if any(str(name).endswith("_hip") for name in names):
      return int(actuator.delay_min_lag), int(actuator.delay_max_lag)
  return 0, 0


def _stiff_hip(cfg):
  """Raise a hip position servo. Knee and wheel actuators stay as they are."""
  if not isinstance(cfg, (BuiltinPositionActuatorCfg, DcMotorActuatorCfg)):
    return cfg
  if not any(str(name).endswith("_hip") for name in cfg.target_names_expr):
    return cfg
  return replace(cfg, stiffness=HIP_SERVO_STIFFNESS, damping=HIP_SERVO_DAMPING)
