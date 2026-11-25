"""Lock the waist and stiffen the hip servos on a velocity scene.

The privileged teacher does not command ``waist``. An equality holds that
hinge at zero. The nominal hip stiffness folds under wheel torque, so the
hip position servo is raised when the scene is built.
"""

from __future__ import annotations

from dataclasses import replace

import mujoco
import numpy as np

from mjlab.actuator import BuiltinPositionActuatorCfg, DcMotorActuatorCfg
from mjlab.envs import ManagerBasedRlEnvCfg

from walter_rl.assets.walter_fs.walter_constants import get_spec, get_walter_fs_robot_cfg

# N·m/rad and N·m·s/rad. The asset default (20, 10) cannot hold a thigh
# against wheel torque, so a zero hip target folds to the stop.
HIP_SERVO_STIFFNESS = 800.0
HIP_SERVO_DAMPING = 100.0

# Short enough that a large moment leaves the waist within about 0.01 deg of 0.
_WAIST_LOCK_SOLREF = (0.002, 1.0)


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


def _stiff_hip(cfg):
  """Raise a hip position servo. Knee and wheel actuators stay as they are."""
  if not isinstance(cfg, (BuiltinPositionActuatorCfg, DcMotorActuatorCfg)):
    return cfg
  if not any(str(name).endswith("_hip") for name in cfg.target_names_expr):
    return cfg
  return replace(cfg, stiffness=HIP_SERVO_STIFFNESS, damping=HIP_SERVO_DAMPING)
