"""Named action layouts for the privileged teacher.

Ids are the compatibility key. ``sin_tumble`` is the 11-D default: hip
position, a knee sin pose, one shared tumble speed, and side-coupled wheels.
``knee_velocity`` is 10-D: the same hips and wheels, plus four joint-frame
knee angular velocities, with no tumble and no sin pose. Do not change the
dimension of an existing id. Add a new id to :data:`ACTION_SPACES` instead.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from mjlab.actuator import DcMotorActuatorCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg, JointVelocityActionCfg

from walter_rl.assets.walter_fs.walter_constants import (
  HIP_ACTION_SCALE,
  HIP_COMMAND_CLIP_FRONT,
  HIP_COMMAND_CLIP_REAR,
  KNEE_POSE_STIFFNESS,
  KNEE_TUMBLE_COAST_SPEED,
  KNEE_TUMBLE_HYSTERESIS,
  KNEE_TUMBLE_THRESHOLD,
  KNEE_VELOCITY_ACTION_SCALE,
  KNEE_VELOCITY_GAIN,
  WHEEL_ACTION_SCALE,
)
from walter_rl.tasks.velocity.mdp.knee_actions import (
  AbsoluteKneeSinActionCfg,
  KneeTumbleActionCfg,
)
from walter_rl.tasks.velocity.mdp.wheel_lock import SideCoupledWheelVelocityActionCfg

_KneeTerms = Callable[[], dict]


@dataclass(frozen=True)
class ActionSpace:
  """One stable policy layout.

  ``use_knee_position_gain`` is true when the panel's knee position gain
  holds a pose. A velocity scheme leaves it false and the installer forces
  knee stiffness to 0.
  """

  id: str
  label: str
  use_knee_position_gain: bool
  knee_terms: _KneeTerms


def _sin_tumble_knees() -> dict:
  """Knee sin pose plus one shared tumble speed.

  ``[4:8]`` is the sin pose, scale 1. ``[8]`` is tumble. Above
  ``KNEE_TUMBLE_THRESHOLD`` every knee spins at
  ``(raw - threshold) * KNEE_VELOCITY_ACTION_SCALE`` rad/s and the pose is
  ignored. Falling through the threshold coasts at
  ``KNEE_TUMBLE_COAST_SPEED`` until the shin is within the settle tolerance
  of the commanded angle. Past that angle the sin pose locks.
  """
  return {
    "knee_pos": AbsoluteKneeSinActionCfg(
      entity_name="robot",
      actuator_names=(r".*_knee",),
      scale=1.0,
      offset=0.0,
    ),
    "knee_tumble": KneeTumbleActionCfg(
      entity_name="robot",
      actuator_names=(r".*_knee",),
      scale=KNEE_VELOCITY_ACTION_SCALE,
      offset=0.0,
      use_default_offset=False,
      threshold=KNEE_TUMBLE_THRESHOLD,
      hysteresis=KNEE_TUMBLE_HYSTERESIS,
      coast_speed=KNEE_TUMBLE_COAST_SPEED,
    ),
  }


def _knee_velocity_knees() -> dict:
  """Four knee angular velocities in the joint frame.

  Action 1 commands ``KNEE_VELOCITY_ACTION_SCALE`` rad/s. The sign is the
  joint axis, with no world-frame flip. There is no sin pose and no tumble.
  """
  return {
    "knee_vel": JointVelocityActionCfg(
      entity_name="robot",
      actuator_names=(r".*_knee",),
      scale=KNEE_VELOCITY_ACTION_SCALE,
      use_default_offset=False,
    ),
  }


ACTION_SPACES: tuple[ActionSpace, ...] = (
  ActionSpace(
    id="sin_tumble",
    label="11-D controller",
    use_knee_position_gain=True,
    knee_terms=_sin_tumble_knees,
  ),
  ActionSpace(
    id="knee_velocity",
    label="10-D controller",
    use_knee_position_gain=False,
    knee_terms=_knee_velocity_knees,
  ),
)
DEFAULT_ACTION_SPACE = ACTION_SPACES[0].id
_BY_ID = {space.id: space for space in ACTION_SPACES}


def action_space(space_id: str) -> ActionSpace:
  """Return the scheme named ``space_id``.

  An unknown id raises :class:`~walter_rl.panel.overlay.OverlayError`.
  """
  found = _BY_ID.get(space_id)
  if found is not None:
    return found
  from walter_rl.panel.overlay import OverlayError

  known = ", ".join(space.id for space in ACTION_SPACES)
  raise OverlayError(f"Unknown action space '{space_id}'. Known spaces: {known}.")


def knee_stiffness(space_id: str, position_gain: float) -> float:
  """Knee position stiffness for ``space_id``.

  The sin-pose controller uses ``position_gain``. A velocity controller
  returns 0 so the position loop does not fight the speed target.
  """
  if action_space(space_id).use_knee_position_gain:
    return float(position_gain)
  return 0.0


def install_action_space(cfg: ManagerBasedRlEnvCfg, space_id: str) -> None:
  """Rebuild ``cfg.actions`` and the knee servo for one registered scheme.

  Term order is hip, then knees, then wheels. A second call replaces the
  first, so leftover terms from the rough-terrain plant cannot remain.
  Knee damping is ``KNEE_VELOCITY_GAIN``. Stiffness is the pose gain for
  ``sin_tumble`` and 0 for a velocity scheme.
  """
  space = action_space(space_id)
  actions = {"hip_pos": _hip_position()}
  actions.update(space.knee_terms())
  actions["wheel_vel"] = _wheel_velocity()
  cfg.actions = actions
  stiffness = KNEE_POSE_STIFFNESS if space.use_knee_position_gain else 0.0
  write_knee_servo(cfg, stiffness, KNEE_VELOCITY_GAIN)


def write_knee_servo(cfg: ManagerBasedRlEnvCfg, stiffness: float, damping: float) -> None:
  """Set knee stiffness and damping. Hips, wheels, and delay stay as they are."""
  robot = cfg.scene.entities["robot"]
  assert robot.articulation is not None
  robot.articulation.actuators = tuple(
    _knee_servo(actuator, stiffness, damping)
    for actuator in robot.articulation.actuators
  )


def _hip_position() -> JointPositionActionCfg:
  """Hip stance. Scale ±70 deg, outward clip, position PD."""
  return JointPositionActionCfg(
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
  )


def _wheel_velocity() -> SideCoupledWheelVelocityActionCfg:
  """One velocity command for the left axles and one for the right."""
  return SideCoupledWheelVelocityActionCfg(
    entity_name="robot",
    actuator_names=(r".*_axle[12]",),
    scale=WHEEL_ACTION_SCALE,
    use_default_offset=False,
  )


def _knee_servo(cfg, stiffness: float, damping: float):
  """Position stiffness and velocity damping on a knee actuator only."""
  if not isinstance(cfg, DcMotorActuatorCfg):
    return cfg
  names = cfg.target_names_expr
  if not any(str(name).endswith("_knee") for name in names):
    return cfg
  return replace(cfg, stiffness=stiffness, damping=damping)
