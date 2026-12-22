"""Named action layouts for the privileged teacher.

Ids are the compatibility key. ``sin_tumble`` is the 11-D default: hip
position, a knee sin pose, one shared tumble speed, and side-coupled wheels.
``knee_velocity`` is 10-D: the same hips and wheels, plus four joint-frame
knee angular velocities, with no tumble and no sin pose. ``sin_tumble_plus``
is 11-D with the same commands as ``sin_tumble``, but the tumble is one
shared shin angle instead of four independent speeds, and each hip commands
both sides of straight down. ``waist`` is 12-D:
that shared-angle tumble plus one waist position. Do not change the
dimension of an existing id. Add a new id to :data:`ACTION_SPACES` instead.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from mjlab.actuator import DcMotorActuatorCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg, JointVelocityActionCfg

from walter_rl.assets.walter_fs.waist import use_commanded_waist, use_locked_waist
from walter_rl.assets.walter_fs.walter_constants import (
  HIP_ACTION_SCALE,
  HIP_COMMAND_CLIP_BOTH,
  HIP_COMMAND_CLIP_FRONT,
  HIP_COMMAND_CLIP_REAR,
  KNEE_POSE_STIFFNESS,
  KNEE_TUMBLE_COAST_SPEED,
  KNEE_TUMBLE_HYSTERESIS,
  KNEE_TUMBLE_THRESHOLD,
  KNEE_VELOCITY_ACTION_SCALE,
  KNEE_VELOCITY_GAIN,
  WAIST_ACTION_SCALE,
  WHEEL_ACTION_SCALE,
)
from walter_rl.tasks.velocity.mdp.knee_actions import (
  AbsoluteKneeSinActionCfg,
  EqualKneeTumbleActionCfg,
  KneeTumbleActionCfg,
)
from walter_rl.tasks.velocity.mdp.waist_action import WaistPositionActionCfg
from walter_rl.tasks.velocity.mdp.wheel_lock import SideCoupledWheelVelocityActionCfg

_KneeTerms = Callable[[], dict]


@dataclass(frozen=True)
class StdChannelCounts:
  """How many policy channels share one initial standard deviation.

  Order is hip, knee, tumble, waist, wheel. ``tumble`` is 0 when the scheme
  has no tumble action, and ``waist`` is 0 when the waist stays locked. The
  expander omits a count of 0.
  """

  hip: int
  knee: int
  tumble: int
  wheel: int
  waist: int = 0


@dataclass(frozen=True)
class ActionSpace:
  """One stable policy layout.

  ``use_knee_position_gain`` is true when the panel's knee position gain
  holds a pose. A velocity scheme leaves it false and the installer forces
  knee stiffness to 0. ``std_groups`` is the channel count for each
  Gaussian initial-std number. ``both_hip_directions`` lets each hip command
  either side of straight down. Left false, the hip target stays outward
  splay only.
  """

  id: str
  label: str
  use_knee_position_gain: bool
  commands_waist: bool
  knee_terms: _KneeTerms
  std_groups: StdChannelCounts
  both_hip_directions: bool = False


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


def _equal_tumble_knees() -> dict:
  """11-D knees whose tumble is one shared shin angle.

  The sin pose and the tumble threshold match ``sin_tumble``. Above the
  threshold the shared angle advances at the same excess speed, and the
  position servo holds every shin on it.
  """
  terms = _sin_tumble_knees()
  tumble = terms["knee_tumble"]
  terms["knee_tumble"] = EqualKneeTumbleActionCfg(
    entity_name=tumble.entity_name,
    actuator_names=tumble.actuator_names,
    scale=tumble.scale,
    offset=tumble.offset,
    use_default_offset=tumble.use_default_offset,
    threshold=tumble.threshold,
    hysteresis=tumble.hysteresis,
    coast_speed=tumble.coast_speed,
  )
  return terms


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
    commands_waist=False,
    knee_terms=_sin_tumble_knees,
    std_groups=StdChannelCounts(hip=4, knee=4, tumble=1, waist=0, wheel=2),
  ),
  ActionSpace(
    id="sin_tumble_plus",
    label="11-D+ controller",
    use_knee_position_gain=True,
    commands_waist=False,
    knee_terms=_equal_tumble_knees,
    std_groups=StdChannelCounts(hip=4, knee=4, tumble=1, waist=0, wheel=2),
    both_hip_directions=True,
  ),
  ActionSpace(
    id="knee_velocity",
    label="10-D controller",
    use_knee_position_gain=False,
    commands_waist=False,
    knee_terms=_knee_velocity_knees,
    std_groups=StdChannelCounts(hip=4, knee=4, tumble=0, waist=0, wheel=2),
  ),
  ActionSpace(
    id="waist",
    label="12-D waist",
    use_knee_position_gain=True,
    commands_waist=True,
    knee_terms=_equal_tumble_knees,
    std_groups=StdChannelCounts(hip=4, knee=4, tumble=1, waist=1, wheel=2),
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


def expand_action_std(
  space_id: str,
  hip: float,
  knee: float,
  tumble: float,
  waist: float,
  wheel: float,
) -> list[float]:
  """Repeat each group's standard deviation once per channel.

  Order matches the policy: hips, knees, tumble, waist, wheels. A count of
  0, which is tumble on the 10-D controller and waist on the locked schemes,
  is left out. An unknown scheme raises. A negative count raises, because
  repeating a negative number of times would silently drop the group.
  """
  groups = action_space(space_id).std_groups
  counts = (
    ("hip", groups.hip, hip),
    ("knee", groups.knee, knee),
    ("tumble", groups.tumble, tumble),
    ("waist", groups.waist, waist),
    ("wheel", groups.wheel, wheel),
  )
  vector: list[float] = []
  for name, count, value in counts:
    if count < 0:
      raise ValueError(f"Action std group {name} has a negative count.")
    vector.extend([float(value)] * count)
  return vector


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

  Term order is hip, then knees, then the waist when this scheme commands
  it, then wheels. A second call replaces the first, so leftover terms from
  another scheme cannot remain. Knee damping is ``KNEE_VELOCITY_GAIN``.
  Stiffness is the pose gain for a sin-pose scheme and 0 for a velocity
  scheme. The waist equality stays on unless ``commands_waist`` is set.
  Hips clip to the full ±70 deg stop when ``both_hip_directions`` is set,
  and to outward splay otherwise.
  """
  space = action_space(space_id)
  actions = {"hip_pos": _hip_position(space.both_hip_directions)}
  actions.update(space.knee_terms())
  if space.commands_waist:
    actions["waist_pos"] = _waist_position()
  actions["wheel_vel"] = _wheel_velocity()
  cfg.actions = actions
  stiffness = KNEE_POSE_STIFFNESS if space.use_knee_position_gain else 0.0
  write_knee_servo(cfg, stiffness, KNEE_VELOCITY_GAIN)
  if space.commands_waist:
    use_commanded_waist(cfg)
  else:
    use_locked_waist(cfg)
  from walter_rl.tasks.velocity.config.walter_fs.env_cfgs import (
    sync_attitude_body,
    sync_waist_proprio,
  )

  sync_waist_proprio(cfg, space.commands_waist)
  sync_attitude_body(cfg, space.commands_waist)


def write_knee_servo(cfg: ManagerBasedRlEnvCfg, stiffness: float, damping: float) -> None:
  """Set knee stiffness and damping. Hips, wheels, and delay stay as they are."""
  robot = cfg.scene.entities["robot"]
  assert robot.articulation is not None
  robot.articulation.actuators = tuple(
    _knee_servo(actuator, stiffness, damping)
    for actuator in robot.articulation.actuators
  )


_HIP_JOINTS = ("fl_hip", "fr_hip", "bl_hip", "br_hip")


def _hip_position(both_directions: bool) -> JointPositionActionCfg:
  """Hip stance. Scale ±70 deg, position PD, clipped to the joint stop or to outward splay."""
  return JointPositionActionCfg(
    entity_name="robot",
    actuator_names=(r".*_hip",),
    scale=HIP_ACTION_SCALE,
    use_default_offset=True,
    clip=_hip_clip(both_directions),
  )


def _hip_clip(both_directions: bool) -> dict[str, tuple[float, float]]:
  """Joint-radian limits for the four hip position targets.

  Both directions use the mechanical stop on every hip. Outward splay keeps
  the front hips at or below straight down and the rear hips at or above it.
  """
  if both_directions:
    return {name: HIP_COMMAND_CLIP_BOTH for name in _HIP_JOINTS}
  return {
    "fl_hip": HIP_COMMAND_CLIP_FRONT,
    "fr_hip": HIP_COMMAND_CLIP_FRONT,
    "bl_hip": HIP_COMMAND_CLIP_REAR,
    "br_hip": HIP_COMMAND_CLIP_REAR,
  }


def _waist_position() -> WaistPositionActionCfg:
  """Waist twist. 0 is aligned. ±1 is ±π/4 rad, and the target is clipped there."""
  limit = WAIST_ACTION_SCALE
  return WaistPositionActionCfg(
    entity_name="robot",
    actuator_names=("waist",),
    scale=limit,
    offset=0.0,
    use_default_offset=False,
    clip={"waist": (-limit, limit)},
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
