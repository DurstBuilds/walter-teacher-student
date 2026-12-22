"""Live torque and speed bars for every joint motor in the Viser sidebar.

When an actuator sets ``joint_to_actuator_gear``, values are shown at the
actuator output (CubeMars gearbox output): torque in N·m and speed in rpm.
Otherwise joint torque (N·m) and joint speed (rpm) are shown.
"""

from __future__ import annotations

import html
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np
import viser

from mjlab.actuator.actuator import TransmissionType
from mjlab.utils.mujoco import dof_width

_BAR_HEIGHT_PX = 18
_LABEL_WIDTH_PX = 168
_RAD_S_TO_RPM = 60.0 / math.tau


@dataclass(frozen=True)
class JointMotor:
  """One 1-DoF joint motor and the tensors that hold its state."""

  label: str
  entity_name: str
  dof_index: int
  actuator: Any
  target_index: int


def list_joint_motors(
  scene: Any,
  joint_label: Callable[[str], str] | None = None,
) -> list[JointMotor]:
  """Return every 1-DoF joint motor on the scene, in actuator order."""
  entities = [
    (name, entity)
    for name, entity in scene.entities.items()
    if any(_is_joint_actuator(actuator) for actuator in entity.actuators)
  ]
  prefix_entity = len(entities) > 1
  motors: list[JointMotor] = []
  for name, entity in entities:
    motors.extend(_entity_motors(name, entity, prefix_entity, joint_label))
  return motors


def bar_fractions(values: np.ndarray, limits: np.ndarray) -> np.ndarray:
  """Map each value to a 0–1 bar length.

  A finite positive limit is that motor's full scale. Motors without one
  use the largest absolute value in the section, so a single unscaled
  motor does not sit at full width while others are larger.
  """
  fractions = np.zeros(values.shape, dtype=np.float64)
  has_limit = np.isfinite(limits) & (limits > 0.0)
  fractions[has_limit] = np.abs(values[has_limit]) / limits[has_limit]
  if np.any(~has_limit):
    peak = float(np.max(np.abs(values))) if values.size else 0.0
    fractions[~has_limit] = np.abs(values[~has_limit]) / max(peak, 1e-9)
  return np.clip(fractions, 0.0, 1.0)


class SignedBarPanel:
  """Horizontal bars whose length is the absolute value and color is the sign."""

  def __init__(
    self,
    server: viser.ViserServer,
    labels: list[str],
    label_width: int = _LABEL_WIDTH_PX,
  ) -> None:
    """Create an empty HTML bar list in the current GUI folder."""
    self._labels = labels
    self._label_width = label_width
    self._html = server.gui.add_html(_waiting_markup())

  def update(self, values: np.ndarray, limits: np.ndarray) -> None:
    """Replace the bars with the latest values."""
    fractions = bar_fractions(values, limits)
    self._html.content = _bars_markup(
      self._labels, values, fractions, self._label_width
    )

  def cleanup(self) -> None:
    """Remove the HTML element from the GUI."""
    self._html.remove()


_CONTROL_ERROR_LABEL_WIDTH_PX = 200


class ControlErrorPanel:
  """Signed bars for the loop errors of one environment."""

  def __init__(self, server: viser.ViserServer, labels: list[str]) -> None:
    """Create the bar list in the current GUI folder."""
    self._bars = SignedBarPanel(
      server, labels, label_width=_CONTROL_ERROR_LABEL_WIDTH_PX
    )

  def update(self, rows: tuple[tuple[str, float, float], ...]) -> None:
    """Redraw from ``(name, error, full_scale)`` rows."""
    values = np.array([value for _name, value, _scale in rows], dtype=np.float64)
    limits = np.array([scale for _name, _value, scale in rows], dtype=np.float64)
    self._bars.update(values, limits)

  def cleanup(self) -> None:
    """Remove the bar list from the GUI."""
    self._bars.cleanup()


@dataclass(frozen=True)
class ActionChannel:
  """One column of an action term and the label drawn beside its bar."""

  label: str
  term: Any
  index: int


_ACTION_UNIT = {
  "JointPositionAction": "rad",
  "RelativeJointPositionAction": "rad",
  "JointVelocityAction": "rad/s",
  "LockableWheelVelocityAction": "rad/s",
  "AbsoluteKneeSinAction": "sin",
}
_ACTION_KIND = {
  "JointPositionAction": "position",
  "RelativeJointPositionAction": "position step",
  "JointVelocityAction": "velocity",
  "LockableWheelVelocityAction": "velocity",
  "AbsoluteKneeSinAction": "sin pose",
  "KneeTumbleAction": "tumble",
  "EqualKneeTumbleAction": "tumble",
  "SideCoupledWheelVelocityAction": "action",
}
# Shared knee spin. The 11-D+ class subclasses the 11-D one, but this file
# matches on the class name so the subclass needs its own entry.
_TUMBLE_ACTIONS = frozenset({"KneeTumbleAction", "EqualKneeTumbleAction"})
# Policy order is [left, right]. The term's target list is the eight axles.
_SIDE_COUPLED_WHEEL = "SideCoupledWheelVelocityAction"
_SIDE_WHEEL_LABELS = ("Left wheels", "Right wheels")


def action_groups(
  env: Any,
  joint_label: Callable[[str], str] | None = None,
) -> list[tuple[str, list[ActionChannel]]]:
  """Group the policy action by term, in action-manager order."""
  manager = getattr(env, "action_manager", None)
  terms = getattr(manager, "active_terms", None)
  if not terms:
    return []
  groups: list[tuple[str, list[ActionChannel]]] = []
  for name in terms:
    term = manager.get_term(name)
    channels = _term_channels(term, joint_label)
    if channels:
      groups.append((_action_folder(name, term), channels))
  return groups


class ActionSidebar:
  """One signed-bar folder per action term."""

  def __init__(
    self,
    server: viser.ViserServer,
    groups: list[tuple[str, list[ActionChannel]]],
  ) -> None:
    """Add a folder of bars for each action term."""
    self._panels: list[tuple[list[ActionChannel], SignedBarPanel]] = []
    for title, channels in groups:
      with server.gui.add_folder(title):
        labels = [channel.label for channel in channels]
        self._panels.append((channels, SignedBarPanel(server, labels)))

  def update(self, env_idx: int) -> None:
    """Redraw every action folder for the selected environment."""
    for channels, panel in self._panels:
      values, limits = _sample_actions(channels, env_idx)
      panel.update(values, limits)

  def cleanup(self) -> None:
    """Remove the action bar folders from the GUI."""
    for _channels, panel in self._panels:
      panel.cleanup()


class MotorSidebar:
  """Torque and speed sections for the motors on one scene."""

  def __init__(
    self, server: viser.ViserServer, scene: Any, motors: list[JointMotor]
  ) -> None:
    """Add a Torque folder and a Speed folder under the current GUI context."""
    self._scene = scene
    self._motors = motors
    labels = [motor.label for motor in motors]
    with server.gui.add_folder("Torque (N·m)"):
      self._torque = SignedBarPanel(server, labels)
    with server.gui.add_folder("Speed (rpm)"):
      self._speed = SignedBarPanel(server, labels)

  def update(self, env_idx: int) -> None:
    """Read the selected environment and redraw both sections."""
    torques, speeds, torque_limits, speed_limits = _sample(
      self._scene, self._motors, env_idx
    )
    self._torque.update(torques, torque_limits)
    self._speed.update(speeds, speed_limits)

  def cleanup(self) -> None:
    """Remove both bar panels from the GUI."""
    self._torque.cleanup()
    self._speed.cleanup()


def _term_channels(
  term: Any,
  joint_label: Callable[[str], str] | None,
) -> list[ActionChannel]:
  if type(term).__name__ == _SIDE_COUPLED_WHEEL:
    return _side_wheel_channels(term)
  names = list(getattr(term, "target_names", []) or [])
  channels: list[ActionChannel] = []
  for index in range(int(term.action_dim)):
    if type(term).__name__ in _TUMBLE_ACTIONS:
      label = "all knees"
    else:
      raw_name = names[index] if index < len(names) else str(index)
      label = joint_label(raw_name) if joint_label is not None else raw_name
    channels.append(ActionChannel(label, term, index))
  return channels


def _side_wheel_channels(term: Any) -> list[ActionChannel]:
  """One bar per side. Index 0 is left and index 1 is right.

  ``target_names`` lists the eight axles, left group first. Using the first
  two of those names would label both policy outputs as left wheels.
  """
  count = int(term.action_dim)
  channels: list[ActionChannel] = []
  for index in range(count):
    if count == len(_SIDE_WHEEL_LABELS):
      label = _SIDE_WHEEL_LABELS[index]
    else:
      label = f"Wheel {index + 1}"
    channels.append(ActionChannel(label, term, index))
  return channels


def _action_folder(name: str, term: Any) -> str:
  class_name = type(term).__name__
  joint = name.split("_", 1)[0]
  kind = _ACTION_KIND.get(class_name, "command")
  title = f"{joint} {kind}".capitalize()
  unit = _ACTION_UNIT.get(class_name)
  if unit is None:
    return title
  return f"{title} ({unit})"


def _sample_actions(
  channels: list[ActionChannel],
  env_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
  count = len(channels)
  values = np.zeros(count, dtype=np.float64)
  limits = np.ones(count, dtype=np.float64)
  for index, channel in enumerate(channels):
    values[index], limits[index] = _scaled_command(
      channel.term, env_idx, channel.index
    )
  return values, limits


def _scaled_command(term: Any, env_idx: int, index: int) -> tuple[float, float]:
  """Physical command and the full-scale bar for one action column.

  The bar fills when the raw policy output reaches ±1. The printed number
  is that output times the term scale, in radians or rad/s. Both tumble
  actions and the side-coupled wheels print the raw action itself. Wheel
  speed is that action times the term scale, so the speed is not the policy output.
  """
  class_name = type(term).__name__
  if class_name in _TUMBLE_ACTIONS:
    return _tumble_command(term, env_idx)
  if class_name == _SIDE_COUPLED_WHEEL:
    return _raw_command(term, env_idx, index)
  raw = float(term.raw_action[env_idx, index].detach().cpu())
  scale = _scale_at(term, env_idx, index)
  if not math.isfinite(scale) or scale == 0.0:
    return raw, 1.0
  return raw * scale, abs(scale)


def _raw_command(term: Any, env_idx: int, index: int) -> tuple[float, float]:
  """Policy output. The bar is full at ±1, before any speed scale."""
  raw = float(term.raw_action[env_idx, index].detach().cpu())
  return raw, 1.0


def _tumble_command(term: Any, env_idx: int) -> tuple[float, float]:
  """Raw tumble action, with the bar full at the spin threshold.

  The number is the policy output on every step. The knee speed is a
  different signal: ``(raw - threshold) * scale`` only while the action is
  above the latch, and the coast speed while a knee is still finishing.
  """
  raw = float(term.raw_action[env_idx, 0].detach().cpu())
  threshold = float(getattr(term.cfg, "threshold", 1.0))
  if not math.isfinite(threshold) or threshold <= 0.0:
    return raw, 1.0
  return raw, threshold


def _scale_at(term: Any, env_idx: int, index: int) -> float:
  scale = term.scale
  if hasattr(scale, "detach"):
    return float(scale[env_idx, index].detach().cpu())
  return float(scale)


def _is_joint_actuator(actuator: Any) -> bool:
  return actuator.transmission_type == TransmissionType.JOINT


def _entity_motors(
  name: str,
  entity: Any,
  prefix_entity: bool,
  joint_label: Callable[[str], str] | None,
) -> list[JointMotor]:
  dof_of_joint = _scalar_dof_ids(entity)
  motors: list[JointMotor] = []
  for actuator in entity.actuators:
    if not _is_joint_actuator(actuator):
      continue
    motors.extend(
      _actuator_motors(name, actuator, dof_of_joint, prefix_entity, joint_label)
    )
  return motors


def _actuator_motors(
  entity_name: str,
  actuator: Any,
  dof_of_joint: list[int | None],
  prefix_entity: bool,
  joint_label: Callable[[str], str] | None,
) -> list[JointMotor]:
  motors: list[JointMotor] = []
  joint_ids = actuator.target_ids.tolist()
  for target_index, joint_index in enumerate(joint_ids):
    dof_index = dof_of_joint[int(joint_index)]
    if dof_index is None:
      continue
    joint_name = actuator.target_names[target_index]
    display = joint_label(joint_name) if joint_label is not None else joint_name
    label = f"{entity_name}/{display}" if prefix_entity else display
    motors.append(
      JointMotor(label, entity_name, dof_index, actuator, target_index)
    )
  return motors


def _scalar_dof_ids(entity: Any) -> list[int | None]:
  """Index into ``joint_vel`` for each non-free joint, or None if it is not 1-DoF."""
  joints = entity.spec.joints
  if joints and joints[0].type == mujoco.mjtJoint.mjJNT_FREE:
    joints = joints[1:]
  ids: list[int | None] = []
  cursor = 0
  for joint in joints:
    width = dof_width(joint.type)
    ids.append(cursor if width == 1 else None)
    cursor += width
  return ids


def _sample(
  scene: Any, motors: list[JointMotor], env_idx: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  count = len(motors)
  torques = np.zeros(count, dtype=np.float64)
  speeds = np.zeros(count, dtype=np.float64)
  torque_limits = np.full(count, math.nan, dtype=np.float64)
  speed_limits = np.full(count, math.nan, dtype=np.float64)
  for entity_name, slots in _slots_by_entity(motors).items():
    _fill_entity(
      scene[entity_name],
      motors,
      slots,
      env_idx,
      torques,
      speeds,
      torque_limits,
      speed_limits,
    )
  return torques, speeds, torque_limits, speed_limits


def _slots_by_entity(motors: list[JointMotor]) -> dict[str, list[int]]:
  grouped: dict[str, list[int]] = {}
  for index, motor in enumerate(motors):
    grouped.setdefault(motor.entity_name, []).append(index)
  return grouped


def _fill_entity(
  entity: Any,
  motors: list[JointMotor],
  slots: list[int],
  env_idx: int,
  torques: np.ndarray,
  speeds: np.ndarray,
  torque_limits: np.ndarray,
  speed_limits: np.ndarray,
) -> None:
  dof_ids = [motors[slot].dof_index for slot in slots]
  torque_row = entity.data.qfrc_actuator[env_idx, dof_ids].detach().cpu().numpy()
  speed_row = entity.data.joint_vel[env_idx, dof_ids].detach().cpu().numpy()
  for column, slot in enumerate(slots):
    motor = motors[slot]
    gear = _joint_to_actuator_gear(motor.actuator)
    joint_torque = float(torque_row[column])
    joint_speed = float(speed_row[column])
    torques[slot] = joint_torque / gear
    speeds[slot] = joint_speed * gear * _RAD_S_TO_RPM
    torque_limits[slot] = _torque_limit(motor.actuator, env_idx, motor.target_index) / gear
    speed_limits[slot] = (
      _speed_limit(motor.actuator, env_idx, motor.target_index) * gear * _RAD_S_TO_RPM
    )


def _joint_to_actuator_gear(actuator: Any) -> float:
  """Extra reduction from actuator output shaft to joint, or 1 if none."""
  gear = getattr(actuator.cfg, "joint_to_actuator_gear", 1.0)
  if not math.isfinite(gear) or gear <= 0.0:
    return 1.0
  return float(gear)


def _torque_limit(actuator: Any, env_idx: int, target_index: int) -> float:
  peak = _tensor_limit(actuator, env_idx, target_index, "saturation_effort")
  if math.isfinite(peak):
    return peak
  continuous = _tensor_limit(actuator, env_idx, target_index, "force_limit")
  if math.isfinite(continuous):
    return continuous
  return _cfg_limit(actuator, "effort_limit")


def _speed_limit(actuator: Any, env_idx: int, target_index: int) -> float:
  limit = _tensor_limit(actuator, env_idx, target_index, "velocity_limit_motor")
  if math.isfinite(limit):
    return limit
  return _cfg_limit(actuator, "velocity_limit")


def _tensor_limit(actuator: Any, env_idx: int, target_index: int, attr: str) -> float:
  values = getattr(actuator, attr, None)
  if values is None:
    return math.nan
  return _positive_finite(float(values[env_idx, target_index]))


def _cfg_limit(actuator: Any, attr: str) -> float:
  value = getattr(actuator.cfg, attr, None)
  if value is None:
    return math.nan
  return _positive_finite(float(value))


def _positive_finite(value: float) -> float:
  if math.isfinite(value) and value > 0.0:
    return value
  return math.nan


def _waiting_markup() -> str:
  return '<div style="padding:0.5em;color:#999;font-size:0.85em;">Waiting for data…</div>'


def _bars_markup(
  labels: list[str],
  values: np.ndarray,
  fractions: np.ndarray,
  label_width: int = _LABEL_WIDTH_PX,
) -> str:
  rows = [
    _bar_row(label, float(value), float(fraction), label_width)
    for label, value, fraction in zip(labels, values, fractions, strict=True)
  ]
  return (
    '<div style="padding:0.3em 0.5em;font-family:monospace;">' + "".join(rows) + "</div>"
  )


def _bar_row(label: str, value: float, fraction: float, label_width: int) -> str:
  pct = fraction * 100.0
  color = "#4caf50" if value >= 0.0 else "#f44336"
  text_color = "#fff" if pct > 25.0 else "#ccc"
  safe_label = html.escape(label, quote=True)
  return (
    '<div style="display:flex;align-items:center;margin:2px 0;">'
    f'<span style="min-width:{label_width}px;font-size:0.78em;text-align:right;'
    "padding-right:6px;color:#ddd;white-space:nowrap;overflow:hidden;"
    f'text-overflow:ellipsis;" title="{safe_label}">{safe_label}</span>'
    '<div style="flex:1;background:#333;border-radius:3px;'
    f'height:{_BAR_HEIGHT_PX}px;position:relative;overflow:hidden;">'
    f'<div style="width:{pct:.1f}%;height:100%;background:{color};'
    'border-radius:3px;"></div>'
    f'<span style="position:absolute;right:4px;top:0;line-height:{_BAR_HEIGHT_PX}px;'
    f'font-size:0.72em;color:{text_color};">{_format_value(value)}</span>'
    "</div></div>"
  )


def _format_value(value: float) -> str:
  if not math.isfinite(value):
    return "—"
  if abs(value) < 1e-3 and value != 0.0:
    return f"{value:.2e}"
  return f"{value:.3f}"
