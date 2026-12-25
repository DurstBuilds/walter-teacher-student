"""Slider policy that stands in for the actor during motor checks.

The viewer folder is separate from the Twist command. Each slider is one
raw action in action-manager order, and every environment receives that
same vector.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import torch
import viser

from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions.actions import JointPositionAction, JointVelocityAction

from walter_rl.tasks.velocity.mdp.knee_actions import (
  AbsoluteKneeSinAction,
  EqualKneeTumbleAction,
  KneeTumbleAction,
)
from walter_rl.tasks.velocity.mdp.waist_action import WaistPositionAction
from walter_rl.tasks.velocity.mdp.wheel_lock import SideCoupledWheelVelocityAction
from walter_rl.viewer import WalterViserPlayViewer
from walter_rl.viewer.motor_labels import motor_display_label

_RAW_SPAN = 2.0
_SLIDER_STEP = 0.01
_TUMBLE_HEADROOM = 2.0
_UNIT_MARKS = ((-1.0, "-1"), (0.0, "0"), (1.0, "+1"))
_WHEEL_LABELS = ("Left wheels", "Right wheels")
_ACTION_NOTE = (
  "These sliders are the raw action vector, in policy order. "
  "They are separate from Twist. Twist only changes the velocity command "
  "and does not move the motors. Zero holds the default pose and stops the wheels."
)


@dataclass(frozen=True)
class ActionChannel:
  """One raw policy output and the slider that edits it."""

  label: str
  group: str
  hint: str
  minimum: float
  maximum: float
  initial: float
  marks: tuple[tuple[float, str], ...] = ()


class ManualActionPolicy:
  """Repeat the slider vector as the action for every environment."""

  def __init__(
    self,
    num_envs: int,
    device: torch.device | str,
    channels: tuple[ActionChannel, ...],
  ) -> None:
    self._num_envs = num_envs
    self._device = device
    self.channels = channels
    self._values = [channel.initial for channel in channels]
    self._lock = threading.Lock()

  def set_channel(self, index: int, value: float) -> None:
    """Store one raw action. The next step sends it unchanged."""
    with self._lock:
      self._values[index] = float(value)

  def __call__(self, obs: object) -> torch.Tensor:
    """Return the current slider vector, one copy per environment."""
    del obs
    with self._lock:
      values = list(self._values)
    row = torch.tensor(values, dtype=torch.float32, device=self._device)
    return row.repeat(self._num_envs, 1)


class ManualActionViewer(WalterViserPlayViewer):
  """Play viewer with one slider per raw policy action."""

  def setup(self) -> None:
    """Build the usual controls, then the action sliders."""
    super().setup()
    if not isinstance(self.policy, ManualActionPolicy):
      raise TypeError("Manual action playback needs a ManualActionPolicy.")
    install_action_sliders(self._server, self.policy)


def manual_action_policy(env: ManagerBasedRlEnv) -> ManualActionPolicy:
  """Build a slider policy whose width matches this environment."""
  channels = _channels(env)
  width = int(env.action_manager.total_action_dim)
  if len(channels) != width:
    raise RuntimeError(f"Sliders cover {len(channels)} actions; the plant has {width}.")
  return ManualActionPolicy(int(env.num_envs), env.device, channels)


def install_action_sliders(server: viser.ViserServer, policy: ManualActionPolicy) -> None:
  """Dock an Actions panel on the left. Twist stays in the main Controls tab."""
  panel = server.gui.add_panel()
  with panel.add_tab("Actions", viser.Icon.ADJUSTMENTS):
    sliders = _slider_column(server, policy)
    _add_zero(server, policy, sliders)
    server.gui.add_markdown(_ACTION_NOTE)
  panel.dock_left()
  panel.set_width(340)


def _slider_column(server: viser.ViserServer, policy: ManualActionPolicy) -> list:
  """One slider per raw action, with a heading for each group."""
  sliders = []
  seen: set[str] = set()
  for index, channel in enumerate(policy.channels):
    if channel.group not in seen:
      server.gui.add_markdown(f"**{channel.group}**")
      seen.add(channel.group)
    sliders.append(_add_slider(server, policy, index, channel))
  return sliders


def _channels(env: ManagerBasedRlEnv) -> tuple[ActionChannel, ...]:
  """One channel per raw action, in the order the policy would write them."""
  manager = env.action_manager
  found: list[ActionChannel] = []
  for name in manager.active_terms:
    found.extend(_term_channels(manager.get_term(name)))
  if not found:
    raise RuntimeError("The robot has no actions to drive.")
  return tuple(found)


def _term_channels(term: object) -> list[ActionChannel]:
  """Sliders for one action term."""
  if isinstance(term, EqualKneeTumbleAction):
    return [_equal_tumble_channel(term)]
  if isinstance(term, KneeTumbleAction):
    return [_tumble_channel(term)]
  if isinstance(term, SideCoupledWheelVelocityAction):
    return _wheel_channels(term)
  if isinstance(term, AbsoluteKneeSinAction):
    return _named_channels(term, "Knees", _knee_channel)
  if isinstance(term, WaistPositionAction):
    return [_waist_channel(term)]
  if isinstance(term, JointVelocityAction):
    return _named_channels(term, "Knees", _knee_velocity_channel)
  if isinstance(term, JointPositionAction):
    return _named_channels(term, "Hips", _hip_channel)
  return _named_channels(term, "Actions", _generic_channel)


def _named_channels(term, group: str, build) -> list[ActionChannel]:
  """Label each column from the joint it commands."""
  names = list(getattr(term, "target_names", []) or [])
  channels = []
  for index in range(int(term.action_dim)):
    raw = names[index] if index < len(names) else str(index)
    channels.append(build(term, motor_display_label(raw), group))
  return channels


def _hip_channel(term, label: str, group: str) -> ActionChannel:
  """Hip position. ±1 is one action scale from the default pose."""
  degrees = math.degrees(_scalar_scale(term))
  return ActionChannel(
    label=label,
    group=group,
    hint=_hip_hint(degrees, _hips_command_both_ways(term)),
    minimum=-_RAW_SPAN,
    maximum=_RAW_SPAN,
    initial=0.0,
    marks=_UNIT_MARKS,
  )


def _hip_hint(degrees: float, both_ways: bool) -> str:
  """Slider copy for one hip position channel."""
  span = f"Raw output. ±1 is ±{degrees:.0f} deg from the default pose. "
  if both_ways:
    return span + "Each hip commands both sides of straight down, out to the joint stop."
  return span + "Front hips clip to ≤0; rear hips clip to ≥0."


def _hips_command_both_ways(term) -> bool:
  """True when every hip clip spans both sides of straight down."""
  clip = getattr(term.cfg, "clip", None)
  if not isinstance(clip, dict) or not clip:
    return False
  for bounds in clip.values():
    low, high = bounds
    if not (low < 0.0 < high):
      return False
  return True


def _knee_channel(_term, label: str, group: str) -> ActionChannel:
  """Knee sine. The action term clips this to 0–1."""
  return ActionChannel(
    label=label,
    group=group,
    hint=(
      "Clipped to 0–1. 0 holds the wheels level and 1 lifts whichever wheel is currently forward. "
      "After a half-turn tumble the shin turns the other way so that same command still lifts the front wheel. "
      "Front-left and back-right joint axes are reversed, so the first-half lift is a positive joint angle."
    ),
    minimum=0.0,
    maximum=1.0,
    initial=0.0,
    marks=((0.0, "0"), (1.0, "1")),
  )


def _knee_velocity_channel(term, label: str, group: str) -> ActionChannel:
  """Knee angular velocity. ±1 is one action scale, in rad/s, joint frame."""
  scale = _scalar_scale(term)
  return ActionChannel(
    label=label,
    group=group,
    hint=f"Raw output. ±1 commands ±{scale:g} rad/s in the joint frame.",
    minimum=-_RAW_SPAN,
    maximum=_RAW_SPAN,
    initial=0.0,
    marks=_UNIT_MARKS,
  )


def _waist_channel(term) -> ActionChannel:
  """Waist twist. 0 is aligned and ±1 is ±45°."""
  degrees = math.degrees(_scalar_scale(term))
  return ActionChannel(
    label="Waist",
    group="Waist",
    hint=(
      f"Raw output. 0 keeps the front body in line with the rear. "
      f"±1 twists it ±{degrees:.0f} deg."
    ),
    minimum=-1.0,
    maximum=1.0,
    initial=0.0,
    marks=_UNIT_MARKS,
  )


def _generic_channel(_term, label: str, group: str) -> ActionChannel:
  """Fallback for an action term this viewer does not name specially."""
  return ActionChannel(
    label=label,
    group=group,
    hint="Raw policy output.",
    minimum=-_RAW_SPAN,
    maximum=_RAW_SPAN,
    initial=0.0,
    marks=_UNIT_MARKS,
  )


def _tumble_channel(term: KneeTumbleAction) -> ActionChannel:
  """Shared knee speed. Below the threshold the knees coast to horizontal."""
  threshold = float(term.cfg.threshold)
  coast = float(term.cfg.coast_speed)
  settle = float(term.cfg.settle_tolerance)
  scale = _scalar_scale(term)
  return ActionChannel(
    label="Knee tumble",
    group="Tumble",
    hint=(
      f"Above {threshold:g}, every knee spins at (value - {threshold:g}) × {scale:g} rad/s "
      f"and the sine pose is ignored. Below {threshold:g}, each knee keeps turning "
      f"forward at {coast:g} rad/s while its shin is more than {settle:g} rad short of "
      f"the commanded angle. Within that window, past the command, or within {settle:g} rad "
      "of the command plus 180°, the sine pose locks."
    ),
    minimum=0.0,
    maximum=threshold + _TUMBLE_HEADROOM,
    initial=0.0,
    marks=((threshold, f"{threshold:g}"),),
  )


def _equal_tumble_channel(term: EqualKneeTumbleAction) -> ActionChannel:
  """Shared shin angle. The position servo keeps the four knees together."""
  threshold = float(term.cfg.threshold)
  scale = _scalar_scale(term)
  return ActionChannel(
    label="Knee tumble",
    group="Tumble",
    hint=(
      f"Above {threshold:g}, one shared shin angle advances at "
      f"(value - {threshold:g}) × {scale:g} rad/s and the position servo holds "
      "every knee on it. Below the threshold, each knee coasts into its sine pose "
      "the same way as the 11-D controller."
    ),
    minimum=0.0,
    maximum=threshold + _TUMBLE_HEADROOM,
    initial=0.0,
    marks=((threshold, f"{threshold:g}"),),
  )


def _wheel_channels(term: SideCoupledWheelVelocityAction) -> list[ActionChannel]:
  """One slider per side. The term copies it onto that side's axles."""
  scale = _scalar_scale(term)
  hint = f"Raw output. ±1 commands ±{scale:g} rad/s on this side."
  count = int(term.action_dim)
  return [
    ActionChannel(
      label=_WHEEL_LABELS[index] if count == 2 else f"Wheel {index + 1}",
      group="Wheels",
      hint=hint,
      minimum=-_RAW_SPAN,
      maximum=_RAW_SPAN,
      initial=0.0,
      marks=_UNIT_MARKS,
    )
    for index in range(count)
  ]


def _scalar_scale(term, index: int = 0) -> float:
  """Action scale for one column. A shared float applies to every column."""
  scale = term.scale
  if isinstance(scale, torch.Tensor):
    return float(scale.reshape(-1)[index].detach().cpu())
  return float(scale)


def _add_slider(server, policy: ManualActionPolicy, index: int, channel: ActionChannel):
  """One slider that writes its value into the policy."""
  kwargs = {
    "min": channel.minimum,
    "max": channel.maximum,
    "step": _SLIDER_STEP,
    "initial_value": channel.initial,
    "hint": channel.hint,
  }
  if channel.marks:
    kwargs["marks"] = channel.marks
  slider = server.gui.add_slider(channel.label, **kwargs)

  @slider.on_update
  def _(_event, _index: int = index, _slider=slider) -> None:
    policy.set_channel(_index, float(_slider.value))

  return slider


def _add_zero(server, policy: ManualActionPolicy, sliders: list) -> None:
  """Return every slider to the pose the robot spawned in."""
  button = server.gui.add_button("Zero", icon=viser.Icon.SQUARE_X)

  @button.on_click
  def _(_) -> None:
    for index, channel in enumerate(policy.channels):
      policy.set_channel(index, channel.initial)
      sliders[index].value = channel.initial
