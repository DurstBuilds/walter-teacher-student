"""Wheel velocity action that can hold a zero target on selected envs.

``env.wheels_locked`` is a bool tensor of shape ``(num_envs,)``. Locked rows
send a zero velocity target. The raw policy action is left unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions.actions import JointVelocityAction, JointVelocityActionCfg


@dataclass(kw_only=True)
class LockableWheelVelocityActionCfg(JointVelocityActionCfg):
  """Wheel velocity command with a per-env brake mask."""

  def build(self, env: ManagerBasedRlEnv) -> LockableWheelVelocityAction:
    return LockableWheelVelocityAction(self, env)


class LockableWheelVelocityAction(JointVelocityAction):
  """Apply the wheel velocity target, or zero when that env is locked."""

  def apply_actions(self) -> None:
    locked = getattr(self._env, "wheels_locked", None)
    if not isinstance(locked, torch.Tensor):
      super().apply_actions()
      return
    held = self._processed_actions
    stopped = torch.zeros_like(held)
    self._processed_actions = torch.where(locked.unsqueeze(-1), stopped, held)
    super().apply_actions()
    self._processed_actions = held
