"""Waist position command for the 12-D teacher.

Raw 0 holds the front body in line with the rear body. Raw ±1 maps to
±π/4 rad about the waist axis. The action term clips the target to that
range, so a larger sample does not ask for a bigger twist.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg


class WaistPositionActionCfg(JointPositionActionCfg):
  """One waist position. Scale is π/4 rad per unit action."""

  def build(self, env: ManagerBasedRlEnv) -> WaistPositionAction:
    return WaistPositionAction(self, env)


class WaistPositionAction(JointPositionAction):
  """Hold the waist at ``action * π/4`` radians."""
