"""Two wheel commands, one per side.

The policy outputs ``[left, right]``. Each value is copied onto the four
axles on that side.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions.actions import BaseAction, JointVelocityActionCfg

LEFT_WHEEL_ACTUATORS = (r"[fb]l_axle[12]",)
RIGHT_WHEEL_ACTUATORS = (r"[fb]r_axle[12]",)
_SIDE_COUNT = 2


@dataclass(kw_only=True)
class SideCoupledWheelVelocityActionCfg(JointVelocityActionCfg):
  """One velocity command for the left axles and one for the right axles."""

  left_actuator_names: tuple[str, ...] = LEFT_WHEEL_ACTUATORS
  right_actuator_names: tuple[str, ...] = RIGHT_WHEEL_ACTUATORS

  def build(self, env: ManagerBasedRlEnv) -> SideCoupledWheelVelocityAction:
    return SideCoupledWheelVelocityAction(self, env)


class SideCoupledWheelVelocityAction(BaseAction):
  """Broadcast two side commands onto the eight wheel axles."""

  cfg: SideCoupledWheelVelocityActionCfg

  def __init__(self, cfg: SideCoupledWheelVelocityActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    self._action_dim = _SIDE_COUNT
    self._raw_actions = torch.zeros(self.num_envs, self._action_dim, device=self.device)
    self._processed_actions = torch.zeros_like(self._raw_actions)
    self._scale = float(cfg.scale) if isinstance(cfg.scale, (float, int)) else 1.0
    if cfg.use_default_offset:
      raise ValueError("Side wheel velocity does not use a default offset.")
    self._offset = float(cfg.offset) if isinstance(cfg.offset, (float, int)) else 0.0

    left_ids, left_names = self._entity.find_joints_by_actuator_names(
      cfg.left_actuator_names
    )
    right_ids, right_names = self._entity.find_joints_by_actuator_names(
      cfg.right_actuator_names
    )
    if len(left_ids) != 4 or len(right_ids) != 4:
      raise ValueError(
        f"Expected 4 left and 4 right axles, found {left_names} and {right_names}."
      )
    self._target_names = [*left_names, *right_names]
    self._left_ids = torch.tensor(left_ids, device=self.device, dtype=torch.long)
    self._right_ids = torch.tensor(right_ids, device=self.device, dtype=torch.long)

  def apply_actions(self) -> None:
    left = self._processed_actions[:, 0:1].expand(-1, self._left_ids.numel())
    right = self._processed_actions[:, 1:2].expand(-1, self._right_ids.numel())
    self._entity.set_joint_velocity_target(left, joint_ids=self._left_ids)
    self._entity.set_joint_velocity_target(right, joint_ids=self._right_ids)