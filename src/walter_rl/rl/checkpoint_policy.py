"""Load an rsl-rl checkpoint for the mjlab viewer."""

from __future__ import annotations

import torch
from tensordict import TensorDict

from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions.actions import JointPositionAction, JointVelocityAction

from walter_rl.tasks.velocity.mdp.knee_actions import (
  AbsoluteKneeSinAction,
  KneeTumbleAction,
)
from walter_rl.tasks.velocity.mdp.waist_action import WaistPositionAction
from walter_rl.tasks.velocity.mdp.wheel_lock import SideCoupledWheelVelocityAction


class CheckpointPolicy:
  """Viewer policy that runs a trained actor on the env's observation groups.

  The privileged teacher reads ``proprio`` and ``privileged``.
  """

  def __init__(self, model: torch.nn.Module, env: ManagerBasedRlEnv | None = None) -> None:
    self._model = model
    self._env = env

  def reset(self) -> None:
    """No recurrent state to clear."""

  def control_errors(self, env_idx: int) -> tuple[tuple[str, float, float], ...]:
    """Mean command of each action-term type for the Viser motors overlay.

    Columns follow the action manager. A tumble term is its own row, and a
    knee-velocity plant does not borrow the wheel slice.
    """
    action = _policy_action(self._env)
    manager = _action_manager(self._env)
    if action is None or manager is None:
      return ()
    row = action[env_idx]
    found: list[tuple[str, float, float]] = []
    cursor = 0
    for name in manager.active_terms:
      term = manager.get_term(name)
      width = int(term.action_dim)
      label = _term_error_label(term)
      if label is not None and cursor + width <= row.shape[-1]:
        mean = float(row[cursor:cursor + width].mean().detach().cpu())
        found.append((label, mean, 1.0))
      cursor += width
    return tuple(found)

  def __call__(self, obs: dict | TensorDict) -> torch.Tensor:
    """Return the deterministic action for the current observations."""
    return self._model(_as_tensordict(obs))


def _term_error_label(term: object) -> str | None:
  """Row name for one action term, or None when this overlay does not summarize it."""
  if isinstance(term, SideCoupledWheelVelocityAction):
    return "mean wheel"
  if isinstance(term, KneeTumbleAction):
    return "mean tumble"
  if isinstance(term, AbsoluteKneeSinAction):
    return "mean knee"
  if isinstance(term, JointVelocityAction):
    return "mean knee"
  if isinstance(term, WaistPositionAction):
    return "mean waist"
  if isinstance(term, JointPositionAction):
    return "mean hip"
  return None


def _action_manager(env: ManagerBasedRlEnv | None):
  """The live action manager, when this policy is attached to an environment."""
  if env is None:
    return None
  return getattr(env.unwrapped, "action_manager", None)


def _policy_action(env: ManagerBasedRlEnv | None) -> torch.Tensor | None:
  """Stored policy action, or the plant action when the env has no policy buffer."""
  if env is None:
    return None
  action = getattr(env.unwrapped, "policy_action", None)
  if isinstance(action, torch.Tensor):
    return action
  manager = getattr(env.unwrapped, "action_manager", None)
  plant = getattr(manager, "action", None)
  if isinstance(plant, torch.Tensor):
    return plant
  return None


def _as_tensordict(obs: dict | TensorDict) -> TensorDict:
  """Wrap a plain observation dict. Group names stay as the env named them."""
  if isinstance(obs, TensorDict):
    return obs
  return TensorDict(obs, batch_size=_observation_batch(obs))


def _observation_batch(obs: dict) -> list[int]:
  """Leading dimension shared by the observation tensors."""
  for value in obs.values():
    if isinstance(value, torch.Tensor) and value.ndim >= 1:
      return [int(value.shape[0])]
  raise KeyError("The observation dict has no batched tensor.")
