"""Load an rsl-rl checkpoint for the mjlab viewer."""

from __future__ import annotations

import torch
from tensordict import TensorDict

from mjlab.envs import ManagerBasedRlEnv

_HIP_ACTION_DIM = 4
_KNEE_ACTION_DIM = 4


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
    """Mean hip, knee, and wheel commands for the Viser motors overlay."""
    action = _policy_action(self._env)
    if action is None:
      return ()
    hip_end = _HIP_ACTION_DIM
    knee_end = hip_end + _KNEE_ACTION_DIM
    row = action[env_idx]
    return (
      ("mean hip", float(row[:hip_end].mean().detach().cpu()), 1.0),
      ("mean knee", float(row[hip_end:knee_end].mean().detach().cpu()), 1.0),
      ("mean wheel", float(row[knee_end:].mean().detach().cpu()), 1.0),
    )

  def __call__(self, obs: dict | TensorDict) -> torch.Tensor:
    """Return the deterministic action for the current observations."""
    return self._model(_as_tensordict(obs))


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
