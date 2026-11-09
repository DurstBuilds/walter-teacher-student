"""Load an rsl-rl checkpoint for the mjlab viewer."""

from __future__ import annotations

import torch
from tensordict import TensorDict

from mjlab.envs import ManagerBasedRlEnv

from walter_rl.rl.ppo import STATE_MACHINE_ACTOR_HIDDEN, STATE_MACHINE_CRITIC_HIDDEN
from walter_rl.rl.state_machine_env import _MAX_TANK_HIP_DEG
from walter_rl.rl.teacher_env import POLICY_ACTION_DIM

_PLANT_ACTION_DIM = 16
_HIP_ACTION_DIM = 4
_KNEE_ACTION_DIM = 4


class CheckpointPolicy:
  """Viewer policy that runs a trained actor on the env's observation groups.

  State-machine and 17-D teacher checkpoints read ``actor``. The privileged
  teacher reads ``proprio`` and ``privileged``. ``actor_hidden`` and
  ``critic_hidden`` are the widths a state-machine checkpoint was trained with.
  """

  actor_hidden = STATE_MACHINE_ACTOR_HIDDEN
  critic_hidden = STATE_MACHINE_CRITIC_HIDDEN

  def __init__(
    self,
    model: torch.nn.Module,
    env: ManagerBasedRlEnv | None = None,
  ) -> None:
    self._model = model
    self._env = env

  def reset(self) -> None:
    """No recurrent state to clear."""

  def control_errors(self, env_idx: int) -> tuple[tuple[str, float, float], ...]:
    """Policy outputs for the Viser motors overlay."""
    action = _policy_action(self._env)
    if action is not None and action.shape[-1] == POLICY_ACTION_DIM:
      return _teacher_control_errors(self._env, env_idx, action)
    if action is not None and action.shape[-1] == _PLANT_ACTION_DIM:
      return _plant_control_errors(env_idx, action)
    return (
      ("tumble decision", _tumble_decision(self._env, env_idx), 1.0),
      ("tank hip (deg)", _tank_hip_deg(self._env, env_idx), _MAX_TANK_HIP_DEG),
    )

  def __call__(self, obs: dict | TensorDict) -> torch.Tensor:
    """Return the deterministic action for the current observations."""
    return self._model(_as_tensordict(obs))


def _tumble_decision(env: ManagerBasedRlEnv | None, env_idx: int) -> float:
  """Stored tumble toggle for one environment, or 0 when the env has none."""
  action = _policy_action(env)
  if action is None:
    return 0.0
  return float(action[env_idx, 0].detach().cpu())


def _tank_hip_deg(env: ManagerBasedRlEnv | None, env_idx: int) -> float:
  """Applied tank hip offset in degrees, or 0 when the env has none."""
  action = _policy_action(env)
  if action is None or action.shape[-1] < 2:
    return 0.0
  return float(action[env_idx, 1].detach().cpu()) * _MAX_TANK_HIP_DEG


def _teacher_control_errors(
  env: ManagerBasedRlEnv | None,
  env_idx: int,
  action: torch.Tensor,
) -> tuple[tuple[str, float, float], ...]:
  """Drive state and whether knee spin mode is active."""
  drive = float(action[env_idx, 12].detach().cpu())
  applied = getattr(env.unwrapped if env is not None else None, "_tumble_applied", None)
  spin = 0.0
  if isinstance(applied, torch.Tensor):
    spin = float(applied[env_idx].detach().cpu())
  return (
    ("drive state", drive, 1.0),
    ("knee spin mode", spin, 1.0),
  )


def _plant_control_errors(
  env_idx: int,
  action: torch.Tensor,
) -> tuple[tuple[str, float, float], ...]:
  """Mean hip target, mean knee increment, and mean wheel command.

  The 16-D plant action is hips, then knees, then wheels.
  """
  hip_end = _HIP_ACTION_DIM
  knee_end = hip_end + _KNEE_ACTION_DIM
  row = action[env_idx]
  return (
    ("mean hip", float(row[:hip_end].mean().detach().cpu()), 1.0),
    ("mean knee increment", float(row[hip_end:knee_end].mean().detach().cpu()), 1.0),
    ("mean wheel", float(row[knee_end:].mean().detach().cpu()), 1.0),
  )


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
