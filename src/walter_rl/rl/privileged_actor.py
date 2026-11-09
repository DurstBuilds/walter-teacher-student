"""Privileged teacher actor for rsl-rl PPO.

Proprioception and the privileged group are normalized separately. An ELU
encoder compresses the privileged vector to a latent that is concatenated
with normalized proprioception and passed to the policy MLP. The latent is
not normalized again. Encoder weights are submodules, so they are included
in ``parameters()`` and trained by the actor optimizer.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.modules import EmpiricalNormalization, HiddenState, MLP
from rsl_rl.modules.distribution import Distribution
from rsl_rl.utils import resolve_callable, unpad_trajectories

_ENCODER_ACTIVATION = "elu"


class PrivilegedTeacherModel(nn.Module):
  """Gaussian policy with a privileged encoder in front of the MLP head.

  Constructed the same way rsl-rl ``PPO.construct_algorithm`` builds an
  ``MLPModel``: ``obs``, ``obs_groups``, the obs set name, the action
  dimension, then the actor config with ``class_name`` already removed.
  """

  is_recurrent: bool = False

  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
    activation: str = "elu",
    obs_normalization: bool = True,
    distribution_cfg: dict | None = None,
    latent_dim: int = 32,
    encoder_hidden_dims: tuple[int, ...] | list[int] = (256, 128),
    proprio_group: str = "proprio",
    privileged_group: str = "privileged",
  ) -> None:
    """Build the encoder, the policy head, and the action distribution.

    Args:
      obs: Sample observation dict. Ranks and widths are read from it.
      obs_groups: Maps an obs set such as ``"actor"`` to group names.
      obs_set: Which entry of ``obs_groups`` this model consumes.
      output_dim: Action dimension.
      hidden_dims: Policy MLP widths. The encoder does not use these.
      activation: Policy-head activation. The encoder stays ELU.
      obs_normalization: Fit a separate running normalizer per group.
      distribution_cfg: rsl-rl distribution config, including ``class_name``.
      latent_dim: Encoder output width. This vector is not normalized.
      encoder_hidden_dims: Encoder MLP widths.
      proprio_group: Observation group fed to the policy head.
      privileged_group: Observation group fed to the encoder.
    """
    super().__init__()
    self.obs_groups = list(obs_groups[obs_set])
    self.proprio_group = proprio_group
    self.privileged_group = privileged_group
    self.obs_normalization = obs_normalization
    self.latent_dim = latent_dim
    self.proprio_dim = _group_dim(obs, self.obs_groups, proprio_group)
    self.privileged_dim = _group_dim(obs, self.obs_groups, privileged_group)

    if obs_normalization:
      self.proprio_normalizer: nn.Module = EmpiricalNormalization(self.proprio_dim)
      self.privileged_normalizer: nn.Module = EmpiricalNormalization(self.privileged_dim)
    else:
      self.proprio_normalizer = nn.Identity()
      self.privileged_normalizer = nn.Identity()

    mlp_output_dim = output_dim
    self.distribution: Distribution | None = None
    if distribution_cfg is not None:
      # Copy so constructing the actor does not strip class_name from the
      # runner config. PPO may build the algorithm more than once.
      dist_cfg = dict(distribution_cfg)
      dist_class = resolve_callable(dist_cfg.pop("class_name"))
      self.distribution = dist_class(output_dim, **dist_cfg)
      mlp_output_dim = self.distribution.input_dim

    # Encoder width and ELU are fixed by the privileged-teacher plan.
    # ``activation`` applies to the policy head only.
    self.encoder = MLP(
      self.privileged_dim,
      latent_dim,
      encoder_hidden_dims,
      activation=_ENCODER_ACTIVATION,
    )
    self.mlp = MLP(
      self.proprio_dim + latent_dim,
      mlp_output_dim,
      hidden_dims,
      activation,
    )
    if self.distribution is not None:
      self.distribution.init_mlp_weights(self.mlp)

  def forward(
    self,
    obs: TensorDict,
    masks: torch.Tensor | None = None,
    hidden_state: HiddenState = None,
    stochastic_output: bool = False,
  ) -> torch.Tensor:
    """Return the mean, or a sample when ``stochastic_output`` is set.

    ``hidden_state`` is accepted so the PPO call matches ``MLPModel``. This
    model is not recurrent, so the argument is unused.
    """
    del hidden_state
    if masks is not None and not self.is_recurrent:
      obs = unpad_trajectories(obs, masks)
    mlp_output = self.mlp(self._policy_input(obs))
    if self.distribution is None:
      return mlp_output
    if stochastic_output:
      self.distribution.update(mlp_output)
      return self.distribution.sample()
    return self.distribution.deterministic_output(mlp_output)

  def reset(
    self,
    dones: torch.Tensor | None = None,
    hidden_state: HiddenState = None,
  ) -> None:
    """No recurrent state to clear."""
    del dones, hidden_state

  def get_hidden_state(self) -> HiddenState:
    """No recurrent state."""
    return None

  def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
    """No recurrent state to detach."""
    del dones

  @property
  def output_mean(self) -> torch.Tensor:
    """Mean of the distribution from the latest stochastic forward."""
    return self.distribution.mean

  @property
  def output_std(self) -> torch.Tensor:
    """Standard deviation of that distribution."""
    return self.distribution.std

  @property
  def output_entropy(self) -> torch.Tensor:
    """Entropy of that distribution, summed over actions."""
    return self.distribution.entropy

  @property
  def output_distribution_params(self) -> tuple[torch.Tensor, ...]:
    """Parameters PPO stores for the KL computation."""
    return self.distribution.params

  def get_output_log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
    """Log-probability of ``outputs`` under the latest distribution."""
    return self.distribution.log_prob(outputs)

  def get_kl_divergence(
    self,
    old_params: tuple[torch.Tensor, ...],
    new_params: tuple[torch.Tensor, ...],
  ) -> torch.Tensor:
    """KL between two stored parameterizations of the action distribution."""
    return self.distribution.kl_divergence(old_params, new_params)

  def update_normalization(self, obs: TensorDict) -> None:
    """Update each group's running mean and variance. The latent is not fit."""
    if not self.obs_normalization:
      return
    self.proprio_normalizer.update(obs[self.proprio_group])
    self.privileged_normalizer.update(obs[self.privileged_group])

  def _policy_input(self, obs: TensorDict) -> torch.Tensor:
    """Normalized proprioception concatenated with the unnormalized latent."""
    proprio = self.proprio_normalizer(obs[self.proprio_group])
    privileged = self.privileged_normalizer(obs[self.privileged_group])
    latent = self.encoder(privileged)
    return torch.cat((proprio, latent), dim=-1)


def _group_dim(obs: TensorDict, active_groups: list[str], group: str) -> int:
  """Width of one rank-2 observation group selected for this actor."""
  if group not in active_groups:
    raise ValueError(
      f"PrivilegedTeacherModel groups are {active_groups}, which does not include {group!r}."
    )
  values = obs[group]
  if values.ndim != 2:
    raise ValueError(
      f"PrivilegedTeacherModel expects rank-2 observations, got {tuple(values.shape)} for {group!r}."
    )
  return int(values.shape[-1])
