"""Per-action Gaussian standard deviations for the privileged teacher.

Each action has its own initial std and a floor. A converged channel cannot
pull the shared adaptive learning rate down, because the policy loss and the
KL both read the clamped std. The Hyperparams tab sets both, and the selected
action space expands them onto the channels that exist.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
from rsl_rl.modules.distribution import GaussianDistribution
from torch.distributions import Normal

from walter_rl.tasks.velocity.config.walter_fs.action_spaces import expand_action_std

# Qualified name rsl-rl resolves for distribution_cfg["class_name"].
PER_ACTION_GAUSSIAN = "walter_rl.rl.action_noise:PerActionGaussianDistribution"

# Initial stds. Tumble is 0.5 so N(0, 0.5) clears the threshold of 1 about
# as often as a standard normal cleared 2.
INIT_STD_HIP = 0.3
INIT_STD_KNEE = 0.4
INIT_STD_TUMBLE = 0.5
INIT_STD_WAIST = 0.3
INIT_STD_WHEEL = 0.25

# Floors. The Hyperparams tab indents each one under its initial std.
STD_FLOOR_HIP = 0.05
STD_FLOOR_KNEE = 0.05
STD_FLOOR_TUMBLE = 0.15
STD_FLOOR_WAIST = 0.05
STD_FLOOR_WHEEL = 0.05

_STD_FLOOR_MIN = 1e-6


class PerActionGaussianDistribution(GaussianDistribution):
  """Diagonal Gaussian whose std floor can differ per action.

  ``init_std`` is a float or one value per action. The learnable parameter
  stays named ``std_param`` so a checkpoint from the stock Gaussian still
  loads. The floor is a non-persistent buffer: resume keeps the learned std
  and does not look for a floor in the file.
  """

  def __init__(
    self,
    output_dim: int,
    init_std: float | Sequence[float] | torch.Tensor = 1.0,
    std_min: float | Sequence[float] | torch.Tensor = _STD_FLOOR_MIN,
    std_range: tuple[float, float] = (1e-6, 1e6),
    std_type: str = "scalar",
    learn_std: bool = True,
  ) -> None:
    """Build the distribution and replace the scalar std with the vector.

    Args:
      output_dim: Action dimension.
      init_std: Initial standard deviation, scalar or length ``output_dim``.
      std_min: Per-action floor, scalar or length ``output_dim``.
      std_range: Shared ``(min, max)`` passed to the parent. The per-action
        floor replaces the lower end inside ``update``.
      std_type: ``"scalar"`` or ``"log"``, as in the parent class.
      learn_std: When false, the std parameter does not take a gradient.
    """
    initial = _std_vector(init_std, output_dim, "init_std")
    floors = _std_vector(std_min, output_dim, "std_min").clamp(min=_STD_FLOOR_MIN)
    # The parent does `init_std * torch.ones(output_dim)`, which rejects a list.
    super().__init__(
      output_dim,
      init_std=float(initial[0].item()),
      std_range=std_range,
      std_type=std_type,
      learn_std=learn_std,
    )
    if std_type == "scalar":
      self.std_param = nn.Parameter(initial.clone(), requires_grad=learn_std)
    elif std_type == "log":
      self.log_std_param = nn.Parameter(
        initial.clamp(min=_STD_FLOOR_MIN).log(),
        requires_grad=learn_std,
      )
    self.register_buffer("std_floor", floors, persistent=False)

  def update(self, mlp_output: torch.Tensor) -> None:
    """Rebuild the Normal after holding each std at its own floor."""
    if self.std_type == "scalar":
      std = self.std_param
    else:
      std = self.log_std_param.exp()
    std = torch.maximum(std, self.std_floor).clamp(max=self.std_range[1])
    self._distribution = Normal(mlp_output, std)


def distribution_stds(
  space_id: str,
  hip: float,
  knee: float,
  tumble: float,
  waist: float,
  wheel: float,
  *,
  floor_hip: float = STD_FLOOR_HIP,
  floor_knee: float = STD_FLOOR_KNEE,
  floor_tumble: float = STD_FLOOR_TUMBLE,
  floor_waist: float = STD_FLOOR_WAIST,
  floor_wheel: float = STD_FLOOR_WHEEL,
) -> tuple[list[float], list[float]]:
  """Initial std and floors for one action scheme.

  A scheme with no tumble or waist channel drops that entry, so the unused
  initial value and floor are ignored. Omitted floors stay at the code defaults.
  """
  initial = expand_action_std(space_id, hip, knee, tumble, waist, wheel)
  floors = expand_action_std(
    space_id,
    floor_hip,
    floor_knee,
    floor_tumble,
    floor_waist,
    floor_wheel,
  )
  return initial, floors


def _std_vector(
  value: float | Sequence[float] | torch.Tensor,
  output_dim: int,
  name: str,
) -> torch.Tensor:
  """One std per action. A scalar is repeated. A wrong length raises."""
  if isinstance(value, bool) or isinstance(value, str):
    raise ValueError(f"{name} must be a float or a vector of length {output_dim}.")
  if isinstance(value, (int, float)):
    return torch.full((output_dim,), float(value))
  if isinstance(value, torch.Tensor):
    vector = value.detach().to(dtype=torch.float32).reshape(-1)
  elif isinstance(value, Sequence):
    vector = _sequence_std(value, output_dim, name)
  else:
    raise ValueError(f"{name} must be a float or a vector of length {output_dim}.")
  if int(vector.numel()) != output_dim:
    raise ValueError(f"{name} has length {int(vector.numel())}, expected {output_dim}.")
  return vector


def _sequence_std(value: Sequence[float], output_dim: int, name: str) -> torch.Tensor:
  """Convert a sequence of numbers into a 1-D float tensor."""
  try:
    return torch.tensor([float(item) for item in value], dtype=torch.float32)
  except (TypeError, ValueError) as exc:
    raise ValueError(f"{name} must be a float or a vector of length {output_dim}.") from exc
