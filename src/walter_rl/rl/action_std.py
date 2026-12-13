"""Per-action Gaussian standard deviations for the training logger.

rsl-rl already writes ``Policy/mean_std``. These helpers add one scalar per
action under ``Policy/action_std`` on the same writer and iteration.
"""

from __future__ import annotations

from typing import Protocol

import torch
from rsl_rl.runners import OnPolicyRunner

_TAG_PREFIX = "Policy/action_std"
_warned_label_mismatch = False


class _ScalarWriter(Protocol):
  """The ``add_scalar`` call every rsl-rl log writer implements."""

  def add_scalar(self, tag: str, scalar_value: float, global_step: int) -> None:
    """Record one scalar at ``global_step``."""


def attach_action_std_log(runner: OnPolicyRunner, labels: list[str]) -> None:
  """Write each action's std after the runner's own iteration log.

  ``labels`` are display names in policy order, such as the Actions slider
  names. A count that does not match the std vector falls back to
  ``action N`` so training still logs a curve per dimension.
  """
  original = runner.logger.log

  def log(*args, **kwargs):
    original(*args, **kwargs)
    _log_if_present(runner, args, kwargs, labels)

  runner.logger.log = log


def write_action_stds(
  writer: _ScalarWriter,
  iteration: int,
  action_std: torch.Tensor,
  labels: list[str],
) -> None:
  """Add one scalar per action. ``labels`` follow policy order."""
  values = per_action_std(action_std)
  for tag, value in zip(_tags(labels, len(values)), values, strict=True):
    writer.add_scalar(tag, value, iteration)


def per_action_std(action_std: torch.Tensor) -> list[float]:
  """Collapse a broadcast std tensor to one float per action.

  A state-independent Gaussian repeats the same std across the batch. Averaging
  every axis but the last leaves that vector, and it is also the batch mean
  when the std depends on state.
  """
  values = action_std.detach()
  if values.ndim > 1:
    values = values.mean(dim=tuple(range(values.ndim - 1)))
  return [float(item) for item in values.reshape(-1).tolist()]


def _log_if_present(
  runner: OnPolicyRunner,
  args: tuple,
  kwargs: dict,
  labels: list[str],
) -> None:
  """Write stds when this log call carried an action std and a writer."""
  writer = runner.logger.writer
  action_std = kwargs.get("action_std")
  if writer is None or not isinstance(action_std, torch.Tensor):
    return
  iteration = kwargs.get("it", args[0] if args else None)
  if iteration is None:
    return
  write_action_stds(writer, int(iteration), action_std, labels)


def _tags(labels: list[str], count: int) -> list[str]:
  """Stable, unique tags. The index prefix keeps policy order in TensorBoard."""
  width = max(2, len(str(max(count - 1, 0))))
  names = _names(labels, count)
  return [
    f"{_TAG_PREFIX}/{index:0{width}d} {name.replace('/', ' ')}"
    for index, name in enumerate(names)
  ]


def _names(labels: list[str], count: int) -> list[str]:
  """Use the given labels when they line up with the std vector."""
  global _warned_label_mismatch
  if len(labels) == count:
    return labels
  if not _warned_label_mismatch:
    print(
      f"[WARN] Action std labels ({len(labels)}) do not match the "
      f"std vector ({count}). Logging as action 0..{count - 1}."
    )
    _warned_label_mismatch = True
  return [f"action {index}" for index in range(count)]
