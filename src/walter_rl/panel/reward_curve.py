"""Mean training reward series read from TensorBoard event files."""

from __future__ import annotations

from pathlib import Path

_REWARD_TAG = "Train/mean_reward"


def mean_reward_series(log_dir: Path) -> list[dict[str, float | int]]:
  """Return ``[{step, value}, ...]`` for one run directory."""
  if not log_dir.is_dir():
    return []
  try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
  except ImportError:
    return []
  try:
    accumulator = EventAccumulator(str(log_dir), size_guidance={"scalars": 0})
    accumulator.Reload()
    tags = accumulator.Tags().get("scalars", [])
    if _REWARD_TAG not in tags:
      return []
    return [
      {"step": int(event.step), "value": float(event.value)}
      for event in accumulator.Scalars(_REWARD_TAG)
    ]
  except (OSError, ValueError):
    return []


def events_mtime(log_dir: Path) -> float:
  """Newest modification time among event files in ``log_dir``."""
  latest = 0.0
  for path in log_dir.glob("events.out.tfevents.*"):
    try:
      latest = max(latest, path.stat().st_mtime)
    except OSError:
      continue
  return latest