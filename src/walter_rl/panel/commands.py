"""Build the play, train, and debug commands the panel is allowed to run."""

from __future__ import annotations

import math
import sys
from pathlib import Path

from walter_rl.panel.overlay import (
  OverlayError,
  active_config_path,
  clean_run_name,
  dated_run_folder,
)
from walter_rl.panel.paths import is_checkpoint_path
from walter_rl.rl.checkpoint_kind import is_privileged_teacher_checkpoint

_TASKS = ("flat", "rough", "rough-test", "stairs", "teacher", "course")
_VIEWERS = ("viser", "native")
_DEVICES = ("auto", "cuda:0", "cpu")
_MODES = ("new", "resume")
_ROLES = ("teacher", "student")
_MAX_ENVS = 16384
_MAX_ITERS = 100_000
_SUMMARY_LIMIT = 240


class PanelError(Exception):
  """A request the panel should reject before starting a process."""


def play_command(root: Path, body: dict) -> list[str]:
  """Return the argv for one privileged-teacher playback session."""
  task = _choice(body, "task", _TASKS, "Choose a scene.")
  viewer = _choice(body, "viewer", _VIEWERS, "Choose a viewer.")
  robots = _count(body, "num_envs", _MAX_ENVS, "Number of robots")
  checkpoint = checkpoint_file(root, body.get("checkpoint"))
  if not is_privileged_teacher_checkpoint(checkpoint):
    raise PanelError("Choose a privileged teacher checkpoint.")
  return [
    sys.executable,
    str(root / "scripts" / "play.py"),
    "--checkpoint",
    str(checkpoint),
    "--task",
    task,
    "--num-envs",
    str(robots),
    "--viewer",
    viewer,
  ]


def train_command(root: Path, body: dict) -> list[str]:
  """Return the argv for a privileged-teacher run.

  Student training is identified in the page and rejected here until a
  student trainer exists.
  """
  role = _choice(body, "role", _ROLES, "Choose teacher or student training.")
  if role == "student":
    raise PanelError("Student training is not implemented yet.")
  mode = _choice(body, "mode", _MODES, "Choose a new run or a checkpoint.")
  robots = _count(body, "num_envs", _MAX_ENVS, "Number of robots")
  updates = _count(body, "max_iterations", _MAX_ITERS, "Updates")
  device = _choice(body, "device", _DEVICES, "Choose a processor.")
  command = _train_base(root, robots, updates)
  config = active_config_path(root)
  if config.is_file():
    command.extend(["--config", str(config.resolve())])
  else:
    _append_command_ranges(command, body)
  if device != "auto":
    command.extend(["--device", device])
  run_name = _run_name(root, body.get("run_name", ""))
  if run_name is not None:
    command.extend(["--run-name", run_name])
  if mode == "resume":
    command.extend(["--resume", str(_teacher_checkpoint(root, body.get("checkpoint")))])
  return command


def debug_command(root: Path, _body: dict) -> list[str]:
  """Return the argv for the teacher-terrain manual action viewer."""
  return [sys.executable, str(root / "scripts" / "debug_actions.py")]


def eval_command(root: Path, body: dict) -> list[str]:
  """Return the argv for a headless privileged-teacher evaluation."""
  checkpoint = checkpoint_file(root, body.get("checkpoint"))
  if not is_privileged_teacher_checkpoint(checkpoint):
    raise PanelError("Choose a privileged teacher checkpoint.")
  return [
    sys.executable,
    str(root / "scripts" / "eval_teacher.py"),
    "--checkpoint",
    str(checkpoint),
  ]


def summary_text(body: dict) -> str:
  """Keep the sentence the page showed above the button."""
  text = body.get("summary", "")
  if not isinstance(text, str):
    return ""
  return " ".join(text.split())[:_SUMMARY_LIMIT]


def checkpoint_file(root: Path, raw: object) -> Path:
  """Resolve a checkpoint under a known training log directory."""
  if not isinstance(raw, str) or not raw.strip():
    raise PanelError("Choose a checkpoint.")
  path = Path(raw)
  if not path.is_absolute():
    path = root / path
  path = path.resolve()
  if path.suffix != ".pt" or not path.is_file():
    raise PanelError("Checkpoint not found.")
  if not is_checkpoint_path(root, path):
    raise PanelError(
      "Checkpoint must be under logs/rsl_rl."
    )
  return path


def _run_name(root: Path, raw: object) -> str | None:
  """Validate the suffix. The folder is ``YYYY-MM-DD_`` plus that suffix."""
  try:
    suffix = clean_run_name(raw)
    folder = dated_run_folder(raw)
  except OverlayError as exc:
    raise PanelError(str(exc)) from exc
  if suffix is None:
    return None
  dest = root / "logs" / "rsl_rl" / "walter_fs_privileged_teacher" / folder
  if dest.exists():
    raise PanelError(f"A run named {folder} already exists.")
  return suffix


def _train_base(root: Path, robots: int, updates: int) -> list[str]:
  """argv shared by a new teacher run and a continued one."""
  return [
    sys.executable,
    str(root / "scripts" / "train.py"),
    "--num-envs",
    str(robots),
    "--max-iterations",
    str(updates),
  ]


def _teacher_checkpoint(root: Path, raw: object) -> Path:
  """Resolve a checkpoint from a privileged-teacher run."""
  path = checkpoint_file(root, raw)
  if not is_privileged_teacher_checkpoint(path):
    raise PanelError("Choose a privileged teacher checkpoint.")
  return path


def _append_command_ranges(command: list[str], body: dict) -> None:
  """Pass the forward and yaw ranges. Bias and zero-yaw rate stay as they are."""
  forward_min = _real(body, "lin_vel_x_min", "Forward speed minimum")
  forward_max = _real(body, "lin_vel_x_max", "Forward speed maximum")
  yaw_min = _real(body, "ang_vel_z_min", "Yaw rate minimum")
  yaw_max = _real(body, "ang_vel_z_max", "Yaw rate maximum")
  if forward_min > forward_max:
    raise PanelError("Forward speed minimum must not exceed the maximum.")
  if yaw_min > yaw_max:
    raise PanelError("Yaw rate minimum must not exceed the maximum.")
  command.extend(
    [
      "--lin-vel-x-min",
      _number(forward_min),
      "--lin-vel-x-max",
      _number(forward_max),
      "--ang-vel-z-min",
      _number(yaw_min),
      "--ang-vel-z-max",
      _number(yaw_max),
    ]
  )


def _choice(body: dict, key: str, allowed: tuple[str, ...], message: str) -> str:
  """Return one allow-listed string field."""
  value = body.get(key)
  if value not in allowed:
    raise PanelError(message)
  return str(value)


_RANGE_LIMIT = 20.0


def _real(body: dict, key: str, label: str) -> float:
  """Return a finite command bound inside ±20."""
  value = body.get(key)
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    raise PanelError(f"{label} must be a number.")
  if not math.isfinite(value):
    raise PanelError(f"{label} must be a finite number.")
  if value < -_RANGE_LIMIT or value > _RANGE_LIMIT:
    raise PanelError(f"{label} must be between -{_RANGE_LIMIT:g} and {_RANGE_LIMIT:g}.")
  return float(value)


def _number(value: float) -> str:
  """Format a bound without trailing zeros."""
  return format(value, "g")


def _count(body: dict, key: str, limit: int, label: str) -> int:
  """Return a whole number in 1..limit."""
  value = body.get(key)
  if isinstance(value, bool) or not isinstance(value, int):
    raise PanelError(f"{label} must be a whole number.")
  if value < 1 or value > limit:
    raise PanelError(f"{label} must be between 1 and {limit}.")
  return value
