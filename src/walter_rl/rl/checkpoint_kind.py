"""Tell a privileged-teacher checkpoint apart from other saved runs."""

from __future__ import annotations

from pathlib import Path

_PRIVILEGED_TEACHER_RUN_MARKER = "walter_fs_privileged_teacher"


def is_privileged_teacher_checkpoint(path: Path | str) -> bool:
  """True when the checkpoint came from a privileged-teacher run."""
  return _PRIVILEGED_TEACHER_RUN_MARKER in Path(path).as_posix()
