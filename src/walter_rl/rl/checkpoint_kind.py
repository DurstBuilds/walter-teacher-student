"""Tell state-machine, teacher, and privileged-teacher checkpoints apart."""

from __future__ import annotations

from pathlib import Path

_PRIVILEGED_TEACHER_RUN_MARKER = "walter_fs_privileged_teacher"
_TEACHER_RUN_MARKER = "walter_fs_teacher"


def is_privileged_teacher_checkpoint(path: Path | str) -> bool:
  """True when the checkpoint came from a privileged-teacher run."""
  return _PRIVILEGED_TEACHER_RUN_MARKER in Path(path).as_posix()


def is_teacher_checkpoint(path: Path | str) -> bool:
  """True when the checkpoint came from a 17-D ``walter_fs_teacher`` run.

  The privileged experiment name is checked first so a future rename that
  embeds ``walter_fs_teacher`` cannot select the 17-D loader.
  """
  text = Path(path).as_posix()
  if _PRIVILEGED_TEACHER_RUN_MARKER in text:
    return False
  return _TEACHER_RUN_MARKER in text
