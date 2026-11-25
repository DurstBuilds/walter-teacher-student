"""Start TensorBoard for training logs when the panel opens."""

from __future__ import annotations

import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

_TB_HOST = "127.0.0.1"
_TB_PORT = 6006
_START_WAIT_S = 15.0
_POLL_S = 0.25

_LOGDIR_PART = re.compile(r"logs/rsl_rl|logs.rsl_rl")


def ensure_tensorboard(root: Path) -> tuple[str | None, subprocess.Popen[str] | None]:
  """Return the TensorBoard URL, and a child only when this call started it."""
  url = f"http://{_TB_HOST}:{_TB_PORT}"
  if _tensorboard_active(url):
    return url, None
  command = _tensorboard_command(root)
  if command is None:
    return None, None
  logdir = (root / "logs" / "rsl_rl").resolve()
  logdir.mkdir(parents=True, exist_ok=True)
  try:
    proc = subprocess.Popen(
      command,
      cwd=root,
      stdout=subprocess.DEVNULL,
      stderr=subprocess.PIPE,
      start_new_session=True,
      text=True,
    )
  except OSError:
    return None, None
  if _wait_for_url(url, proc):
    return url, proc
  stop_tensorboard(proc)
  return None, None


def stop_tensorboard(proc: subprocess.Popen[str] | None) -> None:
  """Stop a TensorBoard child this panel started."""
  if proc is None:
    return
  if proc.poll() is not None:
    return
  try:
    import os
    import signal

    os.killpg(proc.pid, signal.SIGTERM)
    proc.wait(timeout=5)
  except (ProcessLookupError, subprocess.TimeoutExpired):
    try:
      import os
      import signal

      os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
      pass


def _tensorboard_command(root: Path) -> list[str] | None:
  """Build the same CLI the README documents: ``uv run tensorboard --logdir logs/rsl_rl``."""
  exe = Path(sys.executable).resolve().parent / "tensorboard"
  if not exe.is_file():
    found = shutil.which("tensorboard")
    if found is None:
      return None
    exe = Path(found)
  logdir = (root / "logs" / "rsl_rl").resolve()
  return [
    str(exe),
    "--logdir",
    str(logdir),
    "--host",
    _TB_HOST,
    "--port",
    str(_TB_PORT),
  ]


def _tensorboard_active(url: str) -> bool:
  """True when TensorBoard already serves this project's log root."""
  if _port_is_open(_TB_HOST, _TB_PORT):
    return True
  return _tensorboard_process_running()


def _tensorboard_process_running() -> bool:
  """Look for a tensorboard whose logdir is under logs/rsl_rl."""
  try:
    result = subprocess.run(
      ["pgrep", "-af", "tensorboard"],
      capture_output=True,
      text=True,
      check=False,
    )
  except OSError:
    return False
  if result.returncode != 0 or not result.stdout:
    return False
  for line in result.stdout.splitlines():
    if _LOGDIR_PART.search(line):
      return True
  return False


def _port_is_open(host: str, port: int) -> bool:
  """Return whether something is listening on host:port."""
  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.settimeout(0.5)
    return sock.connect_ex((host, port)) == 0


def _wait_for_url(url: str, proc: subprocess.Popen[str]) -> bool:
  """Wait until TensorBoard listens or the child exits."""
  deadline = time.monotonic() + _START_WAIT_S
  while time.monotonic() < deadline:
    if proc.poll() is not None:
      return False
    if _port_is_open(_TB_HOST, _TB_PORT):
      return True
    time.sleep(_POLL_S)
  return _port_is_open(_TB_HOST, _TB_PORT)