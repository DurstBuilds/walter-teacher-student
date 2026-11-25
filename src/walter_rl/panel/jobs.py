"""One playback or training process at a time."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import threading
from collections import deque
from pathlib import Path

_LOG_LIMIT = 200
_STOP_WAIT_S = 5
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_URL = re.compile(r"https?://[^\s<>\"]+")
_TRAIN_ITER = re.compile(r"Learning iteration (\d+)/(\d+)")
_MEAN_REWARD = re.compile(r"Mean reward:\s*([-+0-9.eE]+)")


class JobBusyError(Exception):
  """Raised when a second play or train request arrives."""


class JobManager:
  """Spawn, watch, and stop the single child process."""

  def __init__(self, cwd: Path) -> None:
    """Watch processes started in ``cwd``."""
    self._cwd = cwd
    self._lock = threading.Lock()
    self._process: subprocess.Popen[str] | None = None
    self._command: list[str] = []
    self._kind: str | None = None
    self._summary = ""
    self._state = "idle"
    self._lines: deque[str] = deque(maxlen=_LOG_LIMIT)
    self._mean_rewards: list[dict[str, float | int]] = []
    self._train_iter: int | None = None
    self._train_total: int | None = None
    self._curve_cache: tuple[str, float, list[dict[str, float | int]]] | None = None

  def start(self, kind: str, command: list[str], summary: str) -> None:
    """Spawn one play or train process."""
    with self._lock:
      if self._state == "running":
        raise JobBusyError("Stop the current session before starting another.")
      process = _spawn(command, self._cwd)
      self._process = process
      self._command = list(command)
      self._kind = kind
      self._summary = summary
      self._state = "running"
      self._lines.clear()
      self._mean_rewards.clear()
      self._train_iter = None
      self._train_total = None
      self._curve_cache = None
    thread = threading.Thread(target=self._read_output, args=(process,), daemon=True)
    thread.start()

  def stop(self) -> None:
    """End the running process group."""
    with self._lock:
      process = self._process
      if process is None or self._state != "running":
        return
      self._state = "stopped"
    _terminate_group(process)

  def uses_directory(self, path: Path) -> bool:
    """True when the running process is using this run folder."""
    with self._lock:
      if self._state != "running":
        return False
      command = list(self._command)
      lines = list(self._lines)
      cwd = self._cwd
    resolved = path.resolve()
    _viewer, log_dir = _links(lines)
    if log_dir is not None and _same_dir(log_dir, resolved, cwd):
      return True
    return any(_inside(arg, resolved, cwd) for arg in command)

  def snapshot(self) -> dict:
    """Return the state the page polls."""
    with self._lock:
      lines = list(self._lines)
      state = self._state
      kind = self._kind
      summary = self._summary
      return_code = None if self._process is None else self._process.poll()
      train_total = self._train_total
      logged_rewards = list(self._mean_rewards)
    viewer_url, log_dir = _links(lines)
    mean_rewards = self._full_mean_rewards(log_dir, logged_rewards)
    train_start = int(mean_rewards[0]["step"]) if mean_rewards else None
    if state == "running":
      return_code = None
    return {
      "state": state,
      "kind": kind,
      "summary": summary,
      "lines": lines,
      "viewer_url": viewer_url,
      "log_dir": log_dir,
      "return_code": return_code,
      "mean_rewards": mean_rewards,
      "train_total": train_total,
      "train_start": train_start,
    }

  def _read_output(self, process: subprocess.Popen[str]) -> None:
    """Copy the child output into the log tail."""
    stdout = process.stdout
    if stdout is None:
      return
    for raw in stdout:
      line = _ANSI.sub("", raw).rstrip()
      with self._lock:
        self._lines.append(line)
        self._ingest_reward_line(line)
    code = process.wait()
    with self._lock:
      if self._process is not process or self._state != "running":
        return
      self._state = "finished" if code == 0 else "failed"

  def _ingest_reward_line(self, line: str) -> None:
    """Track mean reward at each learning iteration from trainer stdout."""
    match = _TRAIN_ITER.search(line)
    if match:
      self._train_iter = int(match.group(1))
      self._train_total = int(match.group(2))
    match = _MEAN_REWARD.search(line)
    if not match or self._train_iter is None:
      return
    step = self._train_iter
    value = float(match.group(1))
    if self._mean_rewards and self._mean_rewards[-1]["step"] == step:
      self._mean_rewards[-1]["value"] = value
      return
    self._mean_rewards.append({"step": step, "value": value})

  def _full_mean_rewards(
    self,
    log_dir: str | None,
    logged: list[dict[str, float | int]],
  ) -> list[dict[str, float | int]]:
    """Prefer the longer of live log parsing and TensorBoard scalars."""
    if not log_dir:
      return logged
    from walter_rl.panel.reward_curve import events_mtime, mean_reward_series

    path = Path(log_dir)
    if not path.is_absolute():
      path = (self._cwd / path).resolve()
    mtime = events_mtime(path)
    key = str(path)
    cached = self._curve_cache
    if cached and cached[0] == key and cached[1] == mtime:
      tensorboard = cached[2]
    else:
      tensorboard = mean_reward_series(path)
      self._curve_cache = (key, mtime, tensorboard)
    if len(tensorboard) > len(logged):
      return tensorboard
    return logged if logged else tensorboard


def _spawn(command: list[str], cwd: Path) -> subprocess.Popen[str]:
  """Start a process in its own session so Stop can signal the group."""
  return subprocess.Popen(
    command,
    cwd=cwd,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    start_new_session=True,
    text=True,
    encoding="utf-8",
    errors="replace",
  )


def _terminate_group(process: subprocess.Popen[str]) -> None:
  """Ask the process group to exit, then kill it if it stays up."""
  _signal_group(process, signal.SIGTERM)
  try:
    process.wait(timeout=_STOP_WAIT_S)
  except subprocess.TimeoutExpired:
    _signal_group(process, signal.SIGKILL)
    process.wait(timeout=_STOP_WAIT_S)


def _signal_group(process: subprocess.Popen[str], sig: signal.Signals) -> None:
  """Signal the child's process group. Ignore a process that already exited."""
  try:
    os.killpg(process.pid, sig)
  except ProcessLookupError:
    return


_LOG_DIR = re.compile(r"\[INFO\].*Logs:\s*(.+)$")


def _same_dir(raw: str, directory: Path, cwd: Path) -> bool:
  """True when a logged path is the run directory."""
  candidate = Path(raw)
  if not candidate.is_absolute():
    candidate = cwd / candidate
  try:
    return candidate.resolve() == directory
  except OSError:
    return False


def _inside(raw: str, directory: Path, cwd: Path) -> bool:
  """True when a command argument is the directory or a file inside it."""
  candidate = Path(raw)
  if not candidate.is_absolute():
    candidate = cwd / candidate
  try:
    resolved = candidate.resolve()
  except OSError:
    return False
  if resolved == directory:
    return True
  try:
    resolved.relative_to(directory)
  except ValueError:
    return False
  return True


def _links(lines: list[str]) -> tuple[str | None, str | None]:
  """Pick the viewer URL and the training log directory out of the log."""
  viewer_url = None
  log_dir = None
  for line in lines:
    match = _LOG_DIR.search(line)
    if match:
      log_dir = match.group(1).strip()
    for raw in _URL.findall(line):
      url = raw.rstrip(").,]>\"'")
      if viewer_url is None:
        viewer_url = url
  return viewer_url, log_dir
