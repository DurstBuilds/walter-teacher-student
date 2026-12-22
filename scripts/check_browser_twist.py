"""Check browser-twist shaping, the dead-man timeout, and the WaLTER cfg.

Run:
  uv run python scripts/check_browser_twist.py
"""

from __future__ import annotations

import time

from mjlab.envs import ManagerBasedRlEnv

from walter_rl.tasks.velocity.config.walter_fs.env_cfgs import (
  walter_fs_privileged_teacher_env_cfg,
)
from walter_rl.tasks.velocity.mdp.velocity_command import (
  WalterVelocityCommand,
  WalterVelocityCommandCfg,
)
from walter_rl.viewer.browser_twist_input import BrowserTwistInput, shape

_DEADZONE = 0.08
_EPS = 1.0e-9


def main() -> None:
  """Assert stick shaping, timeout reads, and the twist command class."""
  _check_shape()
  _check_read_timeout()
  _check_twist_cfg()
  print("browser twist passed")


def _check_shape() -> None:
  """Deadzone is zero, signs survive, and the endpoints stay at ±1."""
  if shape(0.0) != 0.0:
    raise SystemExit("shape(0) is not 0.")
  if shape(_DEADZONE) != 0.0 or shape(-_DEADZONE) != 0.0:
    raise SystemExit("shape() is not zero on the deadzone edge.")
  if shape(0.5) <= 0.0 or shape(-0.5) >= 0.0:
    raise SystemExit("shape() did not keep the input sign.")
  if abs(shape(1.0) - 1.0) > _EPS or abs(shape(-1.0) + 1.0) > _EPS:
    raise SystemExit("shape(±1) is not ±1.")
  if abs(shape(2.0) - 1.0) > _EPS or abs(shape(-2.0) + 1.0) > _EPS:
    raise SystemExit("shape() did not clamp past ±1.")


def _check_read_timeout() -> None:
  """A sample is alive until timeout_s, then read() returns zeros."""
  twist_input = BrowserTwistInput(timeout_s=0.3)
  twist_input._fwd = 0.4
  twist_input._turn = -0.25
  twist_input._connected = True
  twist_input._last_rx = time.monotonic()
  fwd, turn, alive = twist_input.read()
  if not alive or fwd != 0.4 or turn != -0.25:
    raise SystemExit("read() dropped a fresh sample.")
  twist_input._last_rx = time.monotonic() - 0.31
  if twist_input.read() != (0.0, 0.0, False):
    raise SystemExit("read() stayed alive after the timeout.")
  twist_input._connected = False
  twist_input._last_rx = time.monotonic()
  if twist_input.read() != (0.0, 0.0, False):
    raise SystemExit("read() stayed alive after disconnect.")


def _check_twist_cfg() -> None:
  """The teacher twist config builds WalterVelocityCommand."""
  cfg = walter_fs_privileged_teacher_env_cfg(play=True)
  twist = cfg.commands["twist"]
  if not isinstance(twist, WalterVelocityCommandCfg):
    raise SystemExit(
      f"twist cfg is {type(twist).__name__}, not WalterVelocityCommandCfg."
    )
  cfg.scene.num_envs = 1
  env = ManagerBasedRlEnv(cfg, device="cpu")
  try:
    term = env.command_manager.get_term("twist")
    if not isinstance(term, WalterVelocityCommand):
      raise SystemExit(
        f"twist term is {type(term).__name__}, not WalterVelocityCommand."
      )
  finally:
    env.close()


if __name__ == "__main__":
  main()
