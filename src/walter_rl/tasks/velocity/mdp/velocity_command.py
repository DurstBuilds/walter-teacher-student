"""WaLTER twist command with browser joystick controls in the Viser viewer."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

from mjlab.tasks.velocity.mdp.velocity_command import (
  UniformVelocityCommand,
  UniformVelocityCommandCfg,
)

from walter_rl.viewer.browser_twist_input import attach_browser_twist

if TYPE_CHECKING:
  import viser

  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


class WalterVelocityCommand(UniformVelocityCommand):
  """Uniform twist command that also accepts a browser joystick or gamepad."""

  def create_gui(
    self,
    name: str,
    server: viser.ViserServer,
    get_env_idx: Callable[[], int],
    on_change: Callable[[], None] | None = None,
    request_action: Callable[[str, Any], None] | None = None,
  ) -> None:
    """Build the stock Twist folder, then attach browser input inside it."""
    folder = _TwistFolderCapture(server, name.capitalize())
    try:
      super().create_gui(
        name,
        server,
        get_env_idx,
        on_change=on_change,
        request_action=request_action,
      )
    finally:
      folder.restore()
    if self._joystick_enabled is None:
      return
    handle = folder.handle
    if handle is not None:
      with handle:
        attach_browser_twist(server, self._joystick_enabled, self._joystick_sliders)
      return
    with server.gui.add_folder("Twist joystick"):
      attach_browser_twist(server, self._joystick_enabled, self._joystick_sliders)


@dataclass(kw_only=True)
class WalterVelocityCommandCfg(UniformVelocityCommandCfg):
  """Twist config that builds ``WalterVelocityCommand``."""

  def build(self, env: ManagerBasedRlEnv) -> WalterVelocityCommand:
    return WalterVelocityCommand(self, env)


def walter_twist_cfg(cfg: UniformVelocityCommandCfg) -> WalterVelocityCommandCfg:
  """Copy a stock twist config onto the WaLTER command class."""
  if isinstance(cfg, WalterVelocityCommandCfg):
    return cfg
  payload = {item.name: getattr(cfg, item.name) for item in fields(cfg)}
  return WalterVelocityCommandCfg(**payload)


class _TwistFolderCapture:
  """Record the Twist folder handle created during ``create_gui``."""

  def __init__(self, server, label: str) -> None:
    """Wrap ``add_folder`` so the named folder can be reopened."""
    self._server = server
    self._label = label
    self._original = server.gui.add_folder
    self.handle = None
    server.gui.add_folder = self._add_folder

  def _add_folder(self, label, *args, **kwargs):
    """Forward to Viser and keep the first folder with the Twist label."""
    handle = self._original(label, *args, **kwargs)
    if label == self._label and self.handle is None:
      self.handle = handle
    return handle

  def restore(self) -> None:
    """Put the original ``add_folder`` back on the GUI."""
    self._server.gui.add_folder = self._original
