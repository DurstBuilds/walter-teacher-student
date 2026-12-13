"""Play the latest policy on flat ground and cycle the panel's push limits.

Each second of simulation time, one configured limit is added to the torso
velocity: the minimum, then the maximum, for x, y, z, roll, pitch, and yaw.
An axis whose whole range is zero is skipped. The robot is commanded to stand.
Friction, mass, center of mass, effort, and command delay stay nominal, so the
kick is the change on screen.

The kick is in the torso frame, so a forward limit stays forward after the
robot yaws. Training draws every axis together and adds that draw in the world
frame, every 1 to 3 seconds.

Examples:
  uv run python scripts/play_pushes.py
  uv run python scripts/play_pushes.py --checkpoint logs/rsl_rl/.../model_3000.pt
"""

from __future__ import annotations

import argparse
import html
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.managers.event_manager import EventTermCfg
from mjlab.utils.lab_api.math import quat_apply
from mjlab.viewer import NativeMujocoViewer

from walter_rl.panel.catalog import list_runs
from walter_rl.panel.overlay import (
  OverlayError,
  apply_playback_rewards,
  apply_playback_terrain,
  install_checkpoint_policy,
  read_active,
)
from walter_rl.panel.paths import repo_root
from walter_rl.rl.checkpoint_kind import is_privileged_teacher_checkpoint
from walter_rl.rl.checkpoint_policy import CheckpointPolicy
from walter_rl.rl.ppo import privileged_teacher_ppo_runner_cfg
from walter_rl.rl.vecenv import RslRlVecEnvWrapper
from walter_rl.tasks.velocity.config.walter_fs.env_cfgs import (
  walter_fs_privileged_teacher_env_cfg,
)
from walter_rl.viewer import WalterViserPlayViewer

_AXES = ("x", "y", "z", "roll", "pitch", "yaw")
_UNITS = {
  "x": "m/s",
  "y": "m/s",
  "z": "m/s",
  "roll": "rad/s",
  "pitch": "rad/s",
  "yaw": "rad/s",
}
_NAMES = {
  "x": "forward",
  "y": "left",
  "z": "up",
  "roll": "roll",
  "pitch": "pitch",
  "yaw": "yaw",
}
_PUSH_INTERVAL_S = (1.0, 1.0)
_ZERO = 1e-9
_NOMINAL_EVENTS = ("wheel_friction", "torso_mass", "motor_effort", "base_com")


@dataclass(frozen=True)
class _Kick:
  """One panel limit, applied on its own axis."""

  label: str
  delta: tuple[float, float, float, float, float, float]


class CyclePanelPushes:
  """Apply the next configured limit each time the one-second interval fires."""

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv) -> None:
    del env
    self._kicks = tuple(cfg.params["kicks"])
    self._index = 0
    self.label = "Settling"

  def __call__(self, env, env_ids, kicks) -> None:
    del kicks
    kick = self._kicks[self._index]
    self._index = (self._index + 1) % len(self._kicks)
    self.label = kick.label
    _apply_torso_push(env, env_ids, kick.delta)
    print(kick.label, flush=True)

  @property
  def status_line(self) -> str:
    """The kick on screen now, and the one that fires next."""
    upcoming = self._kicks[self._index].label
    if self.label == "Settling":
      return f"Settling. Next: {upcoming}"
    return f"{self.label}. Next: {upcoming}"


class _PushCycleViewer(WalterViserPlayViewer):
  """Viser play viewer that names the kick in the status line."""

  def __init__(self, env, policy, cycle: CyclePanelPushes) -> None:
    super().__init__(env, policy)
    self._cycle = cycle

  def _update_status_display(self) -> None:
    super()._update_status_display()
    line = html.escape(self._cycle.status_line)
    self._status_html.content = self._status_html.content.replace(
      "</div>",
      f"<br/><strong>Push:</strong> {line}</div>",
      1,
    )


def main() -> None:
  """Open the viewer on flat ground and cycle the armed push limits."""
  args = _parse_args()
  root = repo_root()
  checkpoint = _resolve_checkpoint(root, args.checkpoint)
  overlay, warning = read_active(root)
  if warning:
    print(warning, flush=True)
  kicks = push_kicks(overlay["randomization"])
  if not kicks:
    raise SystemExit("Every push range in the panel is zero.")
  _announce(checkpoint, kicks, bool(overlay["randomization"]["push_enabled"]))
  env, policy, cycle = _load_playback(args, checkpoint, overlay, kicks)
  viewer = _PushCycleViewer if args.viewer == "viser" else NativeMujocoViewer
  try:
    if args.viewer == "viser":
      viewer(env, policy, cycle).run()
    else:
      viewer(env, policy).run()
  finally:
    env.close()


def push_kicks(rand: dict) -> tuple[_Kick, ...]:
  """Return the armed limits, minimum then maximum, skipping a zero axis."""
  kicks: list[_Kick] = []
  for index, axis in enumerate(_AXES):
    pair = rand[f"push_{axis}"]
    low, high = float(pair[0]), float(pair[1])
    if abs(low) < _ZERO and abs(high) < _ZERO:
      continue
    ends = (low,) if abs(high - low) < _ZERO else (low, high)
    for value in ends:
      delta = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
      delta[index] = value
      kicks.append(_Kick(
        label=f"Push {axis} {value:+.2f} {_UNITS[axis]} ({_NAMES[axis]})",
        delta=(delta[0], delta[1], delta[2], delta[3], delta[4], delta[5]),
      ))
  return tuple(kicks)


def _announce(checkpoint: Path, kicks: tuple[_Kick, ...], push_enabled: bool) -> None:
  """Print the checkpoint and the order the kicks will fire."""
  print(f"Checkpoint: {checkpoint}", flush=True)
  print(
    "Flat ground, standing. One torso-frame kick per second of simulation.",
    flush=True,
  )
  if not push_enabled:
    print("The panel push switch is off. Showing the saved ranges anyway.", flush=True)
  for number, kick in enumerate(kicks, start=1):
    print(f"  {number}. {kick.label}", flush=True)


def _load_playback(args, checkpoint: Path, overlay: dict, kicks: tuple[_Kick, ...]):
  """Build the flat play scene, the actor, and the one-second push cycle."""
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  cfg = walter_fs_privileged_teacher_env_cfg(play=True, task="flat")
  cfg.scene.num_envs = args.num_envs
  agent_cfg = privileged_teacher_ppo_runner_cfg(
    max_iterations=1,
    experiment_name="walter_fs_play",
  )
  install_checkpoint_policy(cfg, agent_cfg, checkpoint)
  try:
    apply_playback_terrain(cfg, overlay)
    apply_playback_rewards(cfg, overlay)
  except OverlayError as exc:
    raise SystemExit(str(exc)) from exc
  _hold_nominal(cfg)
  cfg.events["cycle_pushes"] = EventTermCfg(
    func=CyclePanelPushes,
    mode="interval",
    interval_range_s=_PUSH_INTERVAL_S,
    is_global_time=True,
    params={"kicks": kicks},
  )
  env = ManagerBasedRlEnv(cfg, device=device)
  cycle = env.event_manager.get_term_cfg("cycle_pushes").func
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg["clip_actions"])
  runner = OnPolicyRunner(wrapped, agent_cfg, log_dir=None, device=device)
  runner.load(str(checkpoint))
  model = runner.get_inference_policy(device=device)
  return env, CheckpointPolicy(model, env), cycle


def _hold_nominal(cfg) -> None:
  """Stand on the builder's body so a reset does not redraw the robot."""
  for name in _NOMINAL_EVENTS:
    cfg.events.pop(name, None)
  twist = cfg.commands["twist"]
  twist.rel_standing_envs = 1.0
  twist.standing_yaw_fraction = 0.0
  robot = cfg.scene.entities["robot"]
  assert robot.articulation is not None
  robot.articulation.actuators = tuple(
    replace(actuator, delay_min_lag=0, delay_max_lag=0)
    for actuator in robot.articulation.actuators
  )


def _apply_torso_push(env, env_ids, delta: tuple[float, ...]) -> None:
  """Add a torso-frame velocity kick using the same root write as training."""
  ids = resolve_env_ids(env, env_ids)
  asset = env.scene["robot"]
  vel_w = asset.data.root_link_vel_w[ids].clone()
  quat = asset.data.root_link_quat_w[ids]
  offset = torch.tensor(delta, device=env.device, dtype=vel_w.dtype)
  offset = offset.view(1, 6).repeat(len(ids), 1)
  vel_w[:, :3] = vel_w[:, :3] + quat_apply(quat, offset[:, :3])
  vel_w[:, 3:] = vel_w[:, 3:] + quat_apply(quat, offset[:, 3:])
  asset.write_root_link_velocity_to_sim(vel_w, env_ids=ids)


def _resolve_checkpoint(root: Path, raw: str | None) -> Path:
  """Use the requested file, or the newest run's highest checkpoint."""
  if raw:
    path = Path(raw)
    if not path.is_absolute():
      path = root / path
    if not path.is_file():
      raise SystemExit(f"Checkpoint not found: {path}")
    if not is_privileged_teacher_checkpoint(path):
      raise SystemExit(
        "Play loads a walter_fs_privileged_teacher checkpoint. "
        f"Got {path}."
      )
    return path
  return _latest_checkpoint(root)


def _latest_checkpoint(root: Path) -> Path:
  """Highest model file in the newest privileged-teacher run."""
  runs = [run for run in list_runs(root) if run["kind"] == "privileged_teacher"]
  if not runs or not runs[0]["checkpoints"]:
    raise SystemExit("No privileged-teacher checkpoint found.")
  return root / runs[0]["checkpoints"][0]["path"]


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--checkpoint",
    type=str,
    default=None,
    help="Privileged-teacher model. Omitted, the newest run's highest file.",
  )
  parser.add_argument("--num-envs", type=int, default=1)
  parser.add_argument("--viewer", choices=("viser", "native"), default="viser")
  return parser.parse_args()


if __name__ == "__main__":
  main()
