"""Print per-action Gaussian std from a privileged-teacher checkpoint.

Training already writes these curves to TensorBoard under ``Policy/action_std``.
This script reads a saved checkpoint. Labels match the Actions sliders in
debug playback (hip/knee/tumble/wheels).

Examples:
  uv run python scripts/print_action_std.py
  uv run python scripts/print_action_std.py --checkpoint logs/rsl_rl/.../model_500.pt
  uv run python scripts/print_action_std.py --run logs/rsl_rl/walter_fs_privileged_teacher/2026-11-27_11D_2_newVelCMDs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv

from walter_rl.tasks.velocity.config.walter_fs.action_spaces import (
  DEFAULT_ACTION_SPACE,
  install_action_space,
)
from walter_rl.tasks.velocity.config.walter_fs.env_cfgs import (
  walter_fs_privileged_teacher_env_cfg,
)
from walter_rl.viewer.manual_actions import _channels

_DEFAULT_LOG_ROOT = Path("logs/rsl_rl/walter_fs_privileged_teacher")


def main() -> None:
  """Load a checkpoint and print one row per action dimension."""
  args = _parse_args()
  checkpoint = _resolve_checkpoint(args)
  run_dir = checkpoint.parent
  iteration = _checkpoint_iteration(checkpoint)
  space_id = _action_space_id(run_dir)

  labels = _action_labels(space_id)
  stds = _load_stds(checkpoint)
  if len(labels) != len(stds):
    raise SystemExit(
      f"Label count ({len(labels)}) does not match std count ({len(stds)}); "
      f"layout action_space={space_id!r} may not match this checkpoint."
    )

  print(f"checkpoint: {checkpoint}")
  print(f"iteration:  {iteration}")
  print(f"action_space: {space_id}")
  print(f"mean σ:     {sum(stds) / len(stds):.4f}")
  print()
  print(f"{'Idx':>3}  {'σ':>8}  Label")
  print("-" * 48)
  for index, (label, std) in enumerate(zip(labels, stds, strict=True)):
    print(f"{index:3d}  {std:8.4f}  {label}")


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  group = parser.add_mutually_exclusive_group()
  group.add_argument("--checkpoint", type=Path, help="Path to model_N.pt")
  group.add_argument("--run", type=Path, help="Run directory; uses the newest model_*.pt")
  parser.add_argument(
    "--log-root",
    type=Path,
    default=_DEFAULT_LOG_ROOT,
    help=f"Search root when no path is given (default: {_DEFAULT_LOG_ROOT})",
  )
  return parser.parse_args()


def _resolve_checkpoint(args: argparse.Namespace) -> Path:
  if args.checkpoint is not None:
    path = args.checkpoint.resolve()
    if not path.is_file():
      raise SystemExit(f"Checkpoint not found: {path}")
    return path
  if args.run is not None:
    return _newest_in_run(args.run.resolve())

  root = args.log_root.resolve()
  if not root.is_dir():
    raise SystemExit(f"Log root not found: {root}")
  candidates = list(root.glob("*/model_*.pt"))
  if not candidates:
    raise SystemExit(f"No checkpoints under {root}")
  return max(candidates, key=lambda p: int(p.stem.split("_")[1]))


def _newest_in_run(run_dir: Path) -> Path:
  if not run_dir.is_dir():
    raise SystemExit(f"Run directory not found: {run_dir}")
  checkpoints = list(run_dir.glob("model_*.pt"))
  if not checkpoints:
    raise SystemExit(f"No model_*.pt in {run_dir}")
  return max(checkpoints, key=lambda p: int(p.stem.split("_")[1]))


def _checkpoint_iteration(checkpoint: Path) -> int:
  data = torch.load(checkpoint, map_location="cpu", weights_only=False)
  if "iter" in data:
    return int(data["iter"])
  try:
    return int(checkpoint.stem.split("_")[1])
  except (IndexError, ValueError) as exc:
    raise SystemExit(f"Could not read iteration from {checkpoint}") from exc


def _action_space_id(run_dir: Path) -> str:
  layout = run_dir / "layout.json"
  if not layout.is_file():
    return DEFAULT_ACTION_SPACE
  payload = json.loads(layout.read_text(encoding="utf-8"))
  return str(payload.get("action_space", DEFAULT_ACTION_SPACE))


def _action_labels(space_id: str) -> list[str]:
  """Same order as policy action dims (spins env once for label resolution)."""
  cfg = walter_fs_privileged_teacher_env_cfg(play=False)
  cfg.scene.num_envs = 1
  install_action_space(cfg, space_id)
  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  try:
    return [channel.label for channel in _channels(env)]
  finally:
    env.close()


def _load_stds(checkpoint: Path) -> list[float]:
  data = torch.load(checkpoint, map_location="cpu", weights_only=False)
  actor = data.get("actor_state_dict")
  if actor is None:
    raise SystemExit("Checkpoint has no actor_state_dict.")
  key = "distribution.std_param"
  if key not in actor:
    raise SystemExit(f"Checkpoint has no {key!r} (not a Gaussian teacher actor?).")
  return [float(x) for x in actor[key].tolist()]


if __name__ == "__main__":
  main()