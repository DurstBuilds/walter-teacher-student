"""Print the gitignored log, checkpoint, and preset paths to force-add.

Stdout is one repo-relative path per line. Summary and warnings go to stderr.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

RUN_ROOT = Path("logs/rsl_rl/walter_fs_privileged_teacher")
PRESET_ROOT = Path("logs/panel/presets")
RUN_COUNT = 5
PRESETS_PER_TAB = 3
TABS = (
  "rewards",
  "curriculum",
  "observations",
  "randomization",
  "terrain",
  "simulation",
  "hyperparams",
)
GITHUB_FILE_LIMIT = 100 * 1024 * 1024
_CHECKPOINT = re.compile(r"model_(\d+)\.pt$")


def main() -> int:
  """Select paths. Return 0 when the last runs each have a checkpoint."""
  root = _repo_root()
  runs = _latest_runs(root)
  if not runs:
    print(f"No trained runs under {RUN_ROOT}.", file=sys.stderr)
    return 1
  if len(runs) < RUN_COUNT:
    print(f"Only {len(runs)} trained runs under {RUN_ROOT}.", file=sys.stderr)
  paths = _paths_for_runs(runs) + _preset_paths(root)
  blocked = [path for path in paths if _is_over_github_limit(path)]
  if blocked:
    for path in blocked:
      print(f"Over GitHub's 100MB file limit: {path}", file=sys.stderr)
    return 1
  for path in paths:
    print(path.relative_to(root).as_posix())
  _report(root, runs, paths)
  return 0


def _repo_root() -> Path:
  """Directory that contains this skill and the training repo."""
  return Path(__file__).resolve().parents[4]


def _latest_runs(root: Path) -> list[Path]:
  """The five runs whose final checkpoint was written most recently."""
  parent = root / RUN_ROOT
  if not parent.is_dir():
    return []
  trained = [path for path in parent.iterdir() if path.is_dir() and _highest_checkpoint(path)]
  trained.sort(key=_latest_checkpoint_time, reverse=True)
  return trained[:RUN_COUNT]


def _latest_checkpoint_time(run: Path) -> float:
  """Modification time of the highest checkpoint in one run."""
  checkpoint = _highest_checkpoint(run)
  if checkpoint is None:
    return 0.0
  return checkpoint.stat().st_mtime


def _paths_for_runs(runs: list[Path]) -> list[Path]:
  """Logs and the final policy for each selected run."""
  paths: list[Path] = []
  for run in runs:
    paths.extend(_run_paths(run))
  return paths


def _run_paths(run: Path) -> list[Path]:
  """TensorBoard events, the saved overlay, and the highest checkpoint."""
  paths: list[Path] = []
  paths.extend(sorted(run.glob("events.out.tfevents*")))
  for name in ("overlay.json", "layout.json"):
    candidate = run / name
    if candidate.is_file():
      paths.append(candidate)
  checkpoint = _highest_checkpoint(run)
  if checkpoint is not None:
    paths.append(checkpoint)
  return paths


def _highest_checkpoint(run: Path) -> Path | None:
  """model_N.pt with the largest N in the run folder itself."""
  best: Path | None = None
  best_step = -1
  for path in run.glob("model_*.pt"):
    match = _CHECKPOINT.search(path.name)
    if match is None:
      continue
    step = int(match.group(1))
    if step > best_step:
      best, best_step = path, step
  return best


def _preset_paths(root: Path) -> list[Path]:
  """Three newest presets in each panel tab. Fewer when a tab has fewer."""
  chosen: list[Path] = []
  for tab in TABS:
    folder = root / PRESET_ROOT / tab
    if not folder.is_dir():
      print(f"Missing preset tab: {PRESET_ROOT / tab}", file=sys.stderr)
      continue
    files = [path for path in folder.glob("*.json") if path.is_file()]
    files.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    chosen.extend(files[:PRESETS_PER_TAB])
  return chosen


def _is_over_github_limit(path: Path) -> bool:
  return path.stat().st_size >= GITHUB_FILE_LIMIT


def _report(root: Path, runs: list[Path], paths: list[Path]) -> None:
  """Tell the operator which runs were chosen and how large the bundle is."""
  total = sum(path.stat().st_size for path in paths)
  print(f"Runs: {len(runs)}", file=sys.stderr)
  for run in runs:
    print(f"  {run.relative_to(root).as_posix()}", file=sys.stderr)
  print(f"Files: {len(paths)}  Size: {_megabytes(total)} MB", file=sys.stderr)
  for path in paths:
    size = _megabytes(path.stat().st_size)
    print(f"  {size:>8} MB  {path.relative_to(root).as_posix()}", file=sys.stderr)


def _megabytes(size: int) -> str:
  return f"{size / (1024 * 1024):.1f}"


if __name__ == "__main__":
  sys.exit(main())
