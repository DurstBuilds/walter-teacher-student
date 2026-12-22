---
name: prepare-for-commit
description: >-
  Stage this repository for a GitHub commit. Includes `.cursor/skills` and
  `.cursor/rules`. Force-adds TensorBoard logs, overlays, and layouts from the
  five most recently trained privileged-teacher runs, plus only each run's
  highest model checkpoint, and the three newest panel presets in each
  configuration tab. Leaves every other run, checkpoint, video, and gitignored
  log unstaged. Use when the user asks to prepare for commit, prepare the repo
  for GitHub, or stage a commit of this training repo.
---

# Prepare for commit

Update the readme to match the state of the repository.

Stage the repository. Do not commit and do not push. Stop after `git status` and a short account of what was staged and what was left out.

`/logs/` is gitignored. A normal `git add` must keep it that way. The only log paths that enter the index are the ones `select_commit_paths.py` prints, added with `git add -f`.

## Select

From the repository root:

```bash
uv run python .cursor/skills/prepare-for-commit/scripts/select_commit_paths.py > /tmp/walter-commit-paths.txt
```

Read stderr. If the script exits non-zero, stop. Do not force-add anything under `logs/`.

The script selects:

- The five run folders under `logs/rsl_rl/walter_fs_privileged_teacher/` whose highest checkpoint was written most recently. A folder with no `model_<N>.pt` is not a trained run.
- For each of those runs: every `events.out.tfevents*` file, plus `overlay.json` and `layout.json` when present.
- For each of those runs: only the `model_<N>.pt` with the largest `N`.
- The three newest `*.json` presets, by modification time, in each tab under `logs/panel/presets/`: `rewards`, `curriculum`, `observations`, `randomization`, `terrain`, `simulation`, `hyperparams`. A tab with fewer than three files contributes all of them.

When the user names particular runs in the same request, use those folders instead of the last five. Keep one highest checkpoint per named run. Keep the preset rule unchanged.

## Stage

```bash
git add -A
git add .cursor/skills .cursor/rules
git add -f --pathspec-from-file=/tmp/walter-commit-paths.txt
```

`git add -A` picks up source changes and still obeys `.gitignore`. Always stage agent skills and workspace rules under `.cursor/skills` and `.cursor/rules` (including nested scripts such as `prepare-for-commit/scripts/`). The force-add is only the printed list.

Then unstage any indexed path under `logs/` that is not in that list:

```bash
comm -23 <(git diff --cached --name-only | grep '^logs/' | sort) <(sort /tmp/walter-commit-paths.txt)
```

`git restore --staged --` each of those paths. Do not delete the files.

Also unstage secrets if any were picked up: `.env`, credential files, and private keys. Leave the training-plan PDF, `__pycache__`, `.venv`, and `wandb` untracked; `.gitignore` already covers them.

## Leave out

- Every run folder other than those five.
- Every `model_*.pt` except the highest checkpoint of each selected run.
- `eval_vids/`, the run's `git/` snapshot, `logs/bench/`, `logs/speed/`, and the `speed_*.txt` files.
- `logs/panel/active.json`, `launch.json`, and `appearance.json`.
- Older presets beyond the three newest in each tab.

## Finish

Show `git diff --cached --stat` and `git status -sb`. Note any staged changes under `.cursor/skills` and `.cursor/rules`. Name the five run folders, each checkpoint step, the preset filenames, and that the commit was not created.
