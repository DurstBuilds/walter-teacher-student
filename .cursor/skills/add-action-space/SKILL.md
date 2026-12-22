---
name: add-action-space
description: >-
  Adds a privileged-teacher action space to the scheme registry and wires it
  through the Simulation panel, the layout fingerprint, rewards, and checkpoint
  playback. Use when adding an action space, changing a controller layout, or
  changing the policy action dimension.
---

# Add an action space

The privileged teacher installs one named scheme from `src/walter_rl/tasks/velocity/config/walter_fs/action_spaces.py`. Stable ids are the compatibility key. `sin_tumble` is the 11-D default (hip position, knee sin pose, one tumble, side-coupled wheels). `knee_velocity` is 10-D (same hips and wheels, four joint-frame knee angular velocities, no tumble, no sin pose). Never change the dimension of an existing id. Add a new id instead.

## Register

1. Register a new id and its `knee_terms` install on the `ACTION_SPACES` list. `install_action_space` rebuilds `cfg.actions` in full: hip, then those knee terms, then wheels. Calling it twice must replace the first install. An unknown id raises `OverlayError`.
2. Set `use_knee_position_gain` when the panel knee position gain should hold a pose. Leave it false when the scheme forces knee stiffness to 0. Damping stays `knee_velocity_gain`.
3. Do not special-case the new id in `play.py`, `eval_course.py`, or `eval_teacher.py`. They already call `install_checkpoint_policy`.
4. Set `std_groups` to the hip, knee, tumble, and wheel channel counts in policy order. Use tumble `0` when the scheme has no tumble action. `expand_action_std` builds the initial-std and floor vectors from those counts. A missing or wrong count makes the Gaussian length disagree with the action dimension.

## Panel

Keep the Simulation choice fed by `ACTION_SPACES`. Do not hardcode the option list in `index.html`. The field default matches `DEFAULT_ACTION_SPACE`. A default overlay must not change a freshly built teacher config, which stays 11-D.

Hip scale stays on `hip_pos`. Wheel scale stays on `wheel_vel`. Knee scale goes on `knee_tumble` when that term exists, otherwise on `knee_vel`.

## Fingerprint and playback

Put the id in `layout_fingerprint`. Old fingerprints missing the key mean `sin_tumble`, so resume of older runs still matches. `_overlay_from_layout` copies the id when the file has one.

`apply_policy_shape` installs the checkpoint scheme, its three action scales, and the knee servo before the runner loads. The armed panel does not override a checkpoint's scheme.

## Rewards and viewers

Look rewards and playback up by term name or type. Do not slice a fixed action width. Leave a reward registered when it already returns 0 without its term (`tumble_climb` does this when `knee_tumble` is absent).

## Check

Run `uv run scripts/check_panel_config.py`. Do not weaken the default-overlay no-op check. `scripts/check_knee_velocity.py` stays the 11-D smoke test.
