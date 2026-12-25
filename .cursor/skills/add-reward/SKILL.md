---
name: add-reward
description: >-
  Adds a privileged-teacher reward term and wires its weight through the
  reward builder, the Rewards and Terrain panels (optional per-column scale),
  the kernel plot, and the README. Use when adding a reward, a penalty, a
  reward weight, a kernel width, or per-terrain scaling. Use when changing
  how an existing reward is computed. Keeps checkpoint playback of older
  policies on the same actor shape.
---

# Add a reward

Rewards are names on `cfg.rewards` in `_install_teacher_rewards`. They are not part of `layout_fingerprint`. An older checkpoint still loads when a term is added, as long as the observation vector, action scheme, control rate, and network widths stay the same.

## Compute the term

Add the function in `src/walter_rl/tasks/velocity/mdp/rewards.py` and export it from `src/walter_rl/tasks/velocity/mdp/__init__.py`. `env_cfgs.py` imports reward functions from that package.

Return one float per environment, shape `(num_envs,)`. Read scene, command, and action data. Do not write physics state, observations, actions, or events. Play, course clips, and `eval_teacher.py` still call every term whose weight is non-zero, including while replaying a checkpoint trained before the term existed. A write inside the function changes that motion.

The weight carries the sign. Penalties return a non-negative magnitude. Return a signed value only when the sign is the signal itself, as `tumble_climb` does.

Look up actions, sensors, and joints by name. If a scheme can omit the thing you read, return zeros. `tumble_climb` does this when `knee_tumble` is absent, so the 10-D controller and older 11-D checkpoints both keep the term registered. Do not index a fixed action width.

## Register it

Put a `TEACHER_*` weight next to the other reward constants in `env_cfgs.py`. Weight `0` keeps the term registered and skips the call.

Add a `RewardTermCfg` in the dict `_install_teacher_rewards` assigns to `cfg.rewards`. That assignment replaces the whole reward dict. Do not push the term in through `_LEGGED_REWARD_TERMS` or by editing mjlab.

Leave `command_name` and `SceneEntityCfg` on the config. Only floats the panel should edit belong in the overlay.

A quantity that must be logged and must not enter the return goes in `cfg.metrics`, not `cfg.rewards`. It then needs no panel weight. Cost of transport already has a Rewards-tab weight and a default Curriculum ramp. Do not remove that weight field; schedule changes go through `curriculum.ramps`.

Do not rename or remove an existing reward id. Presets and `overlay.json` use that string. A missing key in an old file is filled from the field default by `parse_overlay`.

## Panel

In `src/walter_rl/panel/overlay.py`:

- Import the new constant.
- Add a row in `_reward_fields`. Put it in the matching subsection: `Tracking`, `Ride and contact`, `Climb and tumble`, `Pose`, `Effort and smoothness`, or `Idle and stuck`. Keep each subsection contiguous so the panel draws one header. The default is the same constant the `RewardTermCfg` uses.
- A new float param (`std`, a threshold, a reference force) needs its own row and must be listed in the key tuple inside `_apply_rewards`. An unknown reward name still raises `OverlayError`.
- The param name must be an argument of the reward function.

`index.html` already renders a number field. Add a `REWARD_PLOTS` entry for the term so the weight's plot matches the kernel. The plot multiplies by `weight`.

Do not add the term to `layout_fingerprint`, `apply_policy_shape`, or `install_checkpoint_policy`. `apply_policy_shape` leaves rewards as built. `play.py` installs the checkpoint shape first, then `apply_playback_rewards` writes the armed weights for the Viser bars. Keep that order. Do not call `apply_env` on a play scene.

## Per-terrain scaling

The Terrain tab can multiply a reward on each column independently. Scaling is optional: rewards not listed there keep the global weight on every column.

`reward_scale_targets()` in `overlay.py` builds the picker from every Rewards-tab weight field. A new weight row needs no extra Terrain registration to become selectable.

`_apply_reward_scales` wraps a listed reward with `wrap_terrain_scale` and writes `terrain_scale` from the overlay. An unlisted reward calls `unwrap_terrain_scale` and drops `terrain_scale`. Do not multiply by column inside the reward function; `TerrainScaledReward` in `rewards.py` handles it.

When the term should start listed at scale 0 on every column (hip pose and shin level today):

- Append `{"reward": "<id>", "scales": ...}` to `_default_reward_scales()` using `TEACHER_T_POSE_REWARD_SCALE` (0.0) for each column in `_COLUMNS`.
- Register the same wrap and `terrain_scale` map in `_install_default_terrain_scales` in `env_cfgs.py`.

When it should stay off the default list, leave those two helpers unchanged. A user who adds it on the Terrain tab gets scale 1 on every column (the UI default).

If the kernel plot should mention column scaling, extend the `REWARD_PLOTS` note like the hip-pose and shin-level entries.

## README

Add a row to the reward-weight table in section 4, and one sentence on what the raw term returns. Update the Rewards row of the panel table when the new field is not a plain weight (a new width, threshold, or speed). When the term joins the default Terrain list at scale 0, say so in the Terrain panel table and in section 4 where column scales are explained.

## Check

Run `uv run scripts/check_panel_config.py`. A default overlay must not change a freshly built teacher config. Do not weaken that no-op check, and do not put reward weights into the fingerprint to make playback "match." That script also checks terrain reward scales: a listed term takes `terrain_scale`, an added list entry applies, and removing an entry unwraps the reward.

Playback of an older policy is intact when:

- `layout_fingerprint` is unchanged by the new term
- the function does not write sim state
- a missing action or sensor yields zeros instead of a wrong slice
- the field default equals the builder constant
