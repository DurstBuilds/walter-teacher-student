---
name: add-terrain
description: >-
  Adds a privileged-teacher terrain column to the training grid and wires it
  through the Terrain panel: enable switch, command ceilings, per-terrain
  reward scales, and any shape fields. Use when adding a terrain, a terrain
  column, a sub-terrain, or a training-grid tile type. Use when changing how
  an existing column is generated or retuned from the Terrain tab.
---

# Add a terrain

The teacher grid is one column per type. Stable ids are the overlay key. `flat`, `wave`, `speed_bump_round`, `speed_bump_square`, `pyramid_stairs_inv`, `pyramid_stairs`, `terrace_stairs`, `random_rough`, `random_grid`, and `barriers` are the current set. Never rename an existing id. Presets and `overlay.json` use that string. Add a new id instead.

Curriculum mode gives each `sub_terrains` entry exactly one column. `proportion` only weights how many robots spawn there. Teacher columns use `proportion=1.0`.

## Build the tile

Reuse a preset from `mjlab.terrains.config` when it already matches (`flat`, `wave_terrain`, `pyramid_stairs`, `pyramid_stairs_inv`, `random_rough`, `box_random_grid`, and the other `@terrain_preset` helpers). Teacher-only tiles live under `src/walter_rl/tasks/velocity/mdp/`: `speed_bump.py`, `terrace_stairs.py`, and `barriers.py`.

A new generator subclasses `SubTerrainCfg` and implements `function(difficulty, spec, rng) -> TerrainOutput`. Tile frame matches `TerrainGenerator`: local `(0, 0, 0)` is the minimum corner, `size[0]` is x, `size[1]` is y. `origin` is the spawn in that frame. Leave a flat pad that holds the yawed wheel envelope plus the ±0.5 m reset box. Difficulty 0 is the easiest row and 1 is the hardest. Do not edit mjlab to add a WaLTER-only tile.

Put panel-editable numbers in named constants next to the other teacher terrain constants in `env_cfgs.py`. The Terrain field default is that same constant.

## Register it

In `src/walter_rl/tasks/velocity/config/walter_fs/env_cfgs.py`:

- Append the id to `_teacher_sub_terrains()`. Keep that dict order. The panel lists columns in the same order.
- Set `num_cols` in `_install_teacher_terrain` to `len(_teacher_sub_terrains())`. Curriculum mode uses the dict length; keep the config value in sync anyway.
- `_install_velocity_ceilings` already writes the default forward and yaw ceilings for every name in `generator.sub_terrains`. A new key there needs no extra ceiling install.
- `_default_terrain_scales` already maps every `_teacher_sub_terrains()` name to `TEACHER_T_POSE_REWARD_SCALE`. Hip pose and shin level pick up the new column from that helper. Do not special-case the id inside `_install_default_terrain_scales`.

Do not add the column to `layout_fingerprint`, `apply_policy_shape`, or `install_checkpoint_policy`. Adding a tile does not change the actor shape.

`apply_playback_terrain` and `apply_debug_terrain` treat a generator that contains `speed_bump_round` as the teacher grid. Leave that check alone.

## Panel

In `src/walter_rl/panel/overlay.py`:

- Append `("<id>", "<Label>")` to `_COLUMNS`. `_terrain_fields` then draws the enable switch, the forward ceiling, and the yaw ceiling. The page builds the Terrain grid from those schema fields. Do not hardcode the column list in `index.html`.
- `_default_reward_scales` builds hip-pose and shin-level maps from `_COLUMNS`. Adding the tuple is enough for those two rewards to start at scale 0 on the new column.
- `_as_reward_scales` writes a scale for every `_COLUMNS` name. A missing key in an old overlay becomes `0.0` for hip pose and shin level, and `1.0` for every other listed reward.
- A missing `terrain.columns.<id>` is filled from the field default by `parse_overlay`. Default the switch to `True` so a default overlay keeps the column on.
- `_apply_terrain` keeps a column only when it is in both `generator.sub_terrains` and `terrain["columns"]`. `_apply_reward_scales` then writes `terrain_scale` for each kept name. `_apply_velocity_ceilings` writes that column's two ceilings. Turning every column off raises `OverlayError`.

When the tile has numbers the Terrain tab should edit, add Shape rows in `_terrain_fields` and write them in `_retune_columns`. Import the constants. Guard each write with `if "<id>" in subs` so a disabled column is skipped. Shared controls stay shared: stair height already retunes both pyramids and the terrace.

`index.html` already renders number, span, bool, int list, note, and reward_scales fields. Change the page only when the control is a new kind.

A newly added reward on the Terrain tab starts at scale 1 on every column, including the new one. Do not multiply by column inside a reward function. `TerrainScaledReward` in `rewards.py` applies the overlay map.

## Curriculum and spawn

Phase A keeps resets on `_EASY_COLUMNS` (`flat`, `wave`) until the matching gate opens. A new column that is not in `_BUMP_COLUMNS` unlocks with stairs, rough, and cubes at `unlock_iteration`. Add it to `_BUMP_COLUMNS` only when it should wait for the speed-bump gate and use the bump promote rule.

When the robot must meet the feature head-on, append the id to `_FACE_COLUMNS`. `face_tile_forward` then writes yaw 0 on that spawn. Flat and wave keep the sampled yaw.

Look columns up by name through `_types_in` or `_column_members`. Do not index a fixed column count. `_force_easy_columns` still requires `flat` and `wave` to stay in the generator dict when those columns are enabled.

## Rewards that key off the column

Most terms ignore the column id. Add the new id only when the term should treat this tile like an existing set:

- `_CLIMB_COLUMNS` in `rewards.py`: tumble climb and backward pitch. Stairs, the terrace, barriers, and both speed bumps.
- `_PROGRESS_COLUMNS`: climb progress. Bumps, barriers, inverse stairs, the terrace, and cubes. Pyramid stairs stay off because that column is a descent.
- `_WAVE_COLUMNS`: flat tumble skips the height scan.

Leave those frozensets unchanged when the new tile should behave like flat, rough, or cubes for that term. Cache attrs such as `_CLIMB_TYPES_ATTR` rebuild from the live `sub_terrains` names.

## README

Update the column count in section 1 and in the Terrain row of the panel table. Name the new tile, its default shape, and any Shape fields. When a climb or progress reward now pays on the column, say so in section 4. Note the unlock gate when it is not the default non-bump gate.

## Check

Run `uv run scripts/check_panel_config.py`. A default overlay must not change a freshly built teacher config. Do not weaken that no-op check.

Extend the script the way the terrace check does:

- `default_overlay()["terrain"]["columns"]["<id>"]` is `True`
- a Shape edit, when the column has one, reaches training and `apply_playback_terrain`
- hip-pose and shin-level `terrain_scale` maps include the new id at `TEACHER_T_POSE_REWARD_SCALE`
- turning the column off drops it from the playback generator

The column is wired when:

- `_teacher_sub_terrains`, `_COLUMNS`, and `num_cols` agree
- the Terrain tab can disable it, set both ceilings, and edit every listed reward scale on it
- `_retune_columns` writes every Shape field the panel shows
- the field defaults equal the builder constants
