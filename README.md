# walter-teacher-student

## Quick start

**walter-teacher-student** trains locomotion for the full-scale WaLTER robot. The usual way in is the local panel: it edits the teacher, starts play, train, and eval, and opens TensorBoard.

You need [uv](https://docs.astral.sh/uv/), Python 3.12 or 3.13, and Linux. An NVIDIA GPU is optional. Training uses `cuda:0` when PyTorch can see one, and CPU otherwise.

```bash
git clone https://github.com/DurstBuilds/walter-teacher-student.git
cd walter-teacher-student
uv python install 3.13
uv sync
uv run scripts/panel.py
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). The same process starts TensorBoard at [http://127.0.0.1:6006](http://127.0.0.1:6006) on `logs/rsl_rl`. `--port` changes the panel port. Ctrl-C stops the panel, the job it spawned, and the TensorBoard process it started.

A status header stays pinned above the three columns. It shows the job state (`idle`, `training`, `playing`, `finished`, `stopped`, or `failed`), the run folder, iteration / total, seconds per iteration, elapsed time, and ETA.

The page has three columns:

1. **Tabs** on the left: Rewards, Curriculum, Observations, Randomization, Terrain, Simulation, Hyperparams.
2. **Sub-system config** in the middle: the fields for the selected tab. Type a preset name and press Save to store every config tab. A blank name uses the date and run name a new training folder would get. Open the preset dropdown and hover a name to preview that preset; Load replaces the armed overlay from `logs/panel/presets/`.
3. **Execution** on the right: run name, checkpoint, New run or Resume, scene, viewer, environment count, and the Play / Evaluate / Debug actions / Start training buttons. A reward curve plots `Train/mean_reward` while a run is going.

One play, train, or eval process runs at a time. Abort stops it. Student training is not available.

A first training launch from the page uses 1024 environments and 1000 updates, on the GPU when one is present. The cost-of-transport schedule still finishes at iteration 3000, so that default run ends in phase B. Raise **Training step** to train through phase D.

## 1. Introduction

WaLTER is a wheeled-leg platform: four hips, four continuous knees, eight driven wheels, and a waist held at zero on the default controller. The package is `walter_rl` **0.1.0**.

The path is a privileged teacher, then a student. The teacher is what trains today. It is a Gaussian PPO policy. The default action is 11-D: four hip positions, four knee sin-poses, one shared knee tumble, and two wheel velocities (all left axles, then all right axles). The Simulation tab can select an 11-D+ shared-angle tumble, a 10-D knee-velocity controller, or a 12-D controller that also commands the waist. Clean proprioception goes into the policy MLP. A separate encoder compresses a privileged vector (body velocity, a forward height scan, wheel contact, and physics scales) to a 32-D latent and concatenates it with proprioception. The critic reads the same clean proprioception plus the raw privileged vector. By default, a cost-of-transport penalty and the terrain-column gate follow a four-phase schedule that finishes at iteration 3000. The Curriculum tab can put other reward fields and scalar hyperparams on that same clock.

The student is the next stage: a policy trained against a selected teacher checkpoint. `scripts/train.py` does not train it yet, and the panel has no student launch.

How an MJCF file becomes a joint torque is in [`SIMULATION.md`](SIMULATION.md). Masses and link lengths are in [`src/walter_rl/assets/walter_fs/README.md`](src/walter_rl/assets/walter_fs/README.md).

### Key features

- Privileged teacher at 50 Hz. Actor MLP 512/256/128 with a privileged encoder 256/128 → 32. Critic MLP 512/256/128. Gaussian actor, 50 steps per environment per update (1 s). Discount `0.99` and GAE lambda `0.95`.
- Curriculum grid of ten terrains and ten rows, 8 m tiles, spawn on row 0. Speed-bump rows run from `0.5 R` to `2.75 R` with wheel radius `R = 0.11` m. The barriers column holds one 1 m deep box per row, 0.06–0.33 m tall. Stair columns use 0.06–0.22 m steps. The terrace column repeats four of those steps and a 2 m landing, climbing along the drive direction. Bump and barrier columns promote only after the body passes the recorded center. Leaving the spawn tile ends the episode as a timeout, so the robot is not trained on the next column.
- Phase schedule in `teacher_schedule.py`. Phase A is iterations `[0, 300)`: cost-of-transport weight 0, resets locked to flat and wave. Phase B is `[300, 1500)`: weight ramps 0 → −0.1 and columns unlock at 300. Phase C is `[1500, 3000)`: weight ramps −0.1 → −0.25. Phase D holds −0.25 from iteration 3000. The panel Curriculum tab schedules those knots and can add other reward or hyperparam ramps.
- Domain randomization: wheel friction `[0.4, 1.2]`, back-torso mass scale `[0.8, 1.2]`, motor effort scale `[0.8, 1.2]`, center-of-mass offsets, actuator command lag of 0–4 physics steps, and torso pushes. The panel can turn the whole set off.
- During training, every 500 iterations `scripts/eval_course.py` records a 20 s `course` clip of five robots under `eval_vids/` in the run folder. Training pauses until the GPU is free again. `--skip-eval-video` turns that off.
- rsl-rl 5.4 `OnPolicyRunner`, TensorBoard logs under `logs/rsl_rl/`, and a localhost panel that runs one play, train, or eval process.

## 2. Panel

```bash
uv run scripts/panel.py
```

The panel writes the armed settings to `logs/panel/active.json` and passes that file to `scripts/train.py --config`. Editing a field and starting training is enough. The code defaults in section 4 apply when that file is absent. Each new run copies the overlay to `overlay.json` and a shape fingerprint to `layout.json` in the run folder. Play and course clips load `overlay.json` so the robot matches the checkpoint. Playback reads the action space from that checkpoint and installs it before the actor loads. An older `layout.json` with no `action_space` is the 11-D controller. The armed panel does not replace a checkpoint's scheme. Resume refuses a checkpoint whose observation layout, action space, or network widths differ from the armed overlay.

| Control | What it does |
| --- | --- |
| Rewards | Weights grouped as Tracking, Ride and contact, Climb and tumble, Pose, Effort and smoothness, and Idle and stuck. Includes cost of transport, the kernel widths on forward, yaw, and combined tracking, ride height, climb progress, and tumble wheel speed, the climb-progress and flat-tumble scan heights, the predictive-tumble action cap, the predictive-tumble up-step height in wheel radii, and the backward-pitch deadzone. Each weight has a plot of that term’s reward per step. A CURRICULUM badge means the Curriculum ramp owns that value. |
| Curriculum | Scheduled reward and hyperparam ramps (`+ PARAM` / remove), terrain and speed-bump column unlock iterations, promote distance, and demote fraction. |
| Observations | Which proprio and privileged terms are on, their history, and the height-scan length, width, and resolution. The scan stays centered on the front body, so a longer scan reaches farther ahead and behind. Actor input chooses a latent privileged encoder or raw privileged observations on the actor. The critic always sees the raw privileged vector. Turning a term off, or changing history, the scan, the actor input, or the control rate, changes the network shape. |
| Randomization | Master switch, then friction, mass, effort, center of mass, command delay, and push ranges. |
| Terrain | Which of the ten columns are in the grid, a per-column scale for each listed reward (`+ REWARD` / remove), a forward-speed ceiling in m/s, a yaw-rate ceiling in rad/s, bump heights in wheel radii, barrier heights in meters, wave amplitude and wave scale, stair ranges, terrace steps, landing, and tread, cube height scale and cube width, rows, and tile size. Wave scale is the wavelength in meters. Reward scales sit to the left of the two command ceilings. Hip pose and shin level start listed at scale 0. A newly added reward starts at scale 1. Stair height sets the pyramid and terrace risers. Training uses every row. Playback keeps the easiest, the middle, and the hardest. |
| Simulation | Action space (11-D sin pose plus tumble, 11-D+ shared-angle tumble with hips in both directions, 10-D knee velocity, or 12-D waist), control rate, episode length, hip, knee, and waist gains, action scales, the knee tumble threshold, the forward and yaw command ranges, the command interval, the standing and standing-yaw fractions, heading fraction, and forward fraction. Heading fraction stays at 0 because this teacher does not issue heading commands. The 12-D controller reads projected gravity, upright, and body roll on the front torso. |
| Hyperparams | Learning rate, entropy, clip, discount, GAE lambda, epochs, minibatches, desired KL, steps per environment, save interval, network widths, and initial action standard deviations for the hips, knees, tumble, waist, and wheels. Each standard-deviation floor is indented under its initial value. Scalar values other than steps per environment, the network widths, and those initial standard deviations and floors can join the Curriculum ramp; a CURRICULUM badge marks those rows. |
| Preset name | Saves or loads every config tab. Open the dropdown and hover a saved name to preview those values without applying them. Names are letters, numbers, `_`, and `-`. |
| Run name | Suffix after today's date, as in `2026-11-20_name`. Blank uses `YYYY-MM-DD_HH-MM`. |
| Active policy | Dropdown of privileged-teacher runs under `logs/rsl_rl`, newest first. Open a run inside that menu to list its checkpoints. Choosing a run selects its highest checkpoint. |
| Status header | Job state, run folder, iteration / total, seconds per iteration, elapsed time, and ETA. |
| Settings | Fold in the left footer for hints, display style, brightness, font scale, and font weight. |
| Font scale / weight | Type size from 80% to 140%, and a three-stop weight switch (regular, medium, bold), next to brightness. |
| Hints | DISABLE HINTS hides the field hints and notes. ENABLE HINTS brings them back. |
| Rename | Renames a privileged-teacher run that is not the live job. |
| New run / Resume | Resume continues from the selected checkpoint into a new dated folder. `--max-iterations` counts additional updates. |
| Scene | Playback ground. `teacher` uses the Terrain tab, with the easiest, middle, and hardest rows of that curriculum. The other scenes keep their own ground. Training always builds the teacher grid. |
| Viewer | Browser (Viser) or a local MuJoCo window. Play prints a viewer link in the log when Viser starts. |
| Env instances | Parallel environments for training. Default 1024. Limit 16384. |
| Play robots | Parallel environments for playback. Default 1. |
| Training step | PPO updates for this launch. Default 1000. Limit 100000. |
| Processor | Automatic, GPU, or CPU. |
| Start training | Privileged teacher. The page sends `role: teacher`. |
| Play | `scripts/play.py` on the selected checkpoint and scene. |
| Evaluate | Headless `scripts/eval_teacher.py` on the selected checkpoint (16 environments, 4 episodes). |
| Debug actions | One robot on the teacher grid from the Terrain tab, including stair height. Sliders drive the raw actions of the armed action space. Command delay and reset randomization stay off. |
| Abort | Stops the current child. |

`logs/panel/launch.json` remembers the last environment count, update count, processor, and the run suffix typed in the panel. The suffix is saved as it is typed, so closing and reopening the page keeps that name.

## 3. Command line

`uv sync` creates `.venv` and installs `walter_rl`, `mjlab`, `rsl-rl-lib`, `tensorboard`, and `websockets`. CUDA and CPU PyTorch indexes are declared as optional extras on `mjlab` (`cu128` and `cpu`). The root project does not select either extra; the lockfile resolves the default `torch==2.14.0` wheel.

### Prerequisites

| Requirement | Version / notes |
| --- | --- |
| Python | `>=3.12,<3.14` (the checked-in environment uses **3.13**) |
| [uv](https://docs.astral.sh/uv/) | `uv_build>=0.12.1,<0.13` |
| Operating system | Linux is the supported path. mjlab sets `MUJOCO_GL=egl` on Linux before MuJoCo imports. |
| GPU | Optional NVIDIA GPU. Training selects `cuda:0` when `torch.cuda.is_available()`, otherwise `cpu`. |
| Viewer | A browser for `--viewer viser`, or a local display for `--viewer native`. |

Pinned simulation stack (from `mjlab/pyproject.toml`):

| Package | Pin |
| --- | --- |
| torch | `2.14.0` |
| mujoco | `~=3.11.0` |
| mujoco-warp | `~=3.11.0` |
| warp-lang | `>=1.14.0` |
| viser | `>=1.0.27` |
| mjviser | `>=0.0.14` |

RL packages from the root `pyproject.toml`:

| Package | Pin |
| --- | --- |
| rsl-rl-lib | `5.4.2` |
| tensorboard | `>=2.20.0` |
| tensordict | unpinned; the rsl-rl adapter packs observations as a `TensorDict` |
| websockets | `>=13`; the Viser joystick page streams twist commands over a WebSocket |
| mjlab | editable path source, version **1.6.0** in this tree |

### Train

The script defaults (`--num-envs 8`, `--max-iterations 2`) are a smoke test. Phase D begins at iteration 3000. The seed is 42. Training always builds the 10×10 teacher grid. Omit `--config` to keep the code defaults.

```bash
uv run python scripts/train.py --num-envs 1024 --max-iterations 3000
```

Logs go to `logs/rsl_rl/walter_fs_privileged_teacher/<YYYY-MM-DD_HH-MM>/`. `--run-name` replaces the clock suffix, as in `2026-11-20_name`. Checkpoints are `model_<iteration>.pt`, saved every 50 updates. Continue a run with `--resume`. `--max-iterations` counts additional updates, and the new files go in a fresh dated directory. Resume also advances the environment step counter so scheduled reward values and the column gate match the loaded iteration. Scheduled hyperparams follow that same iteration.

```bash
uv run python scripts/train.py \
  --resume logs/rsl_rl/walter_fs_privileged_teacher/<run>/model_1500.pt \
  --config logs/panel/active.json \
  --run-name continued \
  --max-iterations 1500
```

```bash
uv run tensorboard --logdir logs/rsl_rl
```

The panel starts that TensorBoard for you.

#### Training CLI

| Flag | Default | Meaning |
| --- | --- | --- |
| `--num-envs` | `8` | Parallel environments. The panel default is 1024. |
| `--max-iterations` | `2` | PPO updates. On `--resume`, this is the number of additional updates. The panel default is 1000. |
| `--lin-vel-x-min` / `--lin-vel-x-max` | `-1` / `1` | Forward command bounds, m/s, used when `--config` is omitted. Samples are uniform on that span. |
| `--ang-vel-z-min` / `--ang-vel-z-max` | `-1` / `1` | Yaw command bounds, rad/s, used when `--config` is omitted. 25% of moving resamples are still zero yaw. 15% of resamples have zero linear speed, and half of those keep a yaw rate. |
| `--device` | GPU if present | `cuda:0` or `cpu`. |
| `--log-root` | `logs/rsl_rl` | Directory for new runs. |
| `--resume` | none | Checkpoint file. Weights, optimizer, and the iteration counter are restored. Resume also writes scheduled rewards and the column gate for that iteration. A default layout may restore a legacy height scan via `apply_checkpoint_height_scan`. A custom layout must match `layout.json` beside the checkpoint. |
| `--config` | none | Panel overlay JSON. Applied after the scene is built. The panel passes `logs/panel/active.json`. |
| `--run-name` | clock time | Suffix after today's date. |
| `--skip-eval-video` | off | Skip the course clip recorded every 500 iterations. |

### Evaluate

Course clips are written during training (`eval_vids/model_<iteration>.mp4` when the iteration is a multiple of 500). To record one by hand:

```bash
uv run python scripts/eval_course.py \
  --checkpoint logs/rsl_rl/walter_fs_privileged_teacher/<run>/model_500.pt
```

Score a checkpoint on flat ground and on the round speed-bump column (rows 6 and 9 are pinned, along with a flat third of the environments). The script prints flat tracking error, bump crossing rate, mean absolute knee speed on flat versus bumps, and the rollover fraction. The panel Evaluate button runs this with the defaults below.

```bash
uv run python scripts/eval_teacher.py \
  --checkpoint logs/rsl_rl/walter_fs_privileged_teacher/<run>/model_3000.pt \
  --num-envs 16 --episodes 4
```

### Play

`--checkpoint` is required. The path must contain `walter_fs_privileged_teacher`. With `--task` omitted, the ground is the teacher grid (`teacher`), using the armed Terrain tab: columns, forward-speed and yaw-rate ceilings, bump, wave amplitude and scale, stair, and cube shape, and tile size. Playback keeps three difficulty rows from that curriculum: the easiest, the middle, and the hardest. Each of those rows uses the difficulty it had in the full grid, so the middle row is not rescaled. An even row count has two center rows; playback keeps the higher one. A reset still picks a random row of the three. Pass another scene name to keep the policy and change the ground. When the run folder has `overlay.json`, playback rebuilds that policy shape. On every scene except course, the twist command uses the armed Simulation tab: forward-speed range, yaw-rate range, command interval, standing fraction, standing yaw fraction, heading fraction, and forward fraction. Heading commands stay off, so heading fraction does not change the draw. The Viser reward bars use the armed panel weights. A scheduled reward starts at its iteration-0 knot. Viser prints a local URL when the server starts. The panel surfaces that URL as Open viewer. The Viser Twist folder can enable a browser joystick or gamepad. That page is served at `http://localhost:8091` and streams stick values on port 8092. IJKL and the sliders still work if those ports are busy.

```bash
uv run python scripts/play.py \
  --checkpoint logs/rsl_rl/walter_fs_privileged_teacher/<run>/model_3000.pt
uv run python scripts/play.py --task flat \
  --checkpoint logs/rsl_rl/walter_fs_privileged_teacher/<run>/model_3000.pt
```

#### Playback CLI

| Flag | Default | Meaning |
| --- | --- | --- |
| `--checkpoint` | required | A `model_*.pt` file from a `walter_fs_privileged_teacher` run. |
| `--task` | `teacher` when omitted | `flat`, `rough`, `rough-test`, `stairs`, `teacher`, `course`. |
| `--num-envs` | `1` | Parallel environments. |
| `--viewer` | `viser` | `viser` (browser) or `native` (MuJoCo passive viewer). |

| Task | Scene |
| --- | --- |
| `flat` | Infinite plane. |
| `rough` | Rough training mix. Stairs run from 0.06 m to 0.22 m over 10 rows, plus slopes, waves, noise, and a cube column. |
| `rough-test` | Shared rough mix on every third difficulty row, with stair step heights scaled by 1.5. |
| `stairs` | Flat (15%) plus pyramid and inverse-pyramid stairs (6–18 cm). |
| `teacher` | The armed teacher grid. At the panel defaults this is 8 m by 8 m and 10 rows: flat, waves, round and square bumps, both stair pyramids, terraces, rough, cubes, and barriers. |
| `course` | One lane: flat run-up, 10 cm waves, a box bump two wheel radii tall (22 cm), then four stair risers of the same height up and back down. Playback commands 1 m/s straight ahead. |

Play mode (`play=True`) uses a very long episode, disables observation noise and pushes, and turns the terrain curriculum off. The teacher play config also randomizes the tile on reset. Leaving the spawn tile does not reset during playback.

### Push preview

`scripts/play_pushes.py` loads the newest privileged-teacher checkpoint, stands it on flat ground, and applies the armed Randomization push limits one at a time. Each second of simulation, the next limit is added in the torso frame: the minimum, then the maximum, for x, y, z, roll, pitch, and yaw. An axis whose range is zero is skipped. Friction, mass, center of mass, effort, and command delay stay nominal. The terminal and the Viser status line name the kick. Training still samples every axis together, in the world frame, every 1 to 3 seconds. `--checkpoint` selects a file. Omitted, the newest run's highest `model_*.pt` is used.

```bash
uv run python scripts/play_pushes.py
```

## 4. Defaults

There is no `.env` file. The numbers below are what the builders use when training is launched without `--config`. The panel copies them into `logs/panel/active.json` and can change any of them. Two environment variables are read by mjlab.

PPO settings live in `src/walter_rl/rl/ppo.py`. The teacher uses 50 steps per environment (`STEPS_PER_ITER` in `teacher_schedule.py`), entropy coefficient `0.005`, discount `0.99`, GAE lambda `0.95`, a Gaussian actor, actor and critic widths `(512, 256, 128)`, and `PrivilegedTeacherModel` (`latent_dim` 32, encoder `(256, 128)`). Training uses 5 epochs, 4 minibatches, adaptive Adam at `1e-3`, and clip `0.2`. The actor is `PerActionGaussianDistribution`. Initial standard deviations are 0.3 for the four hips, 0.4 for the four knees, 0.5 for tumble, 0.3 for the waist, and 0.25 for the two wheels. Floors are 0.05, 0.05, 0.15, 0.05, and 0.05 in that order. The Hyperparams tab sets each floor under its initial standard deviation. The 10-D controller drops tumble and the waist, and uses the knee numbers for knee velocity. The 11-D and 11-D+ controllers drop the waist. Each learned std is clamped at its floor before the policy loss and the KL schedule. The logger is TensorBoard. Each iteration logs the mean action standard deviation and one scalar per action under `Policy/action_std`, named like the Actions sliders.

### Privileged teacher

`walter_fs_privileged_teacher_env_cfg` builds the scene. Physics is 5 ms with decimation 4, so the policy runs at 50 Hz. On the 11-D, 11-D+, and 10-D controllers the waist is held at zero by a joint equality.

Actions, in order. This table is the default 11-D controller:

| Slice | Command |
| --- | --- |
| `[0:4]` | Hip position, scale ±70 deg, position PD. The target is clipped to outward splay: front hips ≤ 0 and rear hips ≥ 0, inside the ±70° stop. Hip stiffness is 800 N·m/rad and hip damping is 100 N·m·s/rad so wheel torque does not fold a thigh. |
| `[4:8]` | Knee pose. Each action is clipped to `[0, 1]`. 0 is horizontal, 1 lifts whichever wheel is currently forward. After a half-turn tumble the other wheel of the pair is forward, so the shin turns the other way and still lifts the front wheel. Front-left and back-right knee axes point along -Y, so the first-half lift is a positive joint angle on those two. Knee stiffness is 80 N·m/rad. |
| `[8]` | Knee tumble. Above the knee tumble threshold (1 by default), every knee spins at `(raw - threshold) * 6` rad/s and the sin pose is ignored. When the action falls through that threshold, each knee keeps turning forward at 3 rad/s while `hip + knee` is still more than 1 rad short of that knee's commanded angle. Within 1 rad of the command, anywhere past it, or within 1 rad of the command plus 180°, the coast ends and the sin pose locks, so a late sample cannot take another turn. Knee damping is 40 N·m·s/rad. The Simulation tab sets the threshold. |
| `[9:11]` | Wheel velocity, one command for the four left axles and one for the four right. Scale is 30 rad/s per unit action. Locked bump tiles write a zero velocity target. |

The Simulation tab can select 11-D+ instead of that default. The action vector matches the table above, except each hip commands both sides of straight down and is clipped only by the ±70° stop. Knee action still lifts the current forward wheel after a half-turn tumble. Above the tumble threshold, one world shin angle advances at `(raw - 1) * 6` rad/s and the knee position servo holds every shin on it, so the four knees stay aligned while they rotate. The knee rate command cancels hip motion. Falling back through the threshold still coasts each knee into its own pose at 3 rad/s.

The Simulation tab can select a 10-D controller instead of that default. It keeps the same hips and the same side-coupled wheels, and it drops the sin pose and the tumble action:

| Slice | Command |
| --- | --- |
| `[0:4]` | Hip position, same scale, outward clip, and position PD as the 11-D controller. |
| `[4:8]` | Knee angular velocity in the joint frame, with no axis flip. Action 1 commands 6 rad/s. Knee stiffness is 0 so the position loop does not fight the velocity target. Knee damping stays 40 N·m·s/rad. |
| `[8:10]` | Wheel velocity, the same two side-coupled commands. Scale is 30 rad/s per unit action. |

The Simulation tab can select a 12-D controller instead. It is the 11-D+ plant with the waist equality removed and one position command inserted before the wheels:

| Slice | Command |
| --- | --- |
| `[0:9]` | Same hip and knee sin pose as the 11-D controller, including the outward hip clip. The tumble is the 11-D+ shared shin angle. |
| `[9]` | Waist position. 0 keeps the front body in line with the rear. ±1 twists it ±π/4 rad, and the target is clipped to that range. Stiffness is 800 N·m/rad and damping is 80 N·m·s/rad. The hard stop sits outside ±π/4 so the soft limit, not the constraint, meets the command. |
| `[10:12]` | Wheel velocity, the same two side-coupled commands. |

The actor and the critic both read the clean group `proprio`. `privileged` is clean as well:

| Group | Terms |
| --- | --- |
| `proprio` | twist command, sine and cosine of the heading error, projected gravity, IMU gyro, hip position, knee sin/cos, hip/knee/wheel joint velocity, motor torque divided by rated torque, last action. The heading pair is `(sin e, cos e)` from the integrated yaw reference, and `(0, 1)` when the body is near vertical. Joint position is off unless the panel turns it on. Gyro, joint velocity, torque, and last action each keep a 0.4 s history (21 samples at 50 Hz, oldest first). Projected gravity is the rear torso on the locked-waist controllers. The 12-D controller reads it on the front torso, inserts waist position and waist velocity, with that same velocity history, just before the last action, and adds the waist torque scaled by its effort limit. |
| `privileged` | body linear velocity, forward height scan, eight wheel-ground contact flags, eight contact forces divided by `101.46 * 9.81` N, and a 6-D physics vector (friction, mass scale, COM x/y/z, effort scale) |

The height scan is yaw-aligned on `back_torso`, 1.3 m by 0.6 m at 0.05 m spacing. Rays start 0.6 m above that origin along yaw Z, so a bump taller than the torso is still hit from above and pitch does not slide the grid across the ground. Heights stay relative to the torso and are clipped to ±1 m. The grid is centered on the front body, so changing the length moves the front and rear edges together. An older checkpoint that expects the 1.0 m by 0.6 m grid is swapped in by `apply_checkpoint_height_scan` when the overlay still has the default layout.

Reward weights:

| Term | Weight |
| --- | --- |
| Forward tracking | `2.0` |
| Yaw tracking | `1.5` |
| Heading error | `-1.0` |
| Combined tracking | `2.0` |
| Nominal ride height | `0.2` |
| Upright | `-1.0` |
| Backward pitch | `-4.0` |
| Wheel contact | `1.5` |
| Wheel-wheel collision | `-1.0` |
| Cost of transport | `0` under Effort and smoothness; the default ramp schedules `0` → `-0.25` (the term returns the positive cost, so a negative weight penalizes it) |
| Action rate | `-0.1` |
| Tumble action rate | `-0.1` |
| Motor torque | `-1.0e-4` |
| Roll and pitch rate | `-0.01` |
| Torso contact | `-0.5` |
| Wheel slip while in contact | `-0.5` |
| Body roll | `-2.0` |
| Tumble climb | `0.15` |
| Predictive tumble | `0.15` |
| Climb progress | `2.0` |
| Hip pose | `-0.5` |
| Hip inward | `-0.5` |
| Shin level | `-0.1` |
| Flat tumble | `-0.5` |
| Tumble switch | `-0.5` |
| Tumble wheel speed | `-0.5` |
| Stand still | `-0.1` |
| Stuck | `-10.0` |
| Reverse hacking | `-2.0` |

Forward tracking compares the forward command to ground speed along an integrated heading. That reference starts at the robot's yaw when a command is sampled and then advances by the commanded yaw rate each step, so with no yaw command it holds still. A 90° swerve drops the kernel for as long as the robot stays turned. Heading error returns `1 - cos` of the wrapped difference between the robot's yaw and that reference: 0 when aligned, 1 at 90°, and 2 when reversed. Near vertical, where yaw is undefined, it returns 0. The weight supplies the sign. Combined tracking returns the product of the forward and yaw kernels, so a miss on either command drives the bonus toward zero. A stopped body under a forward command with a matched yaw rate stays near zero. A correct standstill, both commands zero and the body stopped, returns 1 before the weight. The two widths match the forward and yaw kernels.

Upright is `1 + g_z` on the torso: `0` when level, `1` on its side, and `2` inverted. The locked-waist controllers read that on `back_torso`. The 12-D controller reads it on `front_torso`. Body roll is the squared roll of that same torso. Backward pitch is the squared nose-up pitch of `back_torso` past π/6 rad (30°). Pitch is `atan2(-g_x, -g_z)`, so nose-down pitch and nose-up pitch inside the deadzone return 0. The term is 0 except while the knees are tumbling on stairs, the terrace, a speed bump, or a barrier. A missing tumble action, including the 10-D controller, returns 0. Wheel contact is the fraction of the eight wheels on the ground. Torso contact is `min(1, (F / 25 N)²)`. Tumble climb returns the raw tumble action, capped at the knee tumble threshold (1 by default), when the column is stairs, the terrace, a speed bump, or a barrier, the forward command is above 0.2 m/s, and body forward speed is below 0.15 m/s. Every other state returns 0. With no knee tumble term, including the 10-D controller, the term stays registered and returns 0. Predictive tumble returns the raw tumble action, capped at 2, minus the knee tumble threshold (1 by default), when the forward command is at least 0.2 m/s and the privileged height scan contains an upward step of at least two thirds of a wheel radius between forward-adjacent rays ahead of the torso. The return is 0 at the threshold, positive above it, and negative below it. On the 10-D controller each raw knee action is multiplied by its joint-axis sign so a forward tumble is positive, capped at 2, and averaged. The mean is 0 at zero, positive for a forward tumble, and negative for an anti-tumble. Front-left and back-right need a negative action. The knee tumble threshold is not subtracted. It returns 0 for a downward or shorter step, a step already behind the torso, a missing scan, or a controller with neither a tumble action nor knee velocity. Climb progress returns ``1 - exp(-x / 0.4)`` while the raw tumble action is above the knee tumble threshold (1 by default, the Simulation tab value) on a speed bump, a barrier, inverse stairs, the terrace, or the cube field, the forward command is positive, and a forward-adjacent pair in the privileged height scan, limited to the robot planform plus one scan cell, rises by at least one wheel radius (0.11 m). At or below that threshold, including while the knees are still coasting, it returns 0. A drop in that window returns 0. A stair farther ahead does not count. The term is about 0.6 at 0.4 m/s and ceilings just under 1, so tumbling faster than about 1 m/s adds almost nothing. The weight scales that ceiling. ``x`` is ground speed along the integrated heading reference, with backward motion and vertical speed left out. The reference holds when yaw is uncommanded, so a swerve off that heading does not count. Pyramid stairs, which the robot drives down, return 0, as do flat, waves, rough, a shorter rise, a missing scan, and a missing tumble action. Hip pose is the mean squared hip angle from the thigh-down T-pose. The Terrain tab lists this reward with a scale of 0 on every column, so the penalty stays off until that scale is raised. The return is 0 while the tumble action is above the spin threshold. A missing tumble action, including the 10-D controller, keeps the scaled penalty. A missing terrain grid leaves the scale at 1. Hip inward is the mean squared inward hip angle. Outward splay and a vertical thigh return 0. Front hips count a positive angle as inward, and rear hips count a negative angle as inward. Shin level is the mean squared tilt of `hip + axis_sign * knee` from horizontal. The tilt is `asin` of the sine of that angle, so it is 0 when the shin is parallel to the ground and peaks at a vertical shin. A half turn swaps the wheels and stays at 0. Front-left and back-right knees use `axis_sign` −1. A knee that cancels its hip leaves the shin horizontal at any hip angle. The same column scale and tumble exemption apply. The Terrain tab can add a scale for any other reward. Removing a listed reward leaves that term unscaled. Action rate is the sum of squared changes in the raw action, leaving out the tumble column. The 10-D controller has no tumble column, so every action counts. Tumble action rate returns the squared change in the raw tumble action, and 0 when that action is absent, including on the 10-D controller. Flat tumble returns the absolute tumble action on every terrain when that action is above the knee tumble threshold (1 by default, the Simulation tab value) and the privileged height scan, limited to the robot planform plus one scan cell and three scan cells farther forward, does not contain a surface at least one wheel radius (0.11 m) above its lowest hit in that window. At or below the threshold the knees are not spinning and the term is 0. A stair beyond those three cells does not count, and a missing scan counts as nothing tall. The wave column ignores the scan and returns the absolute tumble action once the action is above the threshold. A tall object in that window on any other terrain returns 0. A missing tumble action returns 0. Tumble switch returns 1 when the raw tumble action crosses the knee tumble threshold (1 by default) and 0 when it stays on the same side of that threshold, so a noisy action that crosses every step pays every step and a committed crossing pays once. A missing tumble action, including the 10-D controller, returns 0. Tumble wheel speed returns `1 - exp(-mean(u²) / 10²)` while the raw tumble action is above that same threshold, where `u` is the processed left and right wheel velocity command in rad/s, and returns 0 at or below that threshold, when the tumble action is missing, or when the wheel action is missing. Stand still returns the sum of absolute raw actions while the linear and yaw commands are both zero. A yaw-in-place command returns 0. Stuck returns 1 when the forward command is above 0.2 m/s and body-frame forward speed is below 0.1 m/s, including when the body is moving backward, and 0 otherwise. Reverse hacking returns the ground speed along the integrated heading that opposes the forward command, in m/s. A forward command returns the backward component, and a reverse command returns the forward component. Speed with the command, a command inside the stand-still band, and a missing command return 0.

`mechanical_power` and `cost_of_transport_metric` are logged as metrics and are not added into the return. `hip_inward` and `body_roll_l2` are logged as metrics and also enter the return through their reward weights. Cost of transport is `P_mech / (m g max(||v_cmd_xy||, 0.1))`.

The default overlay schedules only cost of transport, on knots `(0, 0)`, `(300, 0)`, `(1500, -0.1)`, and `(3000, -0.25)`. That ramp overrides the static Rewards-tab weight while the term stays listed. The Curriculum tab can add other reward weights and scalar params, plus hyperparams other than steps per environment, the network widths, and the initial action standard deviations. A ramp has 2 to 8 points, is linear between them, and holds the last value. The matching row shows a CURRICULUM badge and does not use its own number. Removing the ramp restores that number. An older overlay that still has `curriculum.knots` is read as this cost-of-transport ramp. Reward ramps update every environment step. Hyperparam ramps update at the start of each PPO update.

Phase A overwrites each environment's terrain column with flat or wave and restores the assigned column once, at iteration 300. Bump, barrier, and stair spawns are yawed along tile +x so the robot meets the features head-on. Barriers open with the speed-bump gate.

A new twist command is drawn at reset and again after a wait drawn uniformly from 10 to 15 seconds. The Simulation tab sets that window. The course lane draws once and holds 1 m/s.

Each column has a forward-command ceiling and a yaw-command ceiling on the right, and a scale for each reward listed on the Terrain tab to their left. The ceiling defaults are 1 m/s and 1 rad/s, the same as the command ranges, so they do not change the draw. A lower ceiling keeps that column's samples inside ±that limit, still uniform on the cut window. Standing turns use the yaw ceiling. A column change between resamples clamps the live forward command and the live yaw command on the next step. Hip pose and shin level start listed at scale 0. A newly added reward starts at scale 1. A listed scale multiplies that reward on the column. Tumbling zeros the hip-pose and shin-level penalties on every column. An older overlay that still has `t_pose_reward_scale` is read as those two reward scales.

### Environment variables

| Variable | Default | Effect |
| --- | --- | --- |
| `MUJOCO_GL` | `egl` on Linux | Rendering backend. mjlab sets this before MuJoCo imports. Use `osmesa` on machines without EGL, or `glfw` for a windowed GL context. |
| `MJLAB_WARP_QUIET` | unset (`0`) | Set to `1`, `true`, or `yes` to hide Warp kernel compile logs. |

## 5. Layout

```text
walter-teacher-student/
├── pyproject.toml
├── uv.lock
├── README.md
├── SIMULATION.md
├── scripts/
│   ├── train.py
│   ├── play.py
│   ├── play_pushes.py
│   ├── panel.py
│   ├── eval_teacher.py
│   ├── eval_course.py
│   ├── debug_actions.py
│   ├── bench_teacher.py
│   ├── print_action_std.py
│   ├── diagnose_train.py
│   ├── check_teacher_schedule.py
│   ├── check_panel_config.py
│   ├── check_knee_velocity.py
│   └── check_browser_twist.py
├── src/walter_rl/
│   ├── assets/
│   │   ├── motor_models/
│   │   └── walter_fs/
│   ├── panel/
│   │   ├── index.html
│   │   ├── server.py
│   │   ├── overlay.py
│   │   ├── commands.py
│   │   ├── jobs.py
│   │   ├── catalog.py
│   │   ├── reward_curve.py
│   │   └── tensorboard_sidecar.py
│   ├── rl/
│   │   ├── privileged_actor.py
│   │   ├── action_std.py
│   │   ├── action_noise.py
│   │   ├── vecenv.py
│   │   ├── ppo.py
│   │   ├── checkpoint_kind.py
│   │   └── checkpoint_policy.py
│   ├── tasks/velocity/
│   │   ├── mdp/
│   │   │   ├── teacher_schedule.py
│   │   │   ├── knee_actions.py
│   │   │   ├── waist_action.py
│   │   │   ├── velocity_command.py
│   │   │   ├── speed_bump.py
│   │   │   ├── terrace_stairs.py
│   │   │   ├── barriers.py
│   │   │   ├── course.py
│   │   │   ├── wheel_lock.py
│   │   │   ├── curriculums.py
│   │   │   ├── rewards.py
│   │   │   └── observations.py
│   │   └── config/walter_fs/
│   │       ├── action_spaces.py
│   │       └── env_cfgs.py
│   └── viewer/
│       ├── browser_twist_input.py
│       └── joystick_page.html
├── logs/rsl_rl/          # PPO checkpoints and TensorBoard (gitignored)
├── logs/panel/           # armed overlay, launch memory, presets (gitignored)
└── mjlab/
```

`.venv/` is the local uv environment and is omitted above.

- **`scripts/train.py`** — Privileged PPO. Applies `--config` when given and writes scheduled hyperparams at each update. Hooks course clips every 500 iterations. Writes `overlay.json` and `layout.json` into the run folder, and logs each action's standard deviation to TensorBoard.
- **`scripts/play.py`** — Privileged checkpoint on a chosen scene. The teacher scene uses the armed Terrain tab and keeps the easiest, middle, and hardest rows. Restores the run overlay when `overlay.json` is present, and installs that checkpoint's action space before the actor loads.
- **`scripts/play_pushes.py`** — Newest privileged checkpoint, standing on flat ground. Cycles the armed push limits one per second so each panel value can be watched.
- **`scripts/eval_teacher.py`** — Headless roll. Prints flat tracking, bump crossings, knee speed, and rollovers.
- **`scripts/eval_course.py`** — Records a short `course` clip of five robots.
- **`scripts/debug_actions.py`** — One robot on the teacher grid from the Terrain tab. Sliders drive the armed action space. The panel Debug actions button launches it.
- **`scripts/bench_teacher.py`** — Seeded rollout fingerprint, step timing, and an in-process parity check of the teacher step.
- **`scripts/print_action_std.py`** — Prints the Gaussian standard deviation of each action from a privileged-teacher checkpoint. Training already writes the same series to TensorBoard.
- **`scripts/panel.py`** — Browser panel on port 8765, plus TensorBoard on port 6006. One child process at a time.
- **`scripts/diagnose_train.py`** — One-step profile of contacts, sensors, and the train-step split.
- **`scripts/check_teacher_schedule.py`** — Asserts the cost-of-transport knots `(0, 0)`, `(1500, -0.1)`, `(3000, -0.25)` and a sample of the fallback speed-bump heights.
- **`scripts/check_panel_config.py`** — Asserts the overlay defaults match the builders, that one edit does not leak into another field, that a legacy `curriculum.knots` list becomes a cost-of-transport ramp, that the 10-D action space installs knee velocity without moving a reward, and that 11-D+ and 12-D install their plants.
- **`scripts/check_knee_velocity.py`** — Smoke test that a knee can spin continuously on a round speed bump while wheels are velocity-locked.
- **`scripts/check_browser_twist.py`** — Asserts joystick deadzone shaping, the dead-man timeout, and that the teacher twist command uses the browser input class.
- **`src/walter_rl/panel/overlay.py`** — Field schema, preset files, and the function that writes an overlay onto a fresh teacher config.
- **`src/walter_rl/panel/jobs.py`** — Single job supervisor and the reward series shown on the page.
- **`src/walter_rl/rl/privileged_actor.py`** — `PrivilegedTeacherModel`. Separate running normalizers, ELU encoder to 32-D, then the policy MLP.
- **`src/walter_rl/rl/action_std.py`** — Names each action and writes its Gaussian standard deviation. Training logs that series; `print_action_std.py` prints it from a checkpoint.
- **`src/walter_rl/rl/action_noise.py`** — `PerActionGaussianDistribution`. Each action group has its own initial std and floor.
- **`src/walter_rl/rl/ppo.py`** — `privileged_teacher_ppo_runner_cfg`.
- **`src/walter_rl/rl/vecenv.py`** — rsl-rl 5.4 adapter.
- **`src/walter_rl/tasks/velocity/mdp/teacher_schedule.py`** — Phase bounds, `knot_value`, `cot_weight`, and `terrain_columns_unlocked`. `STEPS_PER_ITER` is 50.
- **`src/walter_rl/tasks/velocity/mdp/knee_actions.py`** — Knee sin pose and the shared tumble speed.
- **`src/walter_rl/tasks/velocity/mdp/waist_action.py`** — 12-D waist position, scaled to ±π/4 rad.
- **`src/walter_rl/tasks/velocity/mdp/velocity_command.py`** — Teacher twist command, including the Viser browser joystick.
- **`src/walter_rl/viewer/browser_twist_input.py`** — HTTP joystick page and WebSocket stick stream for Viser play.
- **`src/walter_rl/tasks/velocity/mdp/terrace_stairs.py`** — Repeating stair flights and landings for the terrace column.
- **`src/walter_rl/tasks/velocity/mdp/barriers.py`** — One 1 m deep barrier per row for the barriers column.
- **`src/walter_rl/tasks/velocity/mdp/wheel_lock.py`** — Left and right wheel commands broadcast to the eight axles.
- **`src/walter_rl/tasks/velocity/config/walter_fs/action_spaces.py`** — Named teacher action spaces. `sin_tumble` is the 11-D default. `sin_tumble_plus` is the 11-D+ shared-angle tumble, with hips commanded on both sides of straight down. `knee_velocity` is the 10-D knee-velocity controller. `waist` is the 12-D waist controller.
- **`src/walter_rl/tasks/velocity/config/walter_fs/env_cfgs.py`** — `walter_fs_privileged_teacher_env_cfg`, plus the scene, reward, and observation builders it uses.
- **`src/walter_rl/assets/walter_fs/waist.py`** — Waist equality for the locked schemes, the 12-D position servo, and the hip servo used by the teacher plant.
- **`src/walter_rl/assets/`** — MJCF and CubeMars motor models. Motor curves are in [`src/walter_rl/assets/motor_models/README.md`](src/walter_rl/assets/motor_models/README.md).
- **`mjlab/`** — Vendored simulation library (version 1.6.0).

## 6. Developer notes

The privileged teacher starts from the rough velocity scene, then replaces terrain, sensors, observations, rewards, events, curriculum, and the knee and wheel actions. `OnPolicyRunner` builds `PrivilegedTeacherModel` from the actor class string `walter_rl.rl.privileged_actor:PrivilegedTeacherModel`. Observation groups are `actor: [proprio, privileged]` and `critic: [proprio, privileged]`.

A short check and a short train:

```bash
uv sync
uv run python scripts/check_teacher_schedule.py
uv run python scripts/check_panel_config.py
uv run python scripts/check_browser_twist.py
uv run python scripts/train.py --num-envs 8 --max-iterations 2
```

`uv sync` installs both packages in editable mode (`walter_rl` from `src/`, `mjlab` from `mjlab/`). Warp compiles kernels on first launch; set `MJLAB_WARP_QUIET=1` to suppress that log.

This repository has no `tests/` directory. `check_teacher_schedule.py` exits non-zero when a cost-of-transport knot or a listed fallback bump height is wrong. `check_panel_config.py` exits non-zero when a panel default drifts from the builders. `check_knee_velocity.py` builds one environment and checks that a knee can wind through more than one turn. `check_browser_twist.py` exits non-zero when joystick shaping, the dead-man timeout, or the teacher twist command class is wrong. `eval_teacher.py` is an evaluation script, not a unit test.

Student PPO is not implemented in `scripts/train.py` or the panel yet. The documented robot mass in the asset note is **103.73 kg**. The privileged contact-force channel uses **101.46 kg** so that channel does not move when the asset mass changes.

No `LICENSE` file is present. Do not commit `logs/`, `.venv/`, or compiled `__pycache__` artifacts.
