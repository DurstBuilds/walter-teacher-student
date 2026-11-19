# walter-teacher-student

![License](https://img.shields.io/badge/License-Unspecified-lightgrey)
![Build Status](https://img.shields.io/badge/Build-In_Progress-lightgrey)
![Version](https://img.shields.io/badge/Version-0.1.0-blue)

## 1. Introduction

**walter-teacher-student** trains locomotion policies for the full-scale WaLTER robot. WaLTER is a wheeled-leg platform: four hip joints, four continuous knee joints, eight driven wheels, and a waist (`head_joint`) held at zero. The package name is `walter_rl` **0.1.0**. This checkout is the teacher-student stack: a privileged PPO teacher that acts on the 16-D plant, and a 17-D student environment that is scored against a scan-conditioned full-body PD target.

The teacher is the only training path: `scripts/train.py` exits unless you pass `--teacher`. Training ignores `--task` and always builds one 8-column by 10-row curriculum (flat, waves, round and square speed bumps, stairs, rough, and a cube grid). Playback of that checkpoint uses `--task`: `teacher` is this grid, and `flat`, `rough`, `rough-test`, `stairs`, and `course` keep the same policy observation on those scenes. The actor is a Gaussian policy. Noisy proprioception goes straight into the policy MLP. A separate encoder compresses a privileged vector (body velocity, a forward height scan, wheel contact, and physics scales) to a 32-D latent and concatenates it with proprioception. The critic reads clean proprioception plus the raw privileged vector. A cost-of-transport penalty and the terrain-column gate follow a four-phase schedule that finishes at iteration 3000.

The student lives in `TeacherStudentEnv`. It outputs 17 numbers (four hips, eight wheels, a `drive_state`, and four knee positions) and decodes them into the 16-D plant command. Before each physics step the environment stores the PD action from the state the student saw: the reactive PD on a closed forward-scan gate, and that same command with tumble forced on when the gate is open. Student PPO is not wired in `scripts/train.py` yet (the panel shows the slot but rejects the request). Playback, cell clips, `scripts/check_teacher_reward.py`, and manual env construction do exercise the 17-D student. Legacy state-machine checkpoints and `scripts/eval_state_machine.py` still exist in the tree, but the state-machine scene configs were removed from `env_cfgs.py` and `play.py` no longer loads those checkpoints.

How an MJCF file becomes a joint torque is in [`SIMULATION.md`](SIMULATION.md). Masses and link lengths are in [`src/walter_rl/assets/walter_fs/README.md`](src/walter_rl/assets/walter_fs/README.md).

### Key Features

- Privileged teacher (`--teacher`) at 10 Hz. Plant action is hip position, relative knee position, and wheel velocity. Actor MLP 512/256/128 with a privileged encoder 256/128 → 32. Critic MLP 512/256/128. Gaussian actor, 10 steps per environment per update (1 s). Discount `0.99**5` and GAE lambda `0.95**5`.
- Curriculum grid of eight terrains and ten rows, 8 m tiles, spawn on row 0. Speed-bump rows run from `0.2 R` to `2.5 R` with wheel radius `R = 0.11` m. Stair columns use 0.06–0.22 m steps. Bump columns promote only after the body passes a bump center.
- Phase schedule in `teacher_schedule.py`. Phase A is iterations `[0, 300)`: cost-of-transport weight 0, resets locked to flat and wave. Phase B is `[300, 1500)`: weight ramps 0 → 0.05 and columns unlock at 300. Phase C is `[1500, 3000)`: weight ramps 0.05 → 0.1. Phase D holds 0.1 from iteration 3000.
- Domain randomization on the teacher: wheel friction `[0.4, 1.2]`, back-torso mass scale `[0.8, 1.2]`, motor effort scale `[0.8, 1.2]`, and actuator command lag of 0–4 steps.
- 17-D student environment. `drive_state` inside ±0.5 keeps the knee position commands. Outside that band every knee integrates one shared reference at `drive_state * 3` rad/s, clamped to ±5 rad/s. Match reward weight is `TRACK_TEACHER_WEIGHT = 1` (kernel in `[0, 1]`).
- Classical full-body PD playback and a smooth-tumble variant that holds hip height level while the knees spin.
- During privileged training, every 500 iterations `scripts/eval_course.py` records a 15 s `course` clip under `eval_vids/` in the run folder. Training pauses until the GPU is free again.
- rsl-rl 5.4 `OnPolicyRunner`, TensorBoard logs under `logs/rsl_rl/`, and a localhost panel that runs one play or train process.
- Checked-in full-scale MJCF (`walter_fs.xml`), with generator motors stripped and CubeMars DC motor actuators attached.

## 2. User Manual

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
| mjlab | editable path source, version **1.6.0** in this tree |

### Installation

Clone the repository and sync the lockfile. `walter_rl` depends on the vendored `mjlab` tree as an editable path source.

```bash
git clone https://github.com/DurstBuilds/walter-teacher-student.git
cd walter-teacher-student
uv python install 3.13
uv sync
```

`uv sync` creates `.venv` and installs `walter_rl`, `mjlab`, `rsl-rl-lib`, and `tensorboard`. CUDA and CPU PyTorch indexes are declared as optional extras on `mjlab` (`cu128` and `cpu`). The root project does not select either extra; the lockfile resolves the default `torch==2.14.0` wheel.

### Quick Start / Usage

Train the privileged teacher through the cost-of-transport schedule. `--teacher` is required. The script defaults (`--num-envs 8`, `--max-iterations 2`) are a smoke test. Phase D begins at iteration 3000. The seed is 42. `--task` is ignored on this path.

```bash
uv run python scripts/train.py --teacher --num-envs 1024 --max-iterations 3000
```

Logs go to `logs/rsl_rl/walter_fs_privileged_teacher/<timestamp>/`. Checkpoints are `model_<iteration>.pt`, saved every 50 updates. Continue a run with `--resume`. `--max-iterations` counts additional updates, and the new files go in a fresh timestamp directory. Resume also advances the environment step counter so the cost-of-transport weight and the column gate match the loaded iteration.

```bash
uv run python scripts/train.py --teacher \
  --resume logs/rsl_rl/walter_fs_privileged_teacher/<run>/model_1500.pt \
  --max-iterations 1500
```

Scalars land in the run directory:

```bash
uv run tensorboard --logdir logs/rsl_rl
```

Course progress videos are written automatically during training (`eval_vids/model_<iteration>.mp4` when the iteration is a multiple of 500). To record one by hand:

```bash
uv run python scripts/eval_course.py \
  --checkpoint logs/rsl_rl/walter_fs_privileged_teacher/<run>/model_500.pt
```

Score a teacher checkpoint on flat ground and on the round speed-bump column (rows 6 and 9 are pinned, along with a flat third of the environments). The script prints flat tracking error, bump crossing rate, mean absolute knee speed on flat versus bumps, and the rollover fraction.

```bash
uv run python scripts/eval_teacher.py \
  --checkpoint logs/rsl_rl/walter_fs_privileged_teacher/<run>/model_3000.pt \
  --num-envs 16 --episodes 4
```

Play that checkpoint. A path containing `walter_fs_privileged_teacher` loads the privileged policy. With `--task` omitted, the ground is the speed-bump grid (`teacher`). Pass another scene name to keep that policy and change the ground. Viser prints a local URL when the server starts.

```bash
uv run python scripts/play.py --policy checkpoint \
  --checkpoint logs/rsl_rl/walter_fs_privileged_teacher/<run>/model_3000.pt
uv run python scripts/play.py --policy checkpoint --task flat \
  --checkpoint logs/rsl_rl/walter_fs_privileged_teacher/<run>/model_3000.pt
```

Play the classical PD controller, or the smooth-tumble variant:

```bash
uv run python scripts/play.py --policy pd --task flat
uv run python scripts/play_pd.py --task flat
uv run python scripts/play_smooth_tumble.py --task rough --viewer viser
```

A path containing `walter_fs_teacher` and not `walter_fs_privileged_teacher` loads the 17-D student onto `TeacherStudentEnv`. `--teacher` on `play.py` forces that loader.

```bash
uv run python scripts/play.py --policy checkpoint --task rough-test \
  --checkpoint logs/rsl_rl/walter_fs_teacher_rough-test/<run>/model_600.pt
```

Record one rough-test cell for the PD teacher or a 17-D student checkpoint. The clip is 8 s at a 1 m/s forward command. PD playback sets `follow_teacher`. `--ablate-scan` zeros the front and rear height scans before the policy reads them.

```bash
uv run python scripts/eval_cells.py --controller pd --cell flat --difficulty medium
uv run python scripts/eval_cells.py --controller checkpoint --cell pyramid-stairs \
  --difficulty hard --checkpoint logs/rsl_rl/walter_fs_teacher/<run>/model_600.pt
```

The panel serves play and train controls on localhost and runs one child process at a time:

```bash
uv run python scripts/panel.py
```

Open `http://127.0.0.1:8765`. `--port` changes the port. The **Teacher policy** tab always launches privileged training (`--teacher`). The scene dropdown does not change that grid. **Student policy** is reserved for future student PPO. Privileged teacher runs list checkpoints newest first; resumed runs need a path under `walter_fs_privileged_teacher`.

Build a PD environment in Python when you do not want the viewer loop:

```python
from walter_rl.control.full_body_pd.env import make_pd_env
from walter_rl.control.full_body_pd.policy import FullBodyPdPolicy

env = make_pd_env("rough", play=True, num_envs=1)
policy = FullBodyPdPolicy(env)
action = policy(env.reset()[0])
env.close()
```

`policy` ignores the observation tensor. It reads the robot state and the `twist` command.

### Configuration

There is no `.env` file. Behavior comes from CLI flags, `gains.py`, and two environment variables read by mjlab.

#### Training CLI

| Flag | Default | Meaning |
| --- | --- | --- |
| `--teacher` | off (required) | Train the privileged 16-D teacher. Exits if omitted. Ignores `--task`. Logs under `walter_fs_privileged_teacher`. |
| `--task` | `flat` | Accepted for CLI parity with playback but unused while training the privileged teacher. |
| `--num-envs` | `8` | Parallel environments. The panel default is 1024. |
| `--max-iterations` | `2` | PPO updates. On `--resume`, this is the number of additional updates. |
| `--teacher-only-reward` | off | Rejected on the privileged path (legacy flag from the removed state-machine trainer). |
| `--lin-vel-x-min` / `--lin-vel-x-max` | `0.25` / `1.25` | Forward command bounds, m/s. Cube-root sampling still averages 1 m/s inside the default span. |
| `--ang-vel-z-min` / `--ang-vel-z-max` | `-1` / `1` | Yaw command bounds, rad/s. 75% of resamples are still zero, and 5% are a full stop. |
| `--device` | GPU if present | `cuda:0` or `cpu`. |
| `--log-root` | `logs/rsl_rl` | Directory for new runs. |
| `--resume` | none | Checkpoint file. Weights, optimizer, and the iteration counter are restored. A privileged resume also writes the schedule for that iteration and may restore height-scan settings via `apply_checkpoint_height_scan`. |

PPO settings live in `src/walter_rl/rl/ppo.py`. The privileged teacher uses 10 steps per environment (`STEPS_PER_ITER` in `teacher_schedule.py`, 1 s at 10 Hz), entropy coefficient `0.005`, discount `0.99**5` (about 0.951), GAE lambda `0.95**5` (about 0.774), a Gaussian actor, actor and critic widths `(512, 256, 128)`, and `PrivilegedTeacherModel` (`latent_dim` 32, encoder `(256, 128)`). The 17-D student config (`teacher_ppo_runner_cfg`) uses 64 steps, the same entropy, discount `0.99`, GAE `0.95`, and the narrower actor `(256, 128, 64)` with critic `(512, 256, 128)`. The state-machine runner uses 24 steps at 10 Hz, entropy `0.003`, discount `0.99`, GAE `0.95`, and a Beta actor on `[-1, 1]`. All three use 5 epochs, 4 minibatches, adaptive Adam at `1e-3`, and clip `0.2`. The logger is TensorBoard.

#### Privileged teacher

`walter_fs_privileged_teacher_env_cfg` builds the scene. Physics is 5 ms with decimation 20, so the policy runs at 10 Hz. The waist is welded. Knees are a velocity target; wheels are a velocity target.

The actor observation group `proprio` is noisy. `proprio_clean` is the same terms without noise, for the critic. `privileged` is clean and is not shown to a deployed student:

| Group | Terms |
| --- | --- |
| `proprio` / `proprio_clean` | twist command, projected gravity, IMU gyro, hip position, knee sin/cos, hip/knee/wheel joint velocity, motor torque divided by rated torque (actor noise ±0.01), last action |
| `privileged` | body linear velocity, forward height scan, eight wheel-ground contact flags, eight contact forces divided by `101.46 * 9.81` N, and a 6-D physics vector (friction, mass scale, COM x/y/z, effort scale) |

The height scan is yaw-aligned on `back_torso`, 1.3 m by 0.6 m at 0.05 m spacing. The front ray is 0.5 m past the nose and the rear ray sits just behind the rear face. Heights are clipped to ±1 m.

Reward weights on this scene:

| Term | Weight |
| --- | --- |
| Forward tracking | `2.0` |
| Yaw tracking | `1.0` |
| Upright | `-1.0` |
| Wheel contact | `1.0` |
| Wheel-wheel collision | `-1.0` |
| Cost of transport | scheduled `0` → `0.1` (the term itself returns the negative cost) |
| Action rate | `-0.01` |
| Motor torque | `-1.0e-4` |
| Roll and pitch rate | `-0.01` |
| Torso contact | `-1.0` |
| Wheel slip while in contact | `-0.05` |

Upright is `1 + g_z` on the torso: `0` when level, `1` on its side, and `2` inverted. Wheel contact is the fraction of the eight wheels on the ground, so eight of eight is `1` before the weight.

`mechanical_power` and `cost_of_transport_metric` are logged and are not added into the return. Cost of transport is `P_mech / (m g max(||v_cmd_xy||, 0.1))`.

Phase A overwrites each environment's terrain column with flat or wave and restores the assigned column once, at iteration 300. Bump and stair spawns are yawed along tile +x so the robot meets the features head-on.

#### Student environment

`TeacherStudentEnv` snapshots `FullBodyPdController.act()` before physics. On a closed forward-scan match gate the stored target is that reactive action. On an open gate the stored target is the same command with tumble forced on. Training steps the decoded student action. `follow_teacher` steps the stored 16-D target and skips the decode, which is how `eval_cells.py` plays the PD teacher.

The 17-D layout is hips `[0:4]`, wheels `[4:12]`, `drive_state` at index 12, knees `[13:17]`. `track_teacher` is an exponential match of the stored action at weight `1` and `std = 1`. `predictive_knee_tumble` pays `2.0` for knee spin when an upward step is still ahead. `drive_state_rate_l2` (`-0.05`) and `drive_state_outside_band` (`-0.2`) charge the raw `drive_state` sample. `reverse_drive` (`-5.0`) charges squared backward speed while the command is forward. `teacher_action_mse` is a metric, not a reward. Forward tracking (`2.0`) plus yaw tracking (`1.0`) stays above the match weight, which `scripts/check_teacher_reward.py` asserts.

Actor and critic on this scene see the state-machine scan layout: a front height grid on the head and a rear grid on the torso, each 1 m × 1 m. The previous-action term is the 17-D student command. Neither network gets the privileged critic extras.

#### Playback CLI

| Flag | Default | Choices / meaning |
| --- | --- | --- |
| `--policy` | `pd` | `play.py` only. `pd` or `checkpoint`. |
| `--checkpoint` | none | Required with `--policy checkpoint`. A `model_*.pt` file from an rsl-rl run. |
| `--teacher` | off | `play.py` only. Force the 17-D student loader. A `walter_fs_teacher` path selects it unless the path also contains `walter_fs_privileged_teacher`. |
| `--task` | `flat` | `flat`, `rough`, `rough-test`, `stairs`, `teacher`, `course`. A privileged checkpoint with `--task` omitted uses `teacher`. |
| `--num-envs` | `1` | Number of parallel environments. |
| `--viewer` | `viser` | `viser` (browser) or `native` (MuJoCo passive viewer). |
| `--payload` | none | Rigid mass welded to the torso top. `rider` is a 75 kg seated human. Used by the PD and smooth-tumble scripts. |

| Task | Scene |
| --- | --- |
| `flat` | Infinite plane. |
| `rough` | Training grid used by the state machine and the 17-D student. Stairs run from 0.06 m to 0.22 m over 10 rows. |
| `rough-test` | Shared rough mix on every third difficulty row, with stair step heights scaled by 1.5. Evaluation grid for cell clips and the state machine. |
| `stairs` | Flat (15%) plus pyramid and inverse-pyramid stairs (6–18 cm). |
| `teacher` | The privileged teacher's 8×10 speed-bump grid: flat, waves, round and square bumps, both stair pyramids, rough, and cubes. |
| `course` | One lane: flat run-up, 10 cm waves, a 15 cm box bump, then four 12 cm stair risers up and back down. Playback commands 1 m/s straight ahead. |

Play mode (`play=True`) uses a very long episode, disables observation noise and pushes, and turns the terrain curriculum off for the run. The privileged play config also randomizes the tile on reset.

In the Viser **Twist** folder during PD or smooth-tumble playback:

1. Check **Enable** so the sliders override the sampled velocity command.
2. Set **lin_vel_x** for forward speed and **ang_vel_z** for yaw rate. Lateral speed is locked at zero.
3. Check **Tank Mode** to apply **hip_angle** and **knee_angle**. It starts unchecked. Unchecked, both commands are zero and the sliders keep their values. **hip_angle** is degrees; positive points the front hips forward and the rear hips backward. **Flip front hip** reverses the front hip and front knee zeros. **knee_angle** is degrees and shifts the knee zero; positive lowers the front inner wheels. With Tank Mode on, the rear zero moves the other way, so positive raises the rear inner wheels.
4. Leave **Tumbling** checked so the stall integral runs. The motors tab shows **lin vel integral (m)**. Unchecked, the integral is cleared and the knees stay on the roll pose.
5. Leave **Orientation** checked to level pitch and roll. Unchecked, those errors are treated as zero.
6. **Rated torque cap** and **Rated speed cap** hold the DC motors on the continuous ratings. Both start unchecked, so the peak torque envelope and the no-load speed corner stay in use.
7. Keyboard: **I** / **K** step forward speed, **J** / **L** step yaw rate. **Zero** clears the velocity sliders and the pose sliders.

#### Controller gains

Edit `src/walter_rl/control/full_body_pd/gains.py` for the PD inner loop, and `src/walter_rl/control/smooth_tumble/gains.py` for the smooth-tumble player. Angles are radians, rates are rad/s, and linear speeds are m/s. Hip, knee, and waist actuator gains are applied when the environment is built, so restart the process after changing them.

| Group | Role | Notable defaults |
| --- | --- | --- |
| `PitchGains` | Level torso pitch with hip splay | `kp=6`, `kd=0.4` |
| `RollGains` | Drop the downhill inner wheels | `kp=8`, `kd=0.5`, `q_max=π/2` |
| `VelocityGains` | Track forward speed on all eight wheels | `kp=15`, `full_speed_command=10` m/s, `wheel_radius=0.11` m |
| `YawRateGains` | Skid-steer from `ang_vel_z` | `kp=5`, half-width `0.32` m, yaw limit `2.5` rad/s |
| `TumbleGains` | Stall integral, then knee spin | `threshold=0.2` m, `release=0.1` m, `rate=3` rad/s, `wheel_speed=0` |
| `WaistGains` | Hold `head_joint` at zero | `kp=2000`, `kd=50`, effort `288` N·m |

The student knee spin uses `TumbleGains.rate` (3 rad/s) scaled by `drive_state`. The privileged teacher does not call that latch. Its knees are the relative position action.

#### Environment variables

| Variable | Default | Effect |
| --- | --- | --- |
| `MUJOCO_GL` | `egl` on Linux | Rendering backend. mjlab sets this before MuJoCo imports. Use `osmesa` on machines without EGL, or `glfw` for a windowed GL context. |
| `MJLAB_WARP_QUIET` | unset (`0`) | Set to `1`, `true`, or `yes` to hide Warp kernel compile logs. |

## 3. File Explanations (Directory Structure)

```text
walter-teacher-student/
├── pyproject.toml
├── uv.lock
├── README.md
├── SIMULATION.md
├── RL Manual.md
├── scripts/
│   ├── train.py
│   ├── play.py
│   ├── play_pd.py
│   ├── play_smooth_tumble.py
│   ├── panel.py
│   ├── eval_teacher.py
│   ├── eval_course.py
│   ├── eval_cells.py
│   ├── eval_state_machine.py
│   ├── check_teacher_schedule.py
│   ├── check_teacher_reward.py
│   └── check_knee_velocity.py
├── src/walter_rl/
│   ├── assets/
│   │   ├── motor_models/
│   │   ├── payloads/
│   │   └── walter_fs/
│   ├── control/
│   │   ├── full_body_pd/
│   │   └── smooth_tumble/
│   ├── panel/
│   ├── rl/
│   │   ├── privileged_actor.py
│   │   ├── teacher_env.py
│   │   ├── state_machine_env.py
│   │   ├── vecenv.py
│   │   ├── ppo.py
│   │   ├── checkpoint_kind.py
│   │   └── checkpoint_policy.py
│   ├── tasks/velocity/
│   │   ├── mdp/
│   │   │   ├── teacher_schedule.py
│   │   │   ├── speed_bump.py
│   │   │   ├── course.py
│   │   │   ├── wheel_lock.py
│   │   │   ├── curriculums.py
│   │   │   ├── rewards.py
│   │   │   └── observations.py
│   │   └── config/walter_fs/env_cfgs.py
│   └── viewer/
├── logs/rsl_rl/          # PPO checkpoints and TensorBoard (gitignored)
└── mjlab/
```

`.venv/` is the local uv environment and is omitted above.

### Component Breakdown

- **`pyproject.toml`** — Package `walter_rl` 0.1.0. Depends on the local `mjlab` checkout, `rsl-rl-lib` 5.4.2, TensorBoard, and `tensordict`.
- **`uv.lock`** — Locked dependency graph, including PyTorch, MuJoCo, Warp, Viser, and rsl-rl.
- **`scripts/train.py`** — Privileged PPO entry point (`--teacher` required). Hooks course clips every 500 iterations.
- **`scripts/eval_teacher.py`** — Headless roll of a privileged checkpoint. Prints flat tracking, bump crossings, knee speed, and rollovers.
- **`scripts/eval_course.py`** — Records a short `course` clip for a privileged or 17-D student checkpoint.
- **`scripts/play.py`** — PD playback, or a privileged or 17-D student checkpoint. The path marker selects the loader.
- **`scripts/play_pd.py`** — PD playback only.
- **`scripts/play_smooth_tumble.py`** — Smooth-tumble playback. Hips cancel the knee's ride-height change while tumbling.
- **`scripts/panel.py`** — Browser panel on port 8765. One child process at a time.
- **`scripts/eval_cells.py`** — One rough-test cell for the PD teacher or a 17-D student checkpoint. Writes a clip and `frames.csv`.
- **`scripts/eval_state_machine.py`** — Legacy rough or rough-test cells for the 2-D state-machine policy (needs `walter_fs_state_machine_env_cfg`, which is not in `env_cfgs.py` at present).
- **`scripts/check_teacher_schedule.py`** — Asserts the cost-of-transport knots `(0, 0)`, `(1500, 0.05)`, `(3000, 0.1)` and a sample of speed-bump heights.
- **`scripts/check_teacher_reward.py`** — Short rollout that checks the 17-D match term prefers the PD action over zeros, and that the match weight stays below forward plus yaw tracking.
- **`scripts/check_knee_velocity.py`** — Smoke test that a knee can spin continuously on a round speed bump while wheels are velocity-locked.
- **`SIMULATION.md`** — Path from the MJCF through mjlab and MuJoCo Warp to a DC-motor torque and the PD loops.
- **`RL Manual.md`** — Older manual. It still describes a flat 16-D student as the default and a match weight of 0.5. This README matches the code.
- **`src/walter_rl/rl/privileged_actor.py`** — `PrivilegedTeacherModel`. Separate running normalizers, ELU encoder to 32-D, then the policy MLP. The latent is not normalized again.
- **`src/walter_rl/rl/teacher_env.py`** — 17-D student. Stores the scan-conditioned PD target, decodes `drive_state`, and can step the teacher when `follow_teacher` is set.
- **`src/walter_rl/rl/ppo.py`** — `privileged_teacher_ppo_runner_cfg`, `teacher_ppo_runner_cfg`, and `state_machine_ppo_runner_cfg`.
- **`src/walter_rl/rl/checkpoint_kind.py`** — Path markers `walter_fs_privileged_teacher` and `walter_fs_teacher`.
- **`src/walter_rl/rl/vecenv.py`** — rsl-rl 5.4 adapter. `TeacherStudentVecEnv` reports 17 actions. `StateMachineVecEnv` reports 2.
- **`src/walter_rl/tasks/velocity/mdp/teacher_schedule.py`** — Phase bounds, `cot_weight`, and `terrain_columns_unlocked`. `STEPS_PER_ITER` is 10 and must match `privileged_teacher_ppo_runner_cfg`.
- **`src/walter_rl/tasks/velocity/mdp/speed_bump.py`** — Round heightfield and square box speed bumps, with per-row heights and bump-center queries.
- **`src/walter_rl/tasks/velocity/mdp/curriculums.py`** — Row promotion, the phase-A column gate, the COT weight write, and the bump-crossing gate.
- **`src/walter_rl/tasks/velocity/config/walter_fs/env_cfgs.py`** — Scene, command, reward, and observation builders, including `walter_fs_privileged_teacher_env_cfg` and `walter_fs_teacher_env_cfg`.
- **`src/walter_rl/control/full_body_pd/`** — Pitch, roll, wheel speed, yaw, integral tumble, and the external tumble latch the student target uses.
- **`src/walter_rl/panel/`** — Local HTTP server, `index.html`, allowlisted commands, and a single job supervisor.
- **`src/walter_rl/assets/`** — MJCF, CubeMars motor models, and the `rider` payload. Motor curves are documented in [`src/walter_rl/assets/motor_models/README.md`](src/walter_rl/assets/motor_models/README.md).
- **`mjlab/`** — Vendored simulation library (version 1.6.0): manager-based RL env, MuJoCo Warp sim, terrain generator, and the Viser and native viewers.

## 4. Developer Notes

### System Architecture

The code splits into four layers.

**Robot description.** `get_spec()` loads `walter_fs.xml` and prepares it for mjlab. `get_walter_fs_robot_cfg()` returns an `EntityCfg` whose articulation is three DC motor groups from `motor_models`: position servos on `.*_thigh_joint` and `.*_thigh_shin_joint`, and a velocity servo on `.*wheel_joint`. Ratings and the torque-speed curve are documented in [`src/walter_rl/assets/motor_models/README.md`](src/walter_rl/assets/motor_models/README.md). The documented robot mass in the asset note is **103.73 kg**. The privileged contact-force channel and `_ROBOT_MASS_KG` use **101.46 kg** so that channel does not move when the asset mass changes.

**Privileged teacher.** `walter_fs_privileged_teacher_env_cfg` starts from the rough scene, then replaces terrain, sensors, observations, rewards, events, and curriculum. The policy steps a 16-D action through mjlab's action manager. There is no `TeacherStudentEnv` wrapper on this path, and there is no `track_teacher` term. `OnPolicyRunner` builds `PrivilegedTeacherModel` from the actor `class_name` string `walter_rl.rl.privileged_actor:PrivilegedTeacherModel`. Observation groups are `actor: [proprio, privileged]` and `critic: [proprio_clean, privileged]`.

**Student.** `TeacherStudentEnv` subclasses `ManagerBasedRlEnv` because rewards run after `sim.step`. A teacher queried inside the reward would see the next state. `step` records the PD action first, then applies the decoded student action or the stored target. `TeacherStudentVecEnv` tells rsl-rl the action dimension is 17. The plant the simulator steps is still 16-D.

**Inner controller.** `FullBodyPdController.act()` is the PD teacher and the playback policy. It fills one action row per environment: pitch PD on the hips, roll PD on the knees, the stall-integral tumble gate, wheel speed plus yaw, and a zero waist command. `set_tumble_command` and `overlay_forced_tumble` replace the integral gate with an external mask. The state-machine trainer uses that latch. The privileged teacher does not.

Simulation steps run in PyTorch on the device chosen by the script. The native viewer copies one environment's state back to CPU `MjData`. Viser renders through `mjviser`.

### Development Setup

Install the editable checkout and run a short privileged-teacher train or a play script:

```bash
uv sync
uv run python scripts/train.py --teacher --num-envs 8 --max-iterations 2
uv run python scripts/play_pd.py --task flat --num-envs 1
```

`uv sync` installs both packages in editable mode (`walter_rl` from `src/`, `mjlab` from `mjlab/`). Changes under `src/walter_rl` and `mjlab/src/mjlab` apply on the next process start. Warp compiles kernels on first launch; set `MJLAB_WARP_QUIET=1` to suppress that log.

There is no database and no separate compile step. For a headless PD check that does not open a viewer, construct `make_pd_env(..., play=False)` and call `policy` once, then `env.close()`.

### Testing

This repository has no `tests/` directory and no pytest dependency. Two scripts check the teacher stack by running it:

```bash
uv run python scripts/check_teacher_schedule.py
uv run python scripts/check_teacher_reward.py
uv run python scripts/check_knee_velocity.py
```

`check_teacher_schedule.py` exits non-zero when a cost-of-transport knot or a listed bump height is wrong. `check_teacher_reward.py` needs a GPU or CPU MuJoCo rollout of two environments. It checks that the PD action scores the match term higher than zeros.

`eval_teacher.py` and `eval_cells.py` are evaluation scripts, not unit tests. Privileged checkpoints load in `eval_teacher.py` and in `play.py`. 17-D student checkpoints load in `eval_cells.py` and in `play.py`. The two checkpoint kinds are not interchangeable.

### Contributing & Future Work

There is no `CONTRIBUTING` guide. A practical change is a focused edit plus a short teacher smoke run:

1. Fork or branch from [https://github.com/DurstBuilds/walter-teacher-student](https://github.com/DurstBuilds/walter-teacher-student).
2. Keep the phase knots in `teacher_schedule.py`. Keep scene layout and reward weights in `env_cfgs.py`.
3. Run `uv run python scripts/check_teacher_schedule.py` and `uv run python scripts/train.py --teacher --num-envs 8 --max-iterations 2`.
4. Open a pull request against the `walter-teacher-student` branch (default integration branch on origin).

Limits visible from the current tree:

- Student PPO is not implemented in `scripts/train.py` or the panel yet. `teacher_ppo_runner_cfg` and `TeacherStudentEnv` are used by playback, `eval_cells.py`, `eval_course.py`, and `check_teacher_reward.py`.
- `scripts/eval_state_machine.py` and `StateMachineEnv` remain for reference; scene builders in `env_cfgs.py` must be restored before that eval path runs again.
- `RL Manual.md` still describes the flat velocity student as the default, with a teacher match weight of 0.5. `TRACK_TEACHER_WEIGHT` in `env_cfgs.py` is `1`.
- `src/walter_rl/tasks/__init__.py`, `src/walter_rl/control/__init__.py`, and the root `pyproject.toml` description still read like a PD-only playback package.
- `mjlab/src/mjlab/utils/lab_api/math.py` and `mjlab/src/mjlab/utils/spec.py` each contain an upstream note to double-check a quaternion product and a spec helper. Those are inside the vendored library.
- No `LICENSE` file, CI, or pytest suite is checked in. Do not commit `logs/`, `.venv/`, or compiled `__pycache__` artifacts.

### License

No `LICENSE` file is present. Add one before public redistribution; until then, treat the repository as private / all rights reserved by the owner.
