# Simulation

This note follows a privileged-teacher action from the MJCF to a joint torque. Install, training, and the reward table are in [README.md](README.md).

Three layers sit on top of each other:

- **MuJoCo** stores the robot. An `MjSpec` is the editable scene. `spec.compile()` turns it into an `MjModel`. Each step reads and writes an `MjData`, including `data.ctrl`.
- **mjlab** (`mjlab/src/mjlab/`) batches many copies of that model with MuJoCo Warp and wraps them as a manager-based environment.
- **`walter_rl`** loads `walter_fs.xml`, attaches CubeMars DC motors, and lets the privileged policy fill a 16-D action.

```mermaid
flowchart TD
  xml["walter_fs.xml plus spec edits"] --> scene["Scene composes MjSpec"]
  scene --> compile["spec.compile then mjwarp.put_model"]
  policy["PrivilegedTeacherModel"] --> actions["ActionManager targets"]
  actions --> torque["DcMotor PD plus torque-speed clip"]
  torque --> step["mjwarp.step times decimation"]
  step --> state["scene.update then observations"]
```

`get_spec()` in `src/walter_rl/assets/walter_fs/walter_constants.py` loads the MJCF, strips the generator actuators, and adds contact bumps and the IMU. `get_walter_fs_robot_cfg()` attaches three DC motor groups from `motor_models`: position servos on the hips and knees, and a velocity servo on the wheels. Ratings and the torque-speed curve are in [`src/walter_rl/assets/motor_models/README.md`](src/walter_rl/assets/motor_models/README.md).

`walter_fs_privileged_teacher_env_cfg` then changes that plant:

- The 11-D and 10-D schemes replace the waist hinge with a joint equality at angle 0. The 12-D scheme commands that hinge as a position action instead (`src/walter_rl/assets/walter_fs/waist.py`).
- Hip position servos are raised to 800 N·m/rad and 100 N·m·s/rad so wheel torque cannot fold a thigh off a zero command.
- The knee action is an unbounded velocity target at 6 rad/s per unit action. Knee stiffness is 0 and knee damping is the velocity gain, so the hinge can pass through more than one full turn.
- Wheel velocity stays a velocity target. On bump tiles in the knee-only phase the target is written to zero.
- Physics stays at 5 ms. Decimation is 4, so the policy runs at 50 Hz. Actuator commands are delayed by 0–4 physics steps.

The action layout is hips `[0:4]`, knees `[4:8]`, wheels `[8:16]`. Hip position targets on the 11-D, 10-D, and 12-D controllers are clipped to outward splay only (front hips ≤ 0, rear hips ≥ 0 rad before the ±70° stop). The 11-D+ controller clips every hip to that full ±70° stop. mjlab's action manager scales those values and writes joint targets. Each `DcMotorActuator` turns the target into a torque and clips it to the motor's torque-speed envelope. Warp then steps the batched model.

The command that runs this loop for a trained policy is:

```bash
uv run python scripts/play.py \
  --checkpoint logs/rsl_rl/walter_fs_privileged_teacher/<run>/model_3000.pt
```

A two-iteration smoke train builds the same scene without a viewer:

```bash
uv run python scripts/train.py --num-envs 8 --max-iterations 2
```
