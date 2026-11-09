# Full-scale WaLTER

Checked-in MJCF for the full-scale hardware model (`walter_fs.xml`), taken from [WaLTER_Modeling](https://github.com/Optimal-Robotics-Lab/WaLTER_Modeling). Body, leg, and wheel shapes are the CAD meshes in `assets/meshes/visual/`. The wheel mesh uses `assets/textures/wheel.png`. `walter_constants.py` loads the file and attaches the CubeMars actuators from [`motor_models`](../motor_models/README.md).

Each link mass is the hardware config mass, spread uniformly through that body's visual shape. MuJoCo integrates the closed meshes exactly. Contact bumps added in `walter_constants.py` have zero density. Joint `armature` is the CubeMars rotor inertia reflected through both gear stages, not body mass. Actuated hinges use the one-leg backdrive friction and no viscous damping. Meshes do not collide. Wheels collide as ellipsoids, and the belly and legs collide as small spheres.

**+x is forward.** The root is the short rear segment, `back_torso`. The long segment, `front_torso`, hangs forward of the waist. Rear legs attach to `back_torso`; front legs attach to `front_torso`. All four legs are identical.

## Mass

Total mass is **103.73 kg**. The roof rack is 5 lbf (2.26796185 kg) welded to the front torso. Link masses below are the hardware-config values; the rack is extra.

| Group | Count | Each (kg) | Subtotal (kg) | Share |
| --- | --- | --- | --- | --- |
| Back torso (short, root) | 1 | 18.79 | 18.79 | 18.11% |
| Front torso (long) | 1 | 25.91 | 25.91 | 24.98% |
| Roof rack | 1 | 2.268 | 2.268 | 2.19% |
| Thigh | 4 | 5.25 | 21.00 | 20.25% |
| Shin | 4 | 5.76 | 23.04 | 22.21% |
| Wheel | 8 | 1.59 | 12.72 | 12.26% |
| **Robot** | | | **103.73** | **100%** |

One leg (thigh, shin, and both wheels) is **14.19 kg**. Four legs are **56.76 kg**.

## Lengths

At zero, every hip and knee hangs so the wheel centers sit **0.180975 m** below the hip. With a wheel radius of 0.11 m, the torso origin is **0.290975 m** above the ground.

| Link | Size |
| --- | --- |
| Hip to knee | 0.180975 m down and 0.057673 m outboard |
| Back torso | short segment, frame at mid-length on the waist axis |
| Front torso | long segment, frame at the waist, 0.164942 m forward of the root |
| Waist | origin of `front_torso` |
| Roof rack | visual mesh on `front_torso`, flange at z = 0.073025 m |
| Long-segment box | 0.46 × 0.30 × 0.18 m, centered 0.23 m forward of the waist |
| Shin, axle to axle | 0.2274 m between the wheel centers |
| Wheel contact | ellipsoid radius 0.11 m, half-width 0.05 m, 0.04 m outboard of the axle |
| Wheel mesh | radius 0.109 m, about 0.08 m wide |

Rear hips sit on `back_torso`, 1.67 mm aft of the root and 0.150114 m to either side. Front hips sit on `front_torso`, 0.366624 m forward of the waist. Left and right hips are 0.300 m apart.

## Motors

Each leg uses the same three actuator types. Torque and speed already include the motor gearbox. The extra gear in `walter_constants.py` is applied on top. Curve details are in the [motor model README](../motor_models/README.md). The hardware generator's own gear motors are not used.

| Joint | Count per leg | Motor | Extra gear | Armature (kg·m²) | Friction (N·m) |
| --- | --- | --- | --- | --- | --- |
| Hip | 1 | CubeMars AK70-10 KV100 | 33 | 8.206 | 30 |
| Knee | 1 | CubeMars AK80-64 KV80 | 1.64 | 0.622 | 14 |
| Wheel | 2 | CubeMars AK10-9 V2.0 KV60 | 1 | 0.00812 | 1 |

The robot therefore has four hip motors, four knee motors, and eight wheel motors. The waist is not one of these actuators. The PD environment holds it with a separate position servo.
