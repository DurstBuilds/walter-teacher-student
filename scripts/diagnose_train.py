"""Profile one privileged-teacher step and the contacts that step pays for.

Prints which geoms can collide, how many of those contacts are wheel-ground,
wheel-wheel, or wheel-body, the heightfield size, sensor and ray counts, and
a wall-clock split of physics, sensing, rewards, and observations.

Example:
  uv run python scripts/diagnose_train.py --num-envs 1024 --steps 20
"""

from __future__ import annotations

import argparse
import time
from collections import Counter

import mujoco
import torch
import warp as wp

from mjlab.envs import ManagerBasedRlEnv
from mjlab.sensor.raycast_sensor import RayCastSensor

from walter_rl.tasks.velocity.config.walter_fs.env_cfgs import (
  walter_fs_privileged_teacher_env_cfg,
)

_GEOM_TYPES = {
  int(mujoco.mjtGeom.mjGEOM_PLANE): "plane",
  int(mujoco.mjtGeom.mjGEOM_HFIELD): "hfield",
  int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
  int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
  int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): "ellipsoid",
  int(mujoco.mjtGeom.mjGEOM_BOX): "box",
  int(mujoco.mjtGeom.mjGEOM_MESH): "mesh",
}


def main() -> None:
  """Build the teacher env, print the contact story, and time a short rollout."""
  args = _parse_args()
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  cfg = walter_fs_privileged_teacher_env_cfg(play=False, task="flat" if args.flat else "teacher")
  cfg.scene.num_envs = args.num_envs
  cfg.seed = 42
  if args.broadphase is not None:
    cfg.sim.broadphase = args.broadphase
  if args.ccd_iterations is not None:
    cfg.sim.mujoco.ccd_iterations = args.ccd_iterations
  if args.nconmax is not None:
    cfg.sim.nconmax = args.nconmax
  if args.cone is not None:
    cfg.sim.mujoco.cone = args.cone
  if args.drop_wheel_pairs:
    cfg.scene.sensors = tuple(
      sensor for sensor in (cfg.scene.sensors or ()) if not sensor.name.startswith("wheel_pair_")
    )
  env = ManagerBasedRlEnv(cfg, device=device)
  try:
    _print_model(env)
    _print_collision_pairs(env)
    if args.kernels:
      _profile_kernels(env)
    if args.cprofile:
      _profile_steps(
        env,
        torch.empty(args.num_envs, env.single_action_space.shape[0], device=env.device).uniform_(-1.0, 1.0),
        steps=6,
      )
    _time_rollout(env, args.steps)
  finally:
    env.close()


def _print_model(env: ManagerBasedRlEnv) -> None:
  """Solver budget, heightfield extent, sensors, and observation width."""
  model = env.sim.mj_model
  opt = model.opt
  print("=== model ===")
  print(f"num_envs {env.num_envs}")
  print(f"ngeom {model.ngeom} nbody {model.nbody} nsensor {model.nsensor}")
  print(f"nv {model.nv} nu {model.nu} neq {model.neq}")
  print(
    "solver "
    f"iterations {opt.iterations} ls_iterations {opt.ls_iterations} "
    f"ccd_iterations {opt.ccd_iterations} tolerance {opt.tolerance} "
    f"cone {opt.cone} impratio {opt.impratio} timestep {opt.timestep}"
  )
  print(f"decimation {env.cfg.decimation}")
  sim_cfg = env.cfg.sim
  print(
    f"nconmax {sim_cfg.nconmax} njmax {sim_cfg.njmax} "
    f"contact_sensor_maxmatch {sim_cfg.contact_sensor_maxmatch} "
    f"broadphase {sim_cfg.broadphase}"
  )
  if model.nhfield:
    for index in range(model.nhfield):
      print(
        f"hfield {index} nrow {model.hfield_nrow[index]} "
        f"ncol {model.hfield_ncol[index]} "
        f"size {tuple(float(v) for v in model.hfield_size[index])}"
      )
  else:
    print("hfield none")
  sensor_types = Counter(
    mujoco.mjtSensor(int(model.sensor_type[i])).name for i in range(model.nsensor)
  )
  print(f"sensor types {dict(sensor_types)}")
  contact_names = [
    mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, i)
    for i in range(model.nsensor)
    if int(model.sensor_type[i]) == int(mujoco.mjtSensor.mjSENS_CONTACT)
  ]
  print(f"contact sensors {len(contact_names)}")
  prefixes = Counter(name.split("_")[0] + "_" + name.split("_")[1] for name in contact_names if name)
  print(f"contact sensor prefixes {dict(prefixes)}")
  for sensor in env.scene.sensors.values():
    if isinstance(sensor, RayCastSensor):
      print(
        f"rays {sensor.cfg.name} {sensor.num_rays} "
        f"debug_vis {sensor.cfg.debug_vis}"
      )
  for group, space in env.single_observation_space.spaces.items():
    print(f"obs {group} {tuple(space.shape)}")
  print(f"action {tuple(env.single_action_space.shape)}")


def _print_collision_pairs(env: ManagerBasedRlEnv) -> None:
  """List geoms that can collide and the pair classes the filter allows."""
  model = env.sim.mj_model
  active = []
  for geom_id in range(model.ngeom):
    contype = int(model.geom_contype[geom_id])
    conaffinity = int(model.geom_conaffinity[geom_id])
    if contype == 0 and conaffinity == 0:
      continue
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or str(geom_id)
    body = mujoco.mj_id2name(
      model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom_id])
    )
    kind = _geom_class(name, body or "")
    active.append(
      (
        geom_id,
        name,
        kind,
        _GEOM_TYPES.get(int(model.geom_type[geom_id]), str(model.geom_type[geom_id])),
        contype,
        conaffinity,
        int(model.geom_condim[geom_id]),
        body,
      )
    )
  print("=== colliding geoms ===")
  by_class: Counter[str] = Counter(row[2] for row in active)
  by_type: Counter[str] = Counter(row[3] for row in active)
  print(f"  active {len(active)} by_class {dict(by_class)} by_type {dict(by_type)}")
  robot_rows = [row for row in active if row[2] != "terrain"]
  for row in robot_rows:
    print(
      f"  {row[1]} class={row[2]} type={row[3]} "
      f"contype={row[4]} conaffinity={row[5]} condim={row[6]}"
    )
  pair_counts: Counter[str] = Counter()
  for left in range(len(active)):
    for right in range(left + 1, len(active)):
      a = active[left]
      b = active[right]
      if not _pair_collides(a[4], a[5], b[4], b[5]):
        continue
      if int(model.geom_bodyid[a[0]]) == int(model.geom_bodyid[b[0]]):
        continue
      pair_counts[f"{a[2]}-{b[2]}"] += 1
  print("=== static pair classes (filter only, same-body excluded) ===")
  for key, count in sorted(pair_counts.items()):
    print(f"  {key}: {count}")


def _time_rollout(env: ManagerBasedRlEnv, steps: int) -> None:
  """Time env steps and tally the contacts those steps actually generate."""
  action_dim = env.single_action_space.shape[0]
  actions = torch.empty(env.num_envs, action_dim, device=env.device).uniform_(-1.0, 1.0)
  env.reset()
  for _ in range(3):
    env.step(actions)
  torch.cuda.synchronize()
  started = time.perf_counter()
  for _ in range(steps):
    env.step(actions)
  torch.cuda.synchronize()
  elapsed = time.perf_counter() - started
  nacon, counts = _tally_contacts(env)
  physics_steps = steps * env.cfg.decimation
  print("=== rollout ===")
  print(
    f"env_steps {steps} physics_steps {physics_steps} "
    f"wall {elapsed:.3f}s env_fps {env.num_envs * steps / elapsed:.0f} "
    f"physics_fps {env.num_envs * physics_steps / elapsed:.0f}"
  )
  print(f"nacon total {nacon} per_env_mean {nacon / env.num_envs:.2f} per_env_max {_max_per_env(env, nacon)}")
  print("=== live contact classes ===")
  total = sum(counts.values()) or 1
  for key, count in counts.most_common():
    print(f"  {key}: {count} ({100.0 * count / total:.1f}%)")
  _time_parts(env, actions, steps=8)


def _profile_kernels(env: ManagerBasedRlEnv) -> None:
  """Print the CUDA kernels that dominate a handful of physics steps."""
  action_dim = env.single_action_space.shape[0]
  actions = torch.empty(env.num_envs, action_dim, device=env.device).uniform_(-1.0, 1.0)
  env.reset()
  for _ in range(2):
    env.step(actions)
  torch.cuda.synchronize()
  activities = [torch.profiler.ProfilerActivity.CUDA]
  with torch.profiler.profile(activities=activities) as prof:
    for _ in range(4):
      env._apply_action_and_simulate(actions)
    torch.cuda.synchronize()
  print("=== cuda kernels ===")
  print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=15))


def _profile_steps(env: ManagerBasedRlEnv, actions: torch.Tensor, steps: int) -> None:
  """Print the Python functions that accumulate time inside env.step."""
  import cProfile
  import pstats

  profile = cProfile.Profile()
  profile.enable()
  for _ in range(steps):
    env.step(actions)
  profile.disable()
  print("=== python profile ===")
  stats = pstats.Stats(profile)
  stats.sort_stats("cumulative").print_stats(25)


def _time_parts(env: ManagerBasedRlEnv, actions: torch.Tensor, steps: int) -> None:
  """Split one env step into simulate, reward, and observation work."""
  simulate = 0.0
  reward = 0.0
  sense = 0.0
  observe = 0.0
  for _ in range(2):
    env.step(actions)
  torch.cuda.synchronize()
  for _ in range(steps):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    env._apply_action_and_simulate(actions)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    env.reward_manager.compute(dt=env.step_dt)
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    env.sim.sense()
    torch.cuda.synchronize()
    t3 = time.perf_counter()
    env.observation_manager.compute(update_history=True)
    torch.cuda.synchronize()
    t4 = time.perf_counter()
    simulate += t1 - t0
    reward += t2 - t1
    sense += t3 - t2
    observe += t4 - t3
  print("=== step split (s, summed) ===")
  print(
    f"simulate {simulate:.3f} reward {reward:.3f} "
    f"sense {sense:.3f} observe {observe:.3f}"
  )


def _time_reward_terms(env: ManagerBasedRlEnv, steps: int) -> None:
  """Time each reward term so a slow penalty is visible."""
  manager = env.reward_manager
  totals = {name: 0.0 for name in manager.active_terms}
  for _ in range(steps):
    for name, term_cfg in zip(manager._term_names, manager._term_cfgs, strict=False):
      torch.cuda.synchronize()
      started = time.perf_counter()
      term_cfg.func(env, **term_cfg.params)
      torch.cuda.synchronize()
      totals[name] += time.perf_counter() - started
  print("=== reward terms (s, summed) ===")
  for name, elapsed in sorted(totals.items(), key=lambda item: item[1], reverse=True):
    print(f"  {name}: {elapsed:.4f}")


def _max_per_env(env: ManagerBasedRlEnv, nacon: int) -> int:
  """Largest contact count in any one world."""
  if nacon <= 0:
    return 0
  worlds = env.sim.data.contact.worldid[:nacon].detach().to(device="cpu").long()
  return int(torch.bincount(worlds, minlength=env.num_envs).max())


def _tally_contacts(env: ManagerBasedRlEnv) -> tuple[int, Counter[str]]:
  """Classify the contacts sitting in the buffer after the last physics step."""
  data = env.sim.data
  nacon = _scalar(data.nacon)
  counts: Counter[str] = Counter()
  if nacon <= 0:
    return 0, counts
  model = env.sim.mj_model
  geom = data.contact.geom[:nacon].detach().to(device="cpu")
  classes = _geom_class_table(model)
  for index in range(nacon):
    left = int(geom[index, 0])
    right = int(geom[index, 1])
    pair = "-".join(sorted((classes[left], classes[right])))
    counts[pair] += 1
  return nacon, counts


def _geom_class_table(model: mujoco.MjModel) -> list[str]:
  """Class name for every geom id."""
  classes = []
  for geom_id in range(model.ngeom):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
    body = mujoco.mj_id2name(
      model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom_id])
    )
    classes.append(_geom_class(name, body or ""))
  return classes


def _geom_class(name: str, body: str) -> str:
  """Bucket a geom into wheel, body-bump, terrain, or other."""
  lowered = name.lower()
  if "wheel" in lowered and lowered.endswith("_col"):
    return "wheel"
  if "bump" in lowered:
    return "body_bump"
  if "terrain" in lowered or "terrain" in body.lower():
    return "terrain"
  if lowered.endswith("_col"):
    return "body_mesh"
  return "other"


def _pair_collides(contype_a: int, conaffinity_a: int, contype_b: int, conaffinity_b: int) -> bool:
  """MuJoCo bitwise filter. Same-body rejection is applied by the caller."""
  return bool((contype_a & conaffinity_b) or (contype_b & conaffinity_a))


def _scalar(value: object) -> int:
  """Read a length-1 warp or torch count without assuming the container type."""
  tensor = getattr(value, "_tensor", value)
  if torch.is_tensor(tensor):
    return int(tensor.reshape(-1)[0].item())
  return int(value)


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--num-envs", type=int, default=256)
  parser.add_argument("--steps", type=int, default=20)
  parser.add_argument(
    "--broadphase",
    choices=("nxn", "sap_tile", "sap_segmented"),
    default=None,
  )
  parser.add_argument("--kernels", action="store_true")
  parser.add_argument("--cprofile", action="store_true")
  parser.add_argument("--flat", action="store_true")
  parser.add_argument("--ccd-iterations", type=int, default=None)
  parser.add_argument("--nconmax", type=int, default=None)
  parser.add_argument("--cone", choices=("pyramidal", "elliptic"), default=None)
  parser.add_argument("--drop-wheel-pairs", action="store_true")
  return parser.parse_args()


if __name__ == "__main__":
  main()
