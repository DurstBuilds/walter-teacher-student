"""Baseline and compare the privileged-teacher step.

``fingerprint`` records a seeded rollout. ``speed`` times one robot and the
training batch. ``train-summary`` reads the iteration timings from a short
training run. ``parity`` checks the streamlined step against the previous
knee, contact, and body-quaternion math on one live rollout. Two separate
processes are not bitwise identical, so that in-process check is the gate.

Examples:
  uv run python scripts/bench_teacher.py fingerprint --out logs/bench/baseline.pt
  uv run python scripts/bench_teacher.py fingerprint --compare logs/bench/a.pt --against logs/bench/b.pt
  uv run python scripts/bench_teacher.py fingerprint --compare logs/bench/baseline.pt
  uv run python scripts/bench_teacher.py parity
  uv run python scripts/bench_teacher.py speed
  uv run python scripts/bench_teacher.py train-summary --run-dir logs/bench/walter_fs_privileged_teacher/<run>
"""

from __future__ import annotations

import argparse
import math
import time
import warnings
from pathlib import Path

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from mjlab.envs import ManagerBasedRlEnv
from mjlab.sensor import ContactSensor

from walter_rl.assets.walter_fs.walter_constants import KNEE_TUMBLE_THRESHOLD
from walter_rl.tasks.velocity.config.walter_fs.env_cfgs import (
  walter_fs_privileged_teacher_env_cfg,
)
from walter_rl.tasks.velocity.mdp.knee_actions import KneeTumbleAction
from walter_rl.tasks.velocity.mdp.observations import (
  _ROBOT_WEIGHT_N,
  wheel_contact_flags,
  wheel_contact_force,
)
from walter_rl.tasks.velocity.mdp.rewards import _body_quat_w, wheel_wheel_collision

_SEED = 42
_FINGERPRINT_ENVS = 64
_FINGERPRINT_STEPS = 150
_FAST_BLOCK = 20
_COAST_BLOCK = 40
_PLAYBACK_ENVS = 1
_PLAYBACK_STEPS = 250
_TRAIN_ENVS = 1024
_TRAIN_STEPS = 40
_WARMUP_STEPS = 4
_SUMMARY_FROM_ITERATION = 5
_SUMMARY_TAGS = ("Perf/collection_time", "Perf/learning_time", "Perf/total_fps")
_EXCESS = 1.0


def main() -> None:
  """Dispatch one benchmark subcommand."""
  args = _parse_args()
  if args.command == "fingerprint":
    _fingerprint_command(args)
    return
  if args.command == "parity":
    _parity_command()
    return
  if args.command == "speed":
    _speed_command()
    return
  _train_summary(Path(args.run_dir))


def _fingerprint_command(args: argparse.Namespace) -> None:
  """Record a rollout, or check one against a saved fingerprint."""
  if args.against is not None:
    _compare_saved(Path(args.compare), Path(args.against))
    return
  recorded = _record_fingerprint()
  if args.compare is None:
    _save_fingerprint(recorded, Path(args.out))
    return
  _compare_live(Path(args.compare), recorded)


def _record_fingerprint() -> dict:
  """Roll out the seeded teacher and keep every checked tensor on the CPU."""
  env = _build_env(_FINGERPRINT_ENVS)
  try:
    return _rollout(env)
  finally:
    env.close()


def _rollout(env: ManagerBasedRlEnv) -> dict:
  """Step the seeded actions and stack the signals the optimizations must keep."""
  action_dim = int(env.single_action_space.shape[0])
  actions = _fingerprint_actions(env, action_dim)
  env.reset()
  columns: dict[str, list[torch.Tensor]] = {}
  for step in range(actions.shape[0]):
    obs, reward, terminated, truncated, _extras = env.step(actions[step])
    _collect_step(env, obs, reward, terminated, truncated, columns)
  return {key: torch.stack(values) for key, values in columns.items()}


def _collect_step(
  env: ManagerBasedRlEnv,
  obs: dict,
  reward: torch.Tensor,
  terminated: torch.Tensor,
  truncated: torch.Tensor,
  columns: dict[str, list[torch.Tensor]],
) -> None:
  """Append this step's observations, rewards, knee targets, and tumble state."""
  for name, value in obs.items():
    _append(columns, f"obs/{name}", value)
  _append(columns, "reward_buf", reward)
  _append(columns, "terminated", terminated)
  _append(columns, "timed_out", truncated)
  step_reward = env.reward_manager._step_reward
  for index, name in enumerate(env.reward_manager.active_terms):
    _append(columns, f"reward/{name}", step_reward[:, index])
  robot = env.scene["robot"]
  tumble = _tumble(env)
  _append(columns, "knee_pos_target", robot.data.joint_pos_target[:, tumble._knee_ids])
  _append(columns, "knee_vel_target", robot.data.joint_vel_target[:, tumble._knee_ids])
  _append(columns, "tumble_fast", tumble._fast)
  _append(columns, "tumble_coasting", tumble._coasting)
  _append(columns, "tumble_engaged", tumble._engaged)
  _append(columns, "tumble_speed", tumble._speed_cmd)


def _append(columns: dict[str, list[torch.Tensor]], key: str, value: torch.Tensor) -> None:
  """Store one detached CPU copy so later steps cannot alias it."""
  columns.setdefault(key, []).append(value.detach().to(device="cpu").contiguous().clone())


def _fingerprint_actions(env: ManagerBasedRlEnv, action_dim: int) -> torch.Tensor:
  """Seeded actions whose tumble channel alternates a fast spin and a coast."""
  generator = torch.Generator()
  generator.manual_seed(_SEED)
  actions = torch.empty(_FINGERPRINT_STEPS, env.num_envs, action_dim)
  actions.uniform_(-1.0, 1.0, generator=generator)
  tumble_index = _tumble_index(env)
  for step in range(actions.shape[0]):
    fast = _is_fast_block(step, env.num_envs)
    actions[step, fast, tumble_index] = KNEE_TUMBLE_THRESHOLD + _EXCESS
    actions[step, ~fast, tumble_index] = 0.0
  return actions.to(device=env.device)


def _is_fast_block(step: int, num_envs: int) -> torch.Tensor:
  """True on the fast half of a staggered tumble cycle, one phase per robot."""
  period = _FAST_BLOCK + _COAST_BLOCK
  phase = (torch.arange(num_envs) + step) % period
  return phase < _FAST_BLOCK


def _save_fingerprint(recorded: dict, path: Path) -> None:
  """Write the rollout. The parent directory is created when it is missing."""
  path.parent.mkdir(parents=True, exist_ok=True)
  torch.save(recorded, path)
  print(f"fingerprint wrote {path} ({len(recorded)} tensors)", flush=True)


def _compare_saved(left_path: Path, right_path: Path) -> None:
  """Check two saved rollouts against each other."""
  left = torch.load(left_path, map_location="cpu", weights_only=False)
  right = torch.load(right_path, map_location="cpu", weights_only=False)
  _require_equal(left, right, left_path.name, right_path.name)


def _compare_live(saved_path: Path, live: dict) -> None:
  """Check a fresh rollout against the saved baseline."""
  saved = torch.load(saved_path, map_location="cpu", weights_only=False)
  _require_equal(saved, live, saved_path.name, "live")


def _require_equal(saved: dict, live: dict, saved_name: str, live_name: str) -> None:
  """Exit unless every baseline tensor matches, including a shared proprio."""
  mismatches = _mismatches(saved, live)
  if mismatches:
    raise SystemExit("fingerprint mismatch:\n" + "\n".join(mismatches))
  print(f"fingerprint {live_name} matches {saved_name}", flush=True)


def _mismatches(saved: dict, live: dict) -> list[str]:
  """Names that differ. A missing clean group must still equal ``proprio``."""
  found = []
  for key, expected in saved.items():
    actual = _live_value(live, key)
    if actual is None:
      found.append(f"  missing {key}")
      continue
    if actual.shape != expected.shape or not torch.equal(actual, expected):
      found.append(f"  {key}")
  extra = sorted(set(live) - set(saved) - {"obs/proprio"})
  found.extend(f"  unexpected {key}" for key in extra)
  return found


def _live_value(live: dict, key: str) -> torch.Tensor | None:
  """Map the removed clean group onto the one proprio the critic now reads."""
  if key == "obs/proprio_clean" and key not in live:
    return live.get("obs/proprio")
  return live.get(key)


def _speed_command() -> None:
  """Time a playback-sized step and a training-sized step."""
  print("=== speed ===", flush=True)
  _time_case("playback", _PLAYBACK_ENVS, _PLAYBACK_STEPS)
  _time_case("train", _TRAIN_ENVS, _TRAIN_STEPS)


def _time_case(label: str, num_envs: int, steps: int) -> None:
  """Report the wall time of ``env.step`` and the synchronized part split."""
  env = _build_env(num_envs)
  try:
    actions = _speed_actions(env, steps)
    _warmup(env, actions)
    elapsed = _time_steps(env, actions)
    parts = _time_parts(env, actions)
  finally:
    env.close()
  per_step_ms = 1000.0 * elapsed / steps
  fps = num_envs * steps / elapsed
  print(
    f"{label:8} envs={num_envs:<4} steps={steps:<3} "
    f"{per_step_ms:7.2f} ms/step  env_fps={fps:.0f}",
    flush=True,
  )
  for name, seconds in parts.items():
    print(f"  {name:16} {1000.0 * seconds / steps:7.2f} ms/step", flush=True)


def _speed_actions(env: ManagerBasedRlEnv, steps: int) -> torch.Tensor:
  """Seeded actions with a short fast tumble every eighth step."""
  generator = torch.Generator()
  generator.manual_seed(_SEED)
  action_dim = int(env.single_action_space.shape[0])
  actions = torch.empty(steps, env.num_envs, action_dim)
  actions.uniform_(-1.0, 1.0, generator=generator)
  fast_steps = (torch.arange(steps) % 8) < 2
  actions[fast_steps, :, _tumble_index(env)] = KNEE_TUMBLE_THRESHOLD + _EXCESS
  return actions.to(device=env.device)


def _warmup(env: ManagerBasedRlEnv, actions: torch.Tensor) -> None:
  """Step a few times so the first timed step is not a compile."""
  env.reset()
  for step in range(_WARMUP_STEPS):
    env.step(actions[step % actions.shape[0]])
  torch.cuda.synchronize()


def _time_steps(env: ManagerBasedRlEnv, actions: torch.Tensor) -> float:
  """Wall time of ``env.step``, with the device drained at both ends."""
  torch.cuda.synchronize()
  started = time.perf_counter()
  for step in range(actions.shape[0]):
    env.step(actions[step])
  torch.cuda.synchronize()
  return time.perf_counter() - started


def _time_parts(env: ManagerBasedRlEnv, actions: torch.Tensor) -> dict[str, float]:
  """Sum of synchronized time in each named part of the step."""
  totals = {name: 0.0 for name in _PARTS}
  for step in range(actions.shape[0]):
    _time_one_step(env, actions[step], totals)
  return totals


_PARTS = ("process_action", "apply_action", "sim.step", "reward", "sense", "observe")


def _time_one_step(
  env: ManagerBasedRlEnv,
  action: torch.Tensor,
  totals: dict[str, float],
) -> None:
  """Time one step's named parts. The surrounding managers still run."""
  totals["process_action"] += _elapsed(lambda: env.action_manager.process_action(action))
  for _substep in range(env.cfg.decimation):
    totals["apply_action"] += _elapsed(env.action_manager.apply_action)
    env.scene.write_data_to_sim()
    totals["sim.step"] += _elapsed(env.sim.step)
    env.scene.update(dt=env.physics_dt)
    env.metrics_manager.compute_substep()
  totals["reward"] += _elapsed(lambda: env.reward_manager.compute(dt=env.step_dt))
  totals["sense"] += _elapsed(env.sim.sense)
  totals["observe"] += _elapsed(
    lambda: env.observation_manager.compute(update_history=True)
  )


def _elapsed(call) -> float:
  """Seconds for one call, with the device idle at the start and the end."""
  torch.cuda.synchronize()
  started = time.perf_counter()
  call()
  torch.cuda.synchronize()
  return time.perf_counter() - started


def _train_summary(run_dir: Path) -> None:
  """Print the mean iteration timings from step 5 onward."""
  events = sorted(run_dir.glob("events.out.tfevents*"))
  if not events:
    raise SystemExit(f"No TensorBoard events in {run_dir}.")
  accumulator = EventAccumulator(str(events[0]), size_guidance={"scalars": 0})
  accumulator.Reload()
  print(f"=== train {run_dir.name} ===", flush=True)
  for tag in _SUMMARY_TAGS:
    values = [
      event.value
      for event in accumulator.Scalars(tag)
      if event.step >= _SUMMARY_FROM_ITERATION
    ]
    if not values:
      raise SystemExit(f"{tag} has no samples from iteration {_SUMMARY_FROM_ITERATION}.")
    print(f"  {tag:24} n={len(values):<3} mean={sum(values) / len(values):.4g}", flush=True)


def _build_env(num_envs: int) -> ManagerBasedRlEnv:
  """Teacher scene on the GPU, seeded the same way for every subcommand."""
  torch.manual_seed(_SEED)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(_SEED)
  cfg = walter_fs_privileged_teacher_env_cfg(play=False, task="teacher")
  cfg.scene.num_envs = num_envs
  cfg.seed = _SEED
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  return ManagerBasedRlEnv(cfg, device=device)


def _tumble(env: ManagerBasedRlEnv) -> KneeTumbleAction:
  """The shared knee tumble term. The fingerprint requires the 11-D layout."""
  term = env.action_manager.get_term("knee_tumble")
  if not isinstance(term, KneeTumbleAction):
    raise SystemExit("Benchmark expects the sin-tumble knee controller.")
  return term


def _tumble_index(env: ManagerBasedRlEnv) -> int:
  """Column of ``knee_tumble`` in the flat action vector."""
  cursor = 0
  manager = env.action_manager
  for name in manager.active_terms:
    if name == "knee_tumble":
      return cursor
    cursor += int(manager.get_term(name).action_dim)
  raise SystemExit("The teacher action vector has no knee_tumble term.")


def _parity_command() -> None:
  """Check knee, contacts, and the body quaternion on one seeded rollout."""
  env = _build_env(_FINGERPRINT_ENVS)
  try:
    actions = _fingerprint_actions(env, int(env.single_action_space.shape[0]))
    substeps = _rollout_parity(env, actions)
    syncs = _walter_syncs(env, actions[0])
  finally:
    env.close()
  if syncs:
    raise SystemExit("walter_rl host sync:\n" + "\n".join(syncs))
  print(f"parity matches the previous step math ({substeps} substeps)", flush=True)


def _rollout_parity(env: ManagerBasedRlEnv, actions: torch.Tensor) -> int:
  """Step the fingerprint actions and compare every substep to the old math."""
  counted = {"substeps": 0}
  cursor = {"step": 0, "substep": 0}
  original = _install_knee_probe(env, counted, cursor)
  try:
    env.reset()
    for step in range(actions.shape[0]):
      cursor["step"] = step
      cursor["substep"] = 0
      env.step(actions[step])
      _match_contacts(env, step)
      _match_body_quat(env, step)
  finally:
    env.action_manager.apply_action = original
  return counted["substeps"]


def _install_knee_probe(env: ManagerBasedRlEnv, counted: dict, cursor: dict):
  """Compare the knee targets the old substep would have written."""
  manager = env.action_manager
  original = manager.apply_action

  def apply_action() -> None:
    expected = _legacy_knee_substep(env)
    original()
    _match_knee(env, expected, cursor["step"], cursor["substep"])
    counted["substeps"] += 1
    cursor["substep"] += 1

  manager.apply_action = apply_action
  return original


def _match_knee(
  env: ManagerBasedRlEnv,
  expected: dict,
  step: int,
  substep: int,
) -> None:
  """Require the live tumble state to equal the previous substep formulas."""
  tumble = _tumble(env)
  robot = env.scene["robot"]
  actual = {
    "pos": robot.data.joint_pos_target[:, tumble._knee_ids],
    "vel": robot.data.joint_vel_target[:, tumble._knee_ids],
    "fast": tumble._fast,
    "coasting": tumble._coasting,
    "have_prev": tumble._have_prev,
    "prev_shin": tumble._prev_shin,
    "engaged": tumble._engaged,
    "speed": tumble._speed_cmd,
  }
  for name, want in expected.items():
    _require_same(actual[name], want, f"knee {name}", step, substep)


def _legacy_knee_substep(env: ManagerBasedRlEnv) -> dict:
  """Previous pose and coast, from the state before this substep's apply."""
  pose = env.action_manager.get_term("knee_pos")
  tumble = _tumble(env)
  if not torch.equal(pose._target_ids, tumble._knee_ids):
    raise SystemExit("Pose and tumble knee ids differ.")
  robot = env.scene["robot"]
  joint_pos = robot.data.joint_pos
  current = joint_pos[:, tumble._knee_ids]
  pose_target, pose_vel = _legacy_pose(pose, joint_pos, robot.data.joint_vel, current)
  fast = tumble._raw_actions[:, 0] > tumble.cfg.threshold
  coasting, shin = _legacy_coast(tumble, joint_pos, pose, fast)
  active = fast.unsqueeze(-1) | coasting
  return {
    "pos": torch.where(active, current, pose_target),
    "vel": torch.where(active, _legacy_spin(tumble, fast), pose_vel),
    "fast": fast,
    "coasting": coasting,
    "have_prev": coasting.clone(),
    "prev_shin": shin,
    "engaged": fast | coasting.any(dim=-1),
    "speed": _legacy_shared_speed(tumble, fast, coasting),
  }


def _legacy_pose(pose, joint_pos, joint_vel, current: torch.Tensor):
  """Previous sin pose. ``asin`` is computed here, not from the stored value."""
  hip = joint_pos[:, pose._hip_ids]
  asin = torch.asin(pose._processed_actions)
  axis = pose._axis_signs
  primary = axis * (-asin - hip)
  flipped = axis * (math.pi + asin - hip)
  to_primary = _legacy_wrap(primary - current)
  to_flipped = _legacy_wrap(flipped - current)
  use_flipped = to_flipped.abs() < to_primary.abs()
  target = current + torch.where(use_flipped, to_flipped, to_primary)
  return target, -axis * joint_vel[:, pose._hip_ids]


def _legacy_coast(tumble, joint_pos, pose, fast: torch.Tensor):
  """Previous coast update, including the work later substeps used to repeat."""
  enter = tumble._fast & ~fast
  shin = _legacy_wrap(
    joint_pos[:, tumble._hip_ids]
    + tumble._axis_signs * joint_pos[:, tumble._knee_ids]
  )
  target = -torch.asin(pose._processed_actions)
  entered = enter.unsqueeze(-1)
  coasting = tumble._coasting | entered
  shifted = _legacy_wrap(shin - target)
  coasting = coasting & ~(entered & _legacy_near(shifted))
  have_prev = tumble._have_prev & ~entered
  shifted_prev = _legacy_wrap(tumble._prev_shin - target)
  crossed = _legacy_crossed(shifted_prev, shifted, have_prev, coasting)
  coasting = coasting & ~crossed
  coasting = coasting & ~fast.unsqueeze(-1)
  return coasting, shin


def _legacy_spin(tumble, fast: torch.Tensor) -> torch.Tensor:
  """Previous per-knee speed, recomputed on every substep."""
  excess = (tumble._raw_actions[:, 0] - tumble.cfg.threshold).clamp(min=0.0)
  fast_speed = (excess * tumble._scale).unsqueeze(-1).expand(-1, 4)
  coast = torch.full_like(fast_speed, tumble._coast_speed)
  world = torch.where(fast.unsqueeze(-1), fast_speed, coast)
  return tumble._axis_signs * world


def _legacy_shared_speed(tumble, fast: torch.Tensor, coasting: torch.Tensor) -> torch.Tensor:
  """Previous one-number speed readout."""
  excess = (tumble._raw_actions[:, 0] - tumble.cfg.threshold).clamp(min=0.0)
  coast = torch.full_like(excess, tumble._coast_speed)
  stopped = torch.zeros_like(excess)
  selected = torch.where(coasting.any(dim=-1), coast, stopped)
  return torch.where(fast, excess * tumble._scale, selected)


def _legacy_near(shifted: torch.Tensor) -> torch.Tensor:
  """Previous stop test. ``shifted`` is already ``wrap(shin - target)``."""
  distance = shifted.abs()
  return (distance < 1.0e-3) | ((math.pi - distance) < 1.0e-3)


def _legacy_crossed(shifted_prev, shifted, have_prev, coasting) -> torch.Tensor:
  """Previous crossing test from the two wrapped angles."""
  step = shifted - shifted_prev
  through_zero = (
    (shifted_prev < 0.0) & (shifted >= 0.0) & (step > 0.0) & (step < math.pi)
  )
  through_pi = (shifted_prev > 0.0) & (shifted < 0.0) & (step < -math.pi)
  return have_prev & coasting & (through_zero | through_pi)


def _legacy_wrap(angles: torch.Tensor) -> torch.Tensor:
  """Previous ``wrap_to_pi`` used inside the knee substep."""
  wrapped = (angles + torch.pi) % (2 * torch.pi)
  return torch.where((wrapped == 0) & (angles > 0), torch.pi, wrapped - torch.pi)


def _match_contacts(env: ManagerBasedRlEnv, step: int) -> None:
  """Require the batched contact reads to equal the previous per-sensor loops."""
  legacy_flags, legacy_forces = _legacy_wheel_ground(env)
  flags = wheel_contact_flags(env)
  forces = wheel_contact_force(env)
  _require_same(flags, legacy_flags, "wheel flags", step, 0)
  _require_same(forces, legacy_forces, "wheel forces", step, 0)
  _require_same(wheel_contact_flags(env), flags, "wheel flag cache", step, 0)
  _require_same(wheel_contact_force(env), forces, "wheel force cache", step, 0)
  _require_same(
    wheel_wheel_collision(env), _legacy_wheel_pairs(env), "wheel pairs", step, 0
  )


def _legacy_wheel_ground(env: ManagerBasedRlEnv):
  """Previous eight-sensor loop, one kernel launch per wheel."""
  flags = []
  normals = []
  for index in range(8):
    sensor = env.scene.sensors[f"wheel_ground_{index}"]
    flag, normal = _legacy_sensor_flag(sensor)
    flags.append(flag)
    normals.append(normal)
  flag_row = torch.stack(flags, dim=-1)
  force_row = torch.stack(normals, dim=-1) / _ROBOT_WEIGHT_N
  return _legacy_finite(flag_row), _legacy_finite(force_row)


def _legacy_sensor_flag(sensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Previous flag and summed normal for one wheel sensor."""
  found = sensor.data.found
  force = sensor.data.force
  if found.ndim == 1:
    found = found.unsqueeze(-1)
  if force.ndim == 2:
    force = force.unsqueeze(1)
  active = found > 0
  normal = _legacy_normal(sensor, force) * active.to(dtype=force.dtype)
  return active.any(dim=-1).to(dtype=torch.float32), normal.sum(dim=-1)


def _legacy_normal(sensor, force: torch.Tensor) -> torch.Tensor:
  """Previous normal load, contact frame or world frame."""
  cfg = sensor.cfg
  reduce = getattr(cfg, "reduce", "maxforce")
  if reduce == "netforce" or bool(getattr(cfg, "global_frame", False)):
    return force[..., 2].clamp_min(0.0)
  return force[..., 0].abs()


def _legacy_wheel_pairs(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Previous pair count, added one sensor at a time."""
  total = None
  for name, sensor in env.scene.sensors.items():
    if not name.startswith("wheel_pair_") or not isinstance(sensor, ContactSensor):
      continue
    found = sensor.data.found
    hits = (found > 0).any(dim=-1).float()
    total = hits if total is None else total + hits
  if total is None:
    return torch.zeros(env.num_envs, device=env.device)
  return total


def _legacy_finite(values: torch.Tensor) -> torch.Tensor:
  """Previous non-finite replacement."""
  return torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def _match_body_quat(env: ManagerBasedRlEnv, step: int) -> None:
  """Require the int body index to equal the old list index."""
  asset_cfg = env.reward_manager.get_term_cfg("upright").params["asset_cfg"]
  asset = env.scene[asset_cfg.name]
  body_ids = asset_cfg.body_ids
  listed = asset.data.body_link_quat_w[:, body_ids, :].squeeze(1)
  _require_same(listed, _body_quat_w(asset, asset_cfg), "body quat", step, 0)


def _require_same(
  actual: torch.Tensor,
  expected: torch.Tensor,
  name: str,
  step: int,
  substep: int,
) -> None:
  """Exit on the first tensor that is not bitwise equal."""
  if actual.shape == expected.shape and torch.equal(actual, expected):
    return
  detail = _mismatch_detail(actual, expected)
  raise SystemExit(
    f"parity {name} step {step} substep {substep}: "
    f"shape {tuple(actual.shape)} vs {tuple(expected.shape)}, {detail}"
  )


def _mismatch_detail(actual: torch.Tensor, expected: torch.Tensor) -> str:
  """A short count or magnitude for one failed parity tensor."""
  if actual.shape != expected.shape or actual.dtype == torch.bool:
    return "values differ"
  return f"max abs {float((actual - expected).abs().max()):.3g}"


def _walter_syncs(env: ManagerBasedRlEnv, action: torch.Tensor) -> list[str]:
  """Host syncs whose stack runs through ``walter_rl``, from one policy step."""
  torch.cuda.synchronize()
  torch.cuda.set_sync_debug_mode("warn")
  try:
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      env.step(action)
  finally:
    torch.cuda.set_sync_debug_mode("default")
  return [
    f"  {item.filename}:{item.lineno}: {item.message}"
    for item in caught
    if "src/walter_rl" in str(item.message) or "src/walter_rl" in item.filename
  ]


def _parse_args() -> argparse.Namespace:
  """Four subcommands. Fingerprint either writes a file or checks one."""
  parser = argparse.ArgumentParser(description=__doc__)
  commands = parser.add_subparsers(dest="command", required=True)
  fingerprint = commands.add_parser("fingerprint")
  fingerprint.add_argument("--out", type=str)
  fingerprint.add_argument("--compare", type=str)
  fingerprint.add_argument("--against", type=str)
  commands.add_parser("parity")
  commands.add_parser("speed")
  summary = commands.add_parser("train-summary")
  summary.add_argument("--run-dir", type=str, required=True)
  args = parser.parse_args()
  if args.command == "fingerprint":
    _check_fingerprint_args(args)
  return args


def _check_fingerprint_args(args: argparse.Namespace) -> None:
  """Require exactly one of a new file, a live compare, or a file compare."""
  if args.against is not None and args.compare is None:
    raise SystemExit("--against needs --compare.")
  if args.out is None and args.compare is None:
    raise SystemExit("fingerprint needs --out or --compare.")
  if args.out is not None and args.compare is not None:
    raise SystemExit("fingerprint takes --out or --compare, not both.")


if __name__ == "__main__":
  main()
