"""Iteration schedule for the privileged teacher's cost of transport.

Phase A is iterations ``[0, 300)``: the cost-of-transport weight is 0 and
terrain columns stay locked. Phase B is ``[300, 1500)``: the weight ramps
from 0 at iteration 300 to ``COT_MID`` (−0.1) at iteration 1500, and columns
unlock at 300. Phase C is ``[1500, 3000)``: the weight ramps from −0.1 to
``COT_FINAL`` (−0.25). Phase D is iteration 3000 onward: the weight holds
at −0.25.

The reward returns a positive cost, so these negative weights are the
penalty. Iteration 300 is the first step of phase B, so the ramp value
there is 0. Iteration 1500 is the first step of phase C, so the weight is
−0.1. Iteration 3000 is the first step of phase D, so the weight is −0.25.
"""

from __future__ import annotations

from collections.abc import Sequence

# Must match ``privileged_teacher_ppo_runner_cfg`` ``num_steps_per_env``.
# Fifty steps at the 50 Hz teacher rate is one second of rollout per update.
STEPS_PER_ITER = 50
PHASE_A_END = 300
DEFAULT_SPEED_BUMP_UNLOCK = PHASE_A_END
PHASE_B_END = 1500
PHASE_C_END = 3000
COT_MID = -0.1
COT_FINAL = -0.25
# Hold 0 through phase A, then ramp. The last knot is held forever.
DEFAULT_KNOTS = (
  (0, 0.0),
  (PHASE_A_END, 0.0),
  (PHASE_B_END, COT_MID),
  (PHASE_C_END, COT_FINAL),
)

__all__ = [
  "COT_FINAL",
  "COT_MID",
  "DEFAULT_KNOTS",
  "DEFAULT_SPEED_BUMP_UNLOCK",
  "PHASE_A_END",
  "PHASE_B_END",
  "PHASE_C_END",
  "STEPS_PER_ITER",
  "cot_weight",
  "knot_value",
  "learning_iteration",
  "schedule_phase",
  "terrain_columns_unlocked",
]


def learning_iteration(
  common_step_counter: int,
  steps_per_iter: int = STEPS_PER_ITER,
) -> int:
  """PPO iteration from the environment step counter.

  ``steps_per_iter`` is ``num_steps_per_env``. The counter counts
  environment steps, so the iteration is integer division by that width.
  """
  return common_step_counter // steps_per_iter


def cot_weight(
  iteration: int,
  knots: Sequence[Sequence[float]] | None = None,
) -> float:
  """Cost-of-transport weight for this learning iteration.

  The reward returns a positive cost, so a negative weight is the penalty.
  See :func:`knot_value`.
  """
  return knot_value(iteration, knots)


def knot_value(
  iteration: int,
  knots: Sequence[Sequence[float]] | None = None,
) -> float:
  """Piecewise-linear schedule value for this learning iteration.

  With ``knots`` omitted, the built-in cost-of-transport ramp is:

  - iteration < 300: ``0``
  - 300 <= iteration < 1500: linear ``0`` to ``COT_MID`` (−0.1)
  - 1500 <= iteration < 3000: linear ``−0.1`` to ``COT_FINAL`` (−0.25)
  - iteration >= 3000: ``−0.25``

  Iteration 300 is the start of the phase-B ramp, so the weight is 0.
  Iteration 1500 is −0.1. Iteration 3000 is −0.25.

  ``knots`` is a list of ``(iteration, value)`` points. The value is the
  first point up through that iteration, linear between points, and the
  last point from its iteration on. :data:`DEFAULT_KNOTS` matches the
  built-in ramp.
  """
  if knots is None:
    return _builtin_cot_weight(iteration)
  return _knot_value(iteration, knots)


def terrain_columns_unlocked(iteration: int, unlock_at: int | None = None) -> bool:
  """True once resets may use every terrain column.

  False for iteration < 300 when ``unlock_at`` is omitted. Iteration 300 is
  the first unlocked step. ``unlock_at`` moves that boundary.
  """
  limit = PHASE_A_END if unlock_at is None else unlock_at
  return iteration >= limit


def schedule_phase(
  iteration: int,
  knots: Sequence[Sequence[float]] | None = None,
) -> str:
  """Return ``A``, ``B``, ``C``, or ``D`` for this learning iteration.

  Boundaries match :func:`cot_weight`. Iteration 300 is phase B, 1500 is
  phase C, and 3000 is phase D. ``knots`` uses each point after the first
  as the next phase boundary.
  """
  if knots is None:
    return _builtin_phase(iteration)
  return _knot_phase(iteration, knots)


def _builtin_cot_weight(iteration: int) -> float:
  """Built-in ramp. Kept separate so a knot list cannot change it."""
  if iteration < PHASE_A_END:
    return 0.0
  if iteration < PHASE_B_END:
    return _linear(iteration, PHASE_A_END, PHASE_B_END, 0.0, COT_MID)
  if iteration < PHASE_C_END:
    return _linear(iteration, PHASE_B_END, PHASE_C_END, COT_MID, COT_FINAL)
  return COT_FINAL


def _builtin_phase(iteration: int) -> str:
  """Phase letter for the built-in boundaries."""
  if iteration < PHASE_A_END:
    return "A"
  if iteration < PHASE_B_END:
    return "B"
  if iteration < PHASE_C_END:
    return "C"
  return "D"


def _knot_value(iteration: int, knots: Sequence[Sequence[float]]) -> float:
  """Piecewise linear value. The last knot is held after its iteration."""
  points = _knot_points(knots)
  if iteration <= points[0][0]:
    return points[0][1]
  for index in range(len(points) - 1):
    start_i, start_v = points[index]
    end_i, end_v = points[index + 1]
    if iteration < end_i:
      return _linear(iteration, start_i, end_i, start_v, end_v)
  return points[-1][1]


def _knot_phase(iteration: int, knots: Sequence[Sequence[float]]) -> str:
  """Phase letter from the knot iterations after the first."""
  bounds = [point[0] for point in _knot_points(knots)[1:]]
  labels = ("A", "B", "C", "D")
  for label, bound in zip(labels, bounds):
    if iteration < bound:
      return label
  return labels[min(len(bounds), 3)]


def _knot_points(knots: Sequence[Sequence[float]]) -> list[tuple[int, float]]:
  """Copy knots as ``(iteration, weight)`` pairs."""
  return [(int(item[0]), float(item[1])) for item in knots]


def _linear(
  iteration: int,
  start: int,
  end: int,
  start_value: float,
  end_value: float,
) -> float:
  """Value on the ramp that is ``start_value`` at ``start``.

  Callers leave ``end`` to the next phase. That phase begins at
  ``end_value``, so the schedule is continuous without evaluating this
  ramp on the endpoint.
  """
  progress = (iteration - start) / (end - start)
  return start_value + progress * (end_value - start_value)
