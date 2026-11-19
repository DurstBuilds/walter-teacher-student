"""Iteration schedule for the privileged teacher's cost of transport.

Phase A is iterations ``[0, 300)``: the cost-of-transport weight is 0 and
terrain columns stay locked. Phase B is ``[300, 1500)``: the weight ramps
from 0 at iteration 300 to ``0.05`` at iteration 1500, and columns unlock
at 300. Phase C is ``[1500, 3000)``: the weight ramps from ``0.05`` to
``0.1``. Phase D is iteration 3000 onward: the weight holds at ``0.1``.

Iteration 300 is the first step of phase B, so the ramp value there is 0.
Iteration 1500 is the first step of phase C, so the weight is ``0.05``.
Iteration 3000 is the first step of phase D, so the weight is ``0.1``.
"""

from __future__ import annotations

# Must match ``privileged_teacher_ppo_runner_cfg`` ``num_steps_per_env``.
# Ten steps at the 10 Hz teacher rate is one second of rollout per update.
STEPS_PER_ITER = 10
PHASE_A_END = 300
PHASE_B_END = 1500
PHASE_C_END = 3000
COT_MID = 0.1
COT_FINAL = 0.25

__all__ = [
  "COT_FINAL",
  "COT_MID",
  "PHASE_A_END",
  "PHASE_B_END",
  "PHASE_C_END",
  "STEPS_PER_ITER",
  "cot_weight",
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


def cot_weight(iteration: int) -> float:
  """Non-negative cost-of-transport weight for this learning iteration.

  The reward already returns the negative cost, so this weight stays
  non-negative and the product is a penalty.

  - iteration < 300: ``0``
  - 300 <= iteration < 1500: linear ``0`` to ``0.05``
  - 1500 <= iteration < 3000: linear ``0.05`` to ``0.1``
  - iteration >= 3000: ``0.1``

  Iteration 300 is the start of the phase-B ramp, so the weight is 0.
  Iteration 1500 is ``0.05``. Iteration 3000 is ``0.1``.
  """
  if iteration < PHASE_A_END:
    return 0.0
  if iteration < PHASE_B_END:
    return _linear(iteration, PHASE_A_END, PHASE_B_END, 0.0, COT_MID)
  if iteration < PHASE_C_END:
    return _linear(iteration, PHASE_B_END, PHASE_C_END, COT_MID, COT_FINAL)
  return COT_FINAL


def terrain_columns_unlocked(iteration: int) -> bool:
  """True once resets may use every terrain column.

  False for iteration < 300. Iteration 300 is the first unlocked step.
  """
  return iteration >= PHASE_A_END


def schedule_phase(iteration: int) -> str:
  """Return ``A``, ``B``, ``C``, or ``D`` for this learning iteration.

  Boundaries match :func:`cot_weight`. Iteration 300 is phase B, 1500 is
  phase C, and 3000 is phase D.
  """
  if iteration < PHASE_A_END:
    return "A"
  if iteration < PHASE_B_END:
    return "B"
  if iteration < PHASE_C_END:
    return "C"
  return "D"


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
