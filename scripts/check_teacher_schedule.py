"""Check the COT weight knots and the speed-bump height table.

Exits non-zero when a knot or a listed row height is wrong.
"""

from __future__ import annotations

from walter_rl.tasks.velocity.mdp.speed_bump import bump_height
from walter_rl.tasks.velocity.mdp.teacher_schedule import cot_weight

_COT_KNOTS = ((0, 0.0), (1500, 0.05), (3000, 0.1))
_BUMP_ROWS = {
  0: 0.022,
  1: 0.044,
  3: 0.088,
  4: 0.110,
  6: 0.176,
  9: 0.275,
}
_HEIGHT_TOLERANCE_M = 1.0e-6


def main() -> None:
  """Assert the schedule knots and bump heights, then print one pass line."""
  for iteration, weight in _COT_KNOTS:
    actual = cot_weight(iteration)
    if actual != weight:
      raise SystemExit(
        f"cot_weight({iteration}) is {actual}, expected {weight}."
      )
  for row, height in _BUMP_ROWS.items():
    actual = bump_height(row)
    if abs(actual - height) > _HEIGHT_TOLERANCE_M:
      raise SystemExit(
        f"bump_height({row}) is {actual}, expected {height}."
      )
  print("teacher schedule passed")


if __name__ == "__main__":
  main()
