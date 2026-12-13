"""Terraced stairs for the teacher curriculum.

Tile frame matches ``TerrainGenerator``: local ``(0, 0, 0)`` is the minimum
corner, ``size[0]`` is the x extent, and ``size[1]`` is the y extent. A robot
spawned at ``origin`` with yaw 0 faces +x and climbs. Each flight is four
risers, then a 2 m landing, and that pattern repeats until another flight
does not fit. The tail of the tile stays at the height of the last flight.

The spawn is on the flat approach at ground level, one wheel-clearance back
from the first riser, with that same clearance behind the origin. The
clearance matches the speed-bump pad: the yawed wheel envelope plus the
±0.5 m reset box.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput
from mjlab.utils.color import brand_ramp

TERRACE_FLIGHT_STEPS = 4
TERRACE_LANDING_M = 2.0
TERRACE_STEP_WIDTH_M = 0.3
_BASE_M = 0.05
_EMBED_M = 0.01
_MIN_RISE_M = 1e-4
_FRONT_WHEEL_X_M = 0.645
_FRONT_WHEEL_Y_M = 0.295
_WHEEL_RADIUS_M = 0.11
_RESET_HALF_M = 0.5
_SPAWN_PAD_M = 0.02
_SPAWN_CLEARANCE_M = (
  math.hypot(_FRONT_WHEEL_X_M, _FRONT_WHEEL_Y_M)
  + _WHEEL_RADIUS_M
  + _RESET_HALF_M
  + _SPAWN_PAD_M
)
_ORANGE = (0.92, 0.48, 0.12)
_FLOOR = (0.5, 0.5, 0.5, 1.0)
_LANDING = (0.78, 0.72, 0.62, 1.0)


@dataclass(frozen=True)
class TerraceSpan:
  """One slab along +x. ``top`` is the walking surface, in meters."""

  x0: float
  x1: float
  top: float
  kind: str


def terrace_profile(
  length: float,
  step_height: float,
  *,
  step_width: float = TERRACE_STEP_WIDTH_M,
  flight_steps: int = TERRACE_FLIGHT_STEPS,
  landing_m: float = TERRACE_LANDING_M,
  clearance: float = _SPAWN_CLEARANCE_M,
) -> tuple[tuple[TerraceSpan, ...], float]:
  """Return the slabs along +x and the spawn x on the approach.

  ``step_height`` is one riser. A flight that does not fit is left off, and
  a non-positive riser is a single flat slab with the spawn at mid-tile.
  """
  if length <= 0.0 or step_width <= 0.0 or flight_steps < 1 or landing_m < 0.0:
    raise ValueError(
      f"Terrace length, step width, and flight must be positive. "
      f"Got length={length}, step_width={step_width}, flight_steps={flight_steps}."
    )
  flight = flight_steps * step_width
  if step_height <= _MIN_RISE_M or flight > length:
    return _flat_tile(length)
  first = _first_riser(length, flight, clearance)
  if first + flight > length + 1e-9:
    return _flat_tile(length)
  spans = _spans(length, first, step_height, step_width, flight_steps, landing_m, flight)
  return tuple(spans), _origin_x(first, clearance, length)


@dataclass(kw_only=True)
class TerraceStairsCfg(SubTerrainCfg):
  """Four rising steps, a 2 m landing, then the same again along +x.

  Step height follows the Stair height control, the same range as the pyramids.
  Flight length, landing, and tread come from the Terrain tab.
  """

  step_height_range: tuple[float, float] = (0.06, 0.22)
  step_width: float = TERRACE_STEP_WIDTH_M
  flight_steps: int = TERRACE_FLIGHT_STEPS
  landing_m: float = TERRACE_LANDING_M

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    """Build the terrace for this difficulty and return the approach spawn."""
    del rng
    low, high = self.step_height_range
    height = low + float(difficulty) * (high - low)
    spans, origin_x = terrace_profile(
      float(self.size[0]),
      height,
      step_width=self.step_width,
      flight_steps=self.flight_steps,
      landing_m=self.landing_m,
    )
    body = _terrain_body(spec)
    geometries = _build_geometries(body, spans, float(self.size[1]))
    origin = np.array([origin_x, float(self.size[1]) * 0.5, 0.0])
    return TerrainOutput(origin=origin, geometries=geometries)


def _flat_tile(length: float) -> tuple[tuple[TerraceSpan, ...], float]:
  """One ground slab and a spawn at the tile center."""
  return (TerraceSpan(0.0, length, 0.0, "approach"),), length * 0.5


def _first_riser(length: float, flight: float, clearance: float) -> float:
  """X of the first riser. Prefer a full clearance on both sides of the spawn."""
  preferred = 2.0 * clearance
  if preferred + flight <= length:
    return preferred
  return max(0.0, length - flight)


def _origin_x(first_riser: float, clearance: float, length: float) -> float:
  """Spawn x, one clearance behind the first riser and inside the tile."""
  if first_riser >= length - 1e-6:
    return length * 0.5
  origin_x = first_riser - clearance
  if origin_x < clearance:
    return min(clearance, first_riser * 0.5)
  return origin_x


def _spans(
  length: float,
  first: float,
  step_height: float,
  step_width: float,
  flight_steps: int,
  landing_m: float,
  flight: float,
) -> list[TerraceSpan]:
  """Approach, then as many flights and landings as the tile holds."""
  spans: list[TerraceSpan] = []
  if first > 1e-9:
    spans.append(TerraceSpan(0.0, first, 0.0, "approach"))
  x = first
  height = 0.0
  while x + flight <= length + 1e-9:
    x, height = _add_flight(spans, x, height, flight_steps, step_width, step_height)
    x = _add_landing(spans, x, min(x + landing_m, length), height)
  _fill_tail(spans, x, length, height)
  return spans


def _add_flight(
  spans: list[TerraceSpan],
  x: float,
  height: float,
  flight_steps: int,
  step_width: float,
  step_height: float,
) -> tuple[float, float]:
  """Append one flight of rising treads. Return the x and height after it."""
  for _ in range(flight_steps):
    height += step_height
    spans.append(TerraceSpan(x, x + step_width, height, "step"))
    x += step_width
  return x, height


def _add_landing(spans: list[TerraceSpan], x0: float, x1: float, height: float) -> float:
  """Append the flat after a flight. A zero-length tail adds nothing."""
  if x1 <= x0 + 1e-9:
    return x0
  spans.append(TerraceSpan(x0, x1, height, "landing"))
  return x1


def _fill_tail(spans: list[TerraceSpan], x: float, length: float, height: float) -> None:
  """Extend the last surface to the tile edge when a flight will not fit."""
  if x >= length - 1e-9:
    return
  if spans and spans[-1].kind == "landing" and abs(spans[-1].x1 - x) < 1e-6:
    spans[-1] = TerraceSpan(spans[-1].x0, length, height, "landing")
    return
  spans.append(TerraceSpan(x, length, height, "landing"))


def _terrain_body(spec: mujoco.MjSpec) -> mujoco.MjsBody:
  """Return the terrain body, creating it when the caller did not."""
  body = spec.body("terrain")
  if body is None:
    return spec.worldbody.add_body(name="terrain")
  return body


def _build_geometries(
  body: mujoco.MjsBody,
  spans: tuple[TerraceSpan, ...] | list[TerraceSpan],
  width: float,
) -> list[TerrainGeometry]:
  """Solid boxes for each slab. Neighbors overlap by ``_EMBED_M`` along x."""
  geometries: list[TerrainGeometry] = []
  step_count = sum(span.kind == "step" for span in spans)
  step_index = 0
  last = len(spans) - 1
  for index, span in enumerate(spans):
    color = _span_color(span, step_index, step_count)
    if span.kind == "step":
      step_index += 1
    x0, x1 = _box_x(span, index == last)
    _add_box(body, x0, x1, width, span.top, color, geometries)
  return geometries


def _span_color(
  span: TerraceSpan,
  step_index: int,
  step_count: int,
) -> tuple[float, float, float, float]:
  """Gray approach, stone landing, and an orange ramp up the flights."""
  if span.kind == "approach":
    return _FLOOR
  if span.kind == "landing":
    return _LANDING
  ramp = step_index / max(step_count - 1, 1)
  return brand_ramp(_ORANGE, ramp)


def _box_x(span: TerraceSpan, is_last: bool) -> tuple[float, float]:
  """Slab extent. Every box but the last overlaps the next seam."""
  if is_last:
    return span.x0, span.x1
  return span.x0, span.x1 + _EMBED_M


def _add_box(
  body: mujoco.MjsBody,
  x0: float,
  x1: float,
  width: float,
  top: float,
  color: tuple[float, float, float, float],
  geometries: list[TerrainGeometry],
) -> None:
  """One box from the buried base up to ``top``, across the full tile width."""
  if x1 - x0 <= 1e-6 or width <= 0.0:
    return
  z0 = -_BASE_M
  z1 = max(top, 0.0)
  geom = body.add_geom(
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=((x1 - x0) * 0.5, width * 0.5, (z1 - z0) * 0.5),
    pos=((x0 + x1) * 0.5, width * 0.5, (z0 + z1) * 0.5),
  )
  geom.rgba[:] = color
  geometries.append(TerrainGeometry(geom=geom, color=color))
