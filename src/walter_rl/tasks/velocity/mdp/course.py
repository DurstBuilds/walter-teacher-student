"""One straight evaluation lane, driven in +x.

Sections, in order: a flat run-up, a sine wave, one box speed bump, stairs
up and back down to the ground, then a flat finish. A meter of flat sits
between the wave, the bump, and the stairs. The lane is 6 m wide and every
feature spans it, so the robot drives over them.

The wave section is 4 m. Two wavelengths of 1.5 m fill the middle 3 m at
10 cm amplitude, with 0.5 m of flat at each end so the sine meets the gaps
at z = 0. The bump is one box two wheel radii tall, 40 cm along x. The
stairs are four risers of that same height up, a 1 m landing, and four
risers back down. The last down riser lands on the finish, so that step is
not a raised box. From the spawn point to the end of the finish is about
16.5 m.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.terrains.heightfield_terrains import color_by_height
from mjlab.terrains.terrain_generator import (
  SubTerrainCfg,
  TerrainGeneratorCfg,
  TerrainGeometry,
  TerrainOutput,
)
from mjlab.utils.color import brand_ramp

from walter_rl.tasks.velocity.mdp.speed_bump import WHEEL_RADIUS_M

_LANE_WIDTH_M = 6.0
_RUN_UP_M = 3.0
_WAVE_SECTION_M = 4.0
_WAVE_AMPLITUDE_M = 0.10
_WAVE_WAVELENGTH_M = 1.5
_WAVE_SHOULDER_M = 0.5
_GAP_M = 1.0
_BUMP_SECTION_M = 3.0
# Eval obstacles are two wheel radii so a planted wheel cannot roll over them.
_OBSTACLE_HEIGHT_M = 2.0 * WHEEL_RADIUS_M
_BUMP_HEIGHT_M = _OBSTACLE_HEIGHT_M
_BUMP_TREAD_M = 0.40
_STAIR_RISE_M = _OBSTACLE_HEIGHT_M
_STAIR_TREAD_M = 0.35
_STAIR_RISERS = 4
_LANDING_M = 1.0
_FINISH_M = 2.0
_SPAWN_X_M = 1.0
_HFIELD_SCALE_M = 0.05
_SEAM_M = 0.02
_STEP_EMBED_M = 0.01
_FLOOR_THICKNESS_M = 1.0
_BASE_THICKNESS_M = 1.0
_FLOOR = (0.5, 0.5, 0.5, 1.0)
_BUMP_COLOR = (0.90, 0.30, 0.30, 1.0)
_STAIR_COLOR = (0.20, 0.45, 0.95)


@dataclass(frozen=True)
class _Span:
  """One section of the lane, in tile-frame x."""

  name: str
  x0: float
  x1: float


def course_spans() -> tuple[_Span, ...]:
  """Return each section from the start of the tile to the finish."""
  pieces = (
    ("run_up", _RUN_UP_M),
    ("wave", _WAVE_SECTION_M),
    ("gap_after_wave", _GAP_M),
    ("bump", _BUMP_SECTION_M),
    ("gap_after_bump", _GAP_M),
    ("stairs", stair_length_m()),
    ("finish", _FINISH_M),
  )
  cursor = 0.0
  spans: list[_Span] = []
  for name, length in pieces:
    spans.append(_Span(name, cursor, cursor + length))
    cursor += length
  return tuple(spans)


def stair_length_m() -> float:
  """Length of the raised stair flight, in meters.

  Four treads climb to the landing. Three treads descend. The fourth down
  riser is the drop from the last tread onto the finish.
  """
  ascent = _STAIR_RISERS * _STAIR_TREAD_M
  descent = (_STAIR_RISERS - 1) * _STAIR_TREAD_M
  return ascent + _LANDING_M + descent


def course_length_m() -> float:
  """Lane length along x, in meters."""
  return course_spans()[-1].x1


def course_spawn_m() -> tuple[float, float]:
  """Tile-frame spawn ``(x, y)`` on the run-up, facing +x."""
  return (_SPAWN_X_M, _LANE_WIDTH_M * 0.5)


def course_generator_cfg() -> TerrainGeneratorCfg:
  """One tile that holds the whole lane. No difficulty rows."""
  return TerrainGeneratorCfg(
    seed=42,
    size=(course_length_m(), _LANE_WIDTH_M),
    border_width=0.0,
    num_rows=1,
    num_cols=1,
    curriculum=False,
    sub_terrains={"course": CourseTerrainCfg(proportion=1.0)},
    add_lights=True,
  )


def _span(name: str) -> _Span:
  """Return the named section."""
  for span in course_spans():
    if span.name == name:
      return span
  raise KeyError(name)


@dataclass(kw_only=True)
class CourseTerrainCfg(SubTerrainCfg):
  """The evaluation lane as one sub-terrain.

  ``size`` is overwritten by the generator. It must match
  :func:`course_length_m` by :data:`_LANE_WIDTH_M`. The spawn origin is on
  the run-up, not the tile center.
  """

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    """Build the lane. Difficulty and the rng are unused."""
    del difficulty, rng
    self._check_size()
    body = spec.body("terrain")
    geometries: list[TerrainGeometry] = []
    self._add_floor(body, geometries)
    self._add_wave(spec, body, geometries)
    self._add_bump(body, geometries)
    self._add_stairs(body, geometries)
    spawn_x, spawn_y = course_spawn_m()
    origin = np.array([spawn_x, spawn_y, 0.0])
    return TerrainOutput(origin=origin, geometries=geometries)

  def _check_size(self) -> None:
    length, width = self.size
    if abs(length - course_length_m()) > 1e-6 or abs(width - _LANE_WIDTH_M) > 1e-6:
      raise ValueError(
        f"Course tile is {course_length_m()} m by {_LANE_WIDTH_M} m. Got {self.size}."
      )

  def _add_floor(self, body: mujoco.MjsBody, geometries: list[TerrainGeometry]) -> None:
    """Ground everywhere except the wave, which supplies its own surface."""
    wave = _span("wave")
    parts = (
      (0.0, wave.x0 + _SEAM_M),
      (wave.x1 - _SEAM_M, course_length_m()),
    )
    for x0, x1 in parts:
      _add_box(
        body,
        geometries,
        x0,
        x1 - x0,
        _FLOOR_THICKNESS_M,
        _LANE_WIDTH_M,
        0.0,
        _FLOOR,
        below=True,
      )

  def _add_wave(
    self,
    spec: mujoco.MjSpec,
    body: mujoco.MjsBody,
    geometries: list[TerrainGeometry],
  ) -> None:
    """Sine along x only. Shoulders stay at z = 0."""
    wave = _span("wave")
    grid, z_min, elevation = _wave_grid(wave.x1 - wave.x0)
    unique_id = uuid.uuid4().hex
    field = spec.add_hfield(
      name=f"course_wave_{unique_id}",
      size=[
        (wave.x1 - wave.x0) * 0.5,
        _LANE_WIDTH_M * 0.5,
        elevation,
        _BASE_THICKNESS_M,
      ],
      nrow=grid.shape[0],
      ncol=grid.shape[1],
      userdata=grid.astype(np.float32).flatten().tolist(),
    )
    material = color_by_height(spec, grid, unique_id, _wave_meters(wave.x1 - wave.x0))
    geom = body.add_geom(
      type=mujoco.mjtGeom.mjGEOM_HFIELD,
      hfieldname=field.name,
      pos=[(wave.x0 + wave.x1) * 0.5, _LANE_WIDTH_M * 0.5, z_min],
      material=material,
    )
    geometries.append(TerrainGeometry(geom=geom, hfield=field))

  def _add_bump(self, body: mujoco.MjsBody, geometries: list[TerrainGeometry]) -> None:
    """One full-width box, centered in the bump section."""
    bump = _span("bump")
    x0 = (bump.x0 + bump.x1) * 0.5 - _BUMP_TREAD_M * 0.5
    _add_box(
      body,
      geometries,
      x0,
      _BUMP_TREAD_M,
      _BUMP_HEIGHT_M,
      _LANE_WIDTH_M,
      _BUMP_HEIGHT_M,
      _BUMP_COLOR,
    )

  def _add_stairs(self, body: mujoco.MjsBody, geometries: list[TerrainGeometry]) -> None:
    """Four risers up, a landing, then back down to the finish."""
    x = _span("stairs").x0
    top = _STAIR_RISERS * _STAIR_RISE_M
    x = _add_flight(body, geometries, x, range(1, _STAIR_RISERS + 1))
    _add_box(
      body, geometries, x, _LANDING_M, top, _LANE_WIDTH_M, top, _step_color(1.0)
    )
    x += _LANDING_M
    _add_flight(body, geometries, x, range(_STAIR_RISERS - 1, 0, -1))


def _add_flight(
  body: mujoco.MjsBody,
  geometries: list[TerrainGeometry],
  x: float,
  heights: range,
) -> float:
  """Place one tread per riser index. Return the x just past the flight."""
  steps = list(heights)
  last = max(len(steps) - 1, 1)
  for index, step in enumerate(steps):
    height = step * _STAIR_RISE_M
    shade = 0.35 + 0.65 * (index / last)
    _add_box(
      body,
      geometries,
      x,
      _STAIR_TREAD_M,
      height,
      _LANE_WIDTH_M,
      height,
      _step_color(shade),
    )
    x += _STAIR_TREAD_M
  return x


def _step_color(shade: float) -> tuple[float, float, float, float]:
  """Blue ramp. ``shade`` is in ``[0, 1]``."""
  return brand_ramp(_STAIR_COLOR, shade)


def _add_box(
  body: mujoco.MjsBody,
  geometries: list[TerrainGeometry],
  x0: float,
  length: float,
  height: float,
  width: float,
  top: float,
  rgba: tuple[float, float, float, float],
  *,
  below: bool = False,
) -> None:
  """Add a full-width box. ``top`` is the top face. ``below`` hangs under z=0."""
  if length <= 0.0 or height <= 0.0:
    raise ValueError(f"Box length and height must be positive. Got {length}, {height}.")
  extra = 0.0 if below else _STEP_EMBED_M
  half_z = (height + extra) * 0.5
  center_z = top - half_z
  geom = body.add_geom(
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=(length * 0.5, width * 0.5, half_z),
    pos=(x0 + length * 0.5, width * 0.5, center_z),
  )
  geom.rgba[:] = rgba
  geometries.append(TerrainGeometry(geom=geom, color=rgba))


def _wave_meters(length: float) -> np.ndarray:
  """Surface height in meters, shape ``(nrow, ncol)`` with x along columns."""
  ncol = int(round(length / _HFIELD_SCALE_M)) + 1
  nrow = int(round(_LANE_WIDTH_M / _HFIELD_SCALE_M)) + 1
  xs = np.linspace(0.0, length, ncol)
  local = xs - _WAVE_SHOULDER_M
  sine = np.sin(2.0 * math.pi * local / _WAVE_WAVELENGTH_M)
  on_wave = (xs >= _WAVE_SHOULDER_M) & (xs <= length - _WAVE_SHOULDER_M)
  heights = np.where(on_wave, _WAVE_AMPLITUDE_M * sine, 0.0)
  return np.repeat(heights.reshape(1, ncol), nrow, axis=0)


def _wave_grid(length: float) -> tuple[np.ndarray, float, float]:
  """Normalized elevations, the geom z, and the elevation scale.

  MuJoCo maps column index to x and row index to y. A value of 0 sits on
  the geom z and 1 sits ``elevation`` above it, so the geom is placed at
  the lowest sample.
  """
  meters = _wave_meters(length)
  z_min = float(np.min(meters))
  z_max = float(np.max(meters))
  elevation = max(z_max - z_min, 1e-3)
  grid = (meters - z_min) / elevation
  return grid, z_min, elevation
