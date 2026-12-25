"""Barrier sub-terrain for the teacher curriculum.

Tile frame matches ``TerrainGenerator``: local ``(0, 0, 0)`` is the minimum
corner, ``size[0]`` is the x extent, and ``size[1]`` is the y extent. A robot
spawned at ``origin`` with yaw 0 faces +x and meets the barrier head-on.

Each difficulty row holds one rectangular prism. The box is
:data:`BARRIER_DEPTH_M` deep along +x, spans the inner width between the
side borders, and stands at that row's height in meters. The faces that
meet the floor are vertical. A height under about 1 mm is omitted so a
zero rise cannot emit a zero-size box. A floor box covers the tile at z=0.

``origin`` is on flat ground before the barrier, at ``y = size[1] / 2``
and ``z = 0``. It sits one spawn clearance back from the leading face, and
the layout keeps that much flat ground behind the origin too. Clearance
covers the yawed wheel envelope plus the ±0.5 m reset box.

The crossing x is recorded under the same ``bump_centers`` keys and
``speed_bump_center_*`` geom names the bump curriculum already reads, so
promote still waits until the body passes the barrier center.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field

import mujoco
import numpy as np

from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput
from mjlab.terrains.utils import make_plane

from walter_rl.tasks.velocity.mdp.speed_bump import row_from_difficulty

BARRIER_DEPTH_M = 1.0
BARRIER_BORDER_M = 1.0
_ROW_COUNT = 10
_MIN_HEIGHT_M = 1e-3
_STEP_EMBED_M = 0.01
_WHEEL_RADIUS_M = 0.11
_FRONT_WHEEL_X_M = 0.645
_FRONT_WHEEL_Y_M = 0.295
_RESET_HALF_M = 0.5
_SPAWN_PAD_M = 0.02
_SPAWN_CLEARANCE_M = (
  math.hypot(_FRONT_WHEEL_X_M, _FRONT_WHEEL_Y_M)
  + _WHEEL_RADIUS_M
  + _RESET_HALF_M
  + _SPAWN_PAD_M
)
_TAN = (0.72, 0.62, 0.38, 1.0)
_FLOOR = (0.5, 0.5, 0.5, 1.0)


def configured_barrier_height(cfg: SubTerrainCfg, row: int) -> float:
  """Barrier height in meters for curriculum row ``row``."""
  heights = getattr(cfg, "height_m", None)
  if not heights or len(heights) != _ROW_COUNT:
    raise ValueError(
      f"height_m must have {_ROW_COUNT} entries. Got {0 if not heights else len(heights)}."
    )
  if row < 0 or row >= _ROW_COUNT:
    raise ValueError(f"Barrier row must be in 0..9. Got {row}.")
  return float(heights[row])


def barrier_center_x(size_x: float, border: float, depth: float) -> float:
  """Tile-frame center x of the single barrier on a tile of length ``size_x``."""
  _check_layout(size_x, border, depth)
  return _approach_m(border) + depth * 0.5


@dataclass(kw_only=True)
class BarrierCfg(SubTerrainCfg):
  """One 1 m deep wall across the tile, crossed by driving +x.

  Height comes from ``height_m``, one meter value per curriculum row.
  Depth stays :data:`BARRIER_DEPTH_M`. The strip fills the inner width
  between the side borders, matching the square speed-bump span.
  """

  size: tuple[float, float] = (8.0, 8.0)
  """Patch extents ``(x, y)`` in meters. The generator overwrites this."""
  terrain_name: str = ""
  """Key prefix for recorded centers. Empty uses the class name."""
  bump_centers: dict[str, list[float]] = field(
    default_factory=dict, compare=False, repr=False
  )
  """Tile-frame center x lists, keyed by tile id and ``row:{row}``."""
  border_width: float = BARRIER_BORDER_M
  """Flat margin on every edge, in meters. The barrier fills the inner width."""
  depth_m: float = BARRIER_DEPTH_M
  """Box depth along the drive direction, in meters."""
  height_m: tuple[float, ...] = ()
  """Height of each row in meters. Length must be the curriculum row count."""

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    """Build one barrier tile. See the module docstring for the origin."""
    del rng
    row = row_from_difficulty(difficulty)
    height = configured_barrier_height(self, row)
    _check_layout(self.size[0], self.border_width, self.depth_m)
    if self.size[1] <= 2.0 * self.border_width:
      raise ValueError(
        f"Border {self.border_width} leaves no inner width on a {self.size} tile."
      )
    centers = [barrier_center_x(self.size[0], self.border_width, self.depth_m)]
    tile_id = uuid.uuid4().hex
    _remember(self, tile_id, row, centers)
    origin = _origin(self.size, centers, self.depth_m)
    body = _terrain_body(spec)
    geometries: list[TerrainGeometry] = []
    _add_floor(body, self.size, geometries)
    if height >= _MIN_HEIGHT_M:
      _add_barrier(body, self, centers[0], height, geometries)
    _add_center_marks(body, tile_id, centers, self.size[1] * 0.5, geometries)
    output = TerrainOutput(origin=origin, geometries=geometries)
    output.bump_center_x = list(centers)
    output.bump_tile_id = tile_id
    return output


def _check_layout(size_x: float, border: float, depth: float) -> None:
  """Reject a tile that cannot hold the approach, the box, and the tail."""
  if size_x <= 0.0 or border < 0.0 or depth <= 0.0:
    raise ValueError(
      f"Barrier tile, border, and depth must be usable. "
      f"Got size_x={size_x}, border={border}, depth={depth}."
    )
  leading = _approach_m(border)
  if leading + depth > size_x - border + 1e-9:
    raise ValueError(
      f"A {depth:g} m barrier does not fit after the approach on a {size_x:g} m tile."
    )


def _approach_m(border: float) -> float:
  """X where the flat approach ends. Holds the origin and a clearance ahead."""
  return max(border, 2.0 * _SPAWN_CLEARANCE_M)


def _origin(
  size: tuple[float, float], centers: list[float], depth: float
) -> np.ndarray:
  """Spawn on the approach, one clearance back from the barrier face."""
  y = size[1] * 0.5
  leading = centers[0] - depth * 0.5
  origin_x = leading - _SPAWN_CLEARANCE_M
  if origin_x < _SPAWN_CLEARANCE_M:
    origin_x = min(_SPAWN_CLEARANCE_M, leading * 0.5)
  return np.array([origin_x, y, 0.0])


def _remember(cfg: SubTerrainCfg, tile_id: str, row: int, centers: list[float]) -> None:
  """Store the tile-frame center x for this tile and its difficulty row."""
  recorded: dict[str, list[float]] = getattr(cfg, "bump_centers")
  recorded[tile_id] = [float(x) for x in centers]
  recorded[f"row:{row}"] = [float(x) for x in centers]


def _terrain_body(spec: mujoco.MjSpec) -> mujoco.MjsBody:
  """Return the terrain body, creating it when the caller did not."""
  body = spec.body("terrain")
  if body is None:
    return spec.worldbody.add_body(name="terrain")
  return body


def _add_floor(
  body: mujoco.MjsBody,
  size: tuple[float, float],
  geometries: list[TerrainGeometry],
) -> None:
  """Gray slab covering the tile at z=0."""
  for geom in make_plane(body, size, 0.0, center_zero=False):
    geom.rgba[:] = _FLOOR
    geometries.append(TerrainGeometry(geom=geom, color=_FLOOR))


def _add_barrier(
  body: mujoco.MjsBody,
  cfg: BarrierCfg,
  center_x: float,
  height: float,
  geometries: list[TerrainGeometry],
) -> None:
  """One prism: vertical faces, top at ``height``, sunk into the floor."""
  inner_width = cfg.size[1] - 2.0 * cfg.border_width
  half_z = (height + _STEP_EMBED_M) * 0.5
  center_z = (height - _STEP_EMBED_M) * 0.5
  geom = body.add_geom(
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=(cfg.depth_m * 0.5, inner_width * 0.5, half_z),
    pos=(float(center_x), cfg.size[1] * 0.5, center_z),
  )
  geom.rgba[:] = _TAN
  geometries.append(TerrainGeometry(geom=geom, color=_TAN))


def _add_center_marks(
  body: mujoco.MjsBody,
  tile_id: str,
  centers: list[float],
  y: float,
  geometries: list[TerrainGeometry],
) -> None:
  """Record the crossing x under the names the bump curriculum already reads."""
  for index, x in enumerate(centers):
    name = f"speed_bump_center_{tile_id}_{index}"
    body.add_site(
      name=name,
      pos=[float(x), float(y), 0.0],
      size=[0.04, 0.04, 0.04],
      type=mujoco.mjtGeom.mjGEOM_SPHERE,
      rgba=[0.95, 0.45, 0.1, 0.35],
      group=5,
    )
    marker = body.add_geom(
      name=name,
      type=mujoco.mjtGeom.mjGEOM_SPHERE,
      size=[0.02, 0.02, 0.02],
      pos=[float(x), float(y), 0.0],
      group=5,
    )
    marker.contype = 0
    marker.conaffinity = 0
    marker.rgba[:] = (0.0, 0.0, 0.0, 0.0)
    geometries.append(TerrainGeometry(geom=marker))
