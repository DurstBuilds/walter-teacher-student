"""Speed-bump sub-terrains for the teacher curriculum.

Tile frame matches ``TerrainGenerator``: local ``(0, 0, 0)`` is the minimum
corner of the patch, ``size[0]`` is the x extent, and ``size[1]`` is the y
extent. The generator places that corner at a world position and adds it to
every geom position. A robot spawned at ``origin`` with yaw 0 faces +x and
meets the bumps head-on.

``origin`` is on flat ground before the first bump, at ``y = size[1] / 2``
and ``z = 0`` (the ground surface, same z convention as the flat box
terrain). It sits one spawn clearance back from the nearest footprint, and
the layout keeps that much flat ground behind the origin too. Clearance
covers the yawed wheel envelope plus the ±0.5 m reset box, so a wheel does
not start inside a bump. The slab ``x < leading`` is flat across the full
tile width, where ``leading`` is that nearest footprint edge.

Bump-center x positions are meters in this same tile frame. Read them with
:func:`bump_centers_for`. Each center's y is ``size[1] / 2``.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field

import mujoco
import numpy as np

from mjlab.terrains.heightfield_terrains import color_by_height
from mjlab.terrains.terrain_generator import (
  FlatPatchSamplingCfg,
  SubTerrainCfg,
  TerrainGeometry,
  TerrainOutput,
)
from mjlab.terrains.utils import make_plane
from mjlab.utils.color import brand_ramp

WHEEL_RADIUS_M = 0.11
ROBOT_LENGTH_M = 0.78
# Front wheel center in the back_torso frame at the zero pose. Full yaw
# swings this point through every heading, and reset_base then shifts the
# root by up to half a meter. The pad keeps the wheel skin off the bump.
_FRONT_WHEEL_X_M = 0.645
_FRONT_WHEEL_Y_M = 0.295
_RESET_HALF_M = 0.5
_SPAWN_PAD_M = 0.02
_SPAWN_CLEARANCE_M = (
  math.hypot(_FRONT_WHEEL_X_M, _FRONT_WHEEL_Y_M)
  + WHEEL_RADIUS_M
  + _RESET_HALF_M
  + _SPAWN_PAD_M
)

_ROW_COUNT = 10
_YAW_START_ROW = 4
_MIN_BUMP_HEIGHT_M = 1e-3
_MIN_HFIELD_ELEVATION_M = 1e-3
_MIN_BASE_THICKNESS_M = 0.05
_MIN_BOX_HALF_M = 1e-6
_STEP_EMBED_M = 0.01
_MAX_BUMPS = 64
_BLUE = (0.20, 0.45, 0.95)
_FLOOR = (0.5, 0.5, 0.5, 1.0)

# tile id -> centers, "{name}:row:{row}" -> centers, "{name}:{tile id}" -> centers.
# Values are tile-frame x meters. Later calls overwrite the row key.
_BUMP_CENTER_X: dict[str, tuple[float, ...]] = {}


@dataclass(frozen=True)
class _Strip:
  """One bump: center x and yaw about +z, in the tile frame."""

  x: float
  yaw: float


def configured_bump_height(cfg: SubTerrainCfg, row: int) -> float:
  """Bump height in meters. ``height_radii`` is in wheel radii when set.

  An empty ``height_radii`` uses :func:`bump_height`. A full table must
  have one entry per curriculum row.
  """
  radii = getattr(cfg, "height_radii", None)
  if not radii:
    return bump_height(row)
  if len(radii) != _ROW_COUNT:
    raise ValueError(
      f"height_radii must have {_ROW_COUNT} entries. Got {len(radii)}."
    )
  return float(radii[row]) * WHEEL_RADIUS_M


def bump_height(row: int) -> float:
  """Return bump height in meters for curriculum row ``row`` (0..9).

  Row 0 is ``0.2 R``. Rows 1–3, 4–6, and 7–9 are inclusive linear ranges
  ``0.4 R..0.8 R``, ``1.0 R..1.6 R``, and ``1.6 R..2.5 R``. ``R`` is
  :data:`WHEEL_RADIUS_M`. Rows 6 and 7 are both ``1.6 R``.
  """
  if row < 0 or row >= _ROW_COUNT:
    raise ValueError(f"Speed-bump row must be in 0..9. Got {row}.")
  radius = WHEEL_RADIUS_M
  if row == 0:
    return 0.2 * radius
  if row <= 3:
    return float(np.linspace(0.4 * radius, 0.8 * radius, 3)[row - 1])
  if row <= 6:
    return float(np.linspace(1.0 * radius, 1.6 * radius, 3)[row - 4])
  return float(np.linspace(1.6 * radius, 2.5 * radius, 3)[row - 7])


def row_from_difficulty(difficulty: float) -> int:
  """Map difficulty in ``[0, 1]`` to a row in ``0..9``.

  Curriculum mode passes ``difficulty = row / 9``.
  """
  row = int(round(float(difficulty) * (_ROW_COUNT - 1)))
  return int(np.clip(row, 0, _ROW_COUNT - 1))


def bump_centers_for(terrain_name_or_id: str) -> list[float]:
  """Return tile-frame bump-center x positions for one generated tile.

  ``function`` writes each tile under all of these keys. A later tile with
  the same row key overwrites that entry. Unknown keys return ``[]``.

  * ``tile_id`` — unique id for that call. Also the infix in
    ``speed_bump_center_{tile_id}_{i}``.
  * ``"{terrain_name}:row:{row}"`` — stable curriculum lookup. ``row`` is
    :func:`row_from_difficulty`. ``terrain_name`` is the cfg field of that
    name, or the class name when the field is empty. Set it to the
    sub-terrain dict key (``speed_bump_round``, ``speed_bump_square``).
  * ``"{terrain_name}:{tile_id}"`` — the same centers, namespaced.

  The returned x values are meters from the tile's minimum-x corner. World
  x is ``tile_corner_x + center_x``. ``tile_corner_x`` is
  ``terrain_origin_world_x - origin_x``.

  Sites named ``speed_bump_center_{tile_id}_{i}`` sit at
  ``(center_x, size[1] / 2, 0)`` in this tile frame. ``TerrainGenerator``
  does not move sites. Geoms with the same names are listed in
  ``TerrainOutput.geometries``, so the generator adds the tile corner and
  those geom positions are world-frame after ``compile``. The x values are
  also on the cfg as ``bump_centers[tile_id]`` and ``bump_centers["row:{row}"]``,
  and on the returned output as ``bump_center_x`` / ``bump_tile_id``.
  """
  found = _BUMP_CENTER_X.get(terrain_name_or_id)
  if found is None:
    return []
  return [float(x) for x in found]


def _terrain_name(cfg: SubTerrainCfg) -> str:
  """Cfg label used in :func:`bump_centers_for` keys."""
  name = getattr(cfg, "terrain_name", "") or ""
  return name or type(cfg).__name__


def _remember(cfg: SubTerrainCfg, tile_id: str, row: int, centers: list[float]) -> None:
  """Store tile-frame center x values for this tile and its difficulty row."""
  name = _terrain_name(cfg)
  stored = tuple(float(x) for x in centers)
  for key in (tile_id, f"{name}:row:{row}", f"{name}:{tile_id}"):
    _BUMP_CENTER_X[key] = stored
  recorded: dict[str, list[float]] = getattr(cfg, "bump_centers")
  recorded[tile_id] = list(stored)
  recorded[f"row:{row}"] = list(stored)


def _check_spacing(spacing: tuple[float, float]) -> None:
  """Require a positive, ordered spacing range in chassis lengths."""
  lo, hi = spacing
  if lo <= 0.0 or hi < lo:
    raise ValueError(f"Spacing lengths must satisfy 0 < lo <= hi. Got {(lo, hi)}.")


def _terrain_body(spec: mujoco.MjSpec) -> mujoco.MjsBody:
  """Return the terrain body, creating it when the caller did not."""
  body = spec.body("terrain")
  if body is None:
    return spec.worldbody.add_body(name="terrain")
  return body


def _check_tile(size: tuple[float, float], border: float) -> None:
  """Reject a border that consumes the patch."""
  if size[0] <= 0.0 or size[1] <= 0.0:
    raise ValueError(f"Terrain size must be positive. Got {size}.")
  if border < 0.0:
    raise ValueError(f"Border width must be >= 0. Got {border}.")
  if size[0] <= 2.0 * border or size[1] <= 2.0 * border:
    raise ValueError(f"Border {border} leaves no inner area on a {size} tile.")


def _strip_half_length(inner_width: float, yaw: float) -> float:
  # 1/cos(yaw) lengthens the strip so its centerline still meets both side
  # borders after yaw pulls the ends off the y axis.
  return (inner_width * 0.5) / max(abs(math.cos(yaw)), 1e-6)


def _footprint_half_x(inner_width: float, yaw: float, profile_half: float) -> float:
  # Corner offset from the center: centerline reach (inner/2)*|tan(yaw)|
  # plus the short-axis half-width projected by |cos(yaw)|.
  reach = (inner_width * 0.5) * abs(math.tan(yaw))
  return reach + profile_half * abs(math.cos(yaw))


def _sample_x(
  rng: np.random.Generator,
  x_lo: float,
  x_hi: float,
  gap_lo: float,
  gap_hi: float,
) -> list[float]:
  """Place centers from ``x_lo`` with uniform gaps, staying inside ``x_hi``."""
  if x_hi < x_lo or gap_hi <= 0.0:
    return []
  centers: list[float] = []
  x = x_lo
  for _ in range(_MAX_BUMPS):
    if x > x_hi + 1e-9:
      break
    centers.append(float(x))
    gap = float(rng.uniform(gap_lo, gap_hi))
    if gap <= 1e-6:
      break
    x += gap
  if centers:
    return centers
  return [float(0.5 * (x_lo + x_hi))]


def _layout_strips(
  size: tuple[float, float],
  border: float,
  row: int,
  rng: np.random.Generator,
  profile_half: float,
  spacing_lengths: tuple[float, float],
  max_yaw: float,
) -> list[_Strip]:
  """Sample bump centers along x. Rows >= 4 also sample yaw in ±max_yaw."""
  inner_width = size[1] - 2.0 * border
  fit_yaw = max_yaw if row >= _YAW_START_ROW else 0.0
  half_x = _footprint_half_x(inner_width, fit_yaw, profile_half)
  # The approach has to hold the origin and a full clearance in front of it.
  approach = max(border, 2.0 * _SPAWN_CLEARANCE_M)
  x_lo = approach + half_x
  x_hi = size[0] - border - half_x
  gap_lo = spacing_lengths[0] * ROBOT_LENGTH_M
  gap_hi = spacing_lengths[1] * ROBOT_LENGTH_M
  xs = _sample_x(rng, x_lo, x_hi, gap_lo, gap_hi)
  if not xs:
    xs = [0.5 * size[0]]
  strips: list[_Strip] = []
  for x in xs:
    yaw = 0.0
    if row >= _YAW_START_ROW:
      yaw = float(rng.uniform(-max_yaw, max_yaw))
    strips.append(_Strip(float(x), yaw))
  return strips


def _origin_and_leading(
  size: tuple[float, float],
  strips: list[_Strip],
  border: float,
  profile_half: float,
) -> tuple[np.ndarray, float]:
  """Spawn point and the x where the flat approach ends.

  With no bumps the tile is flat and the origin is the patch center.
  Otherwise the origin is one clearance back from the closest footprint
  edge, on the centerline, at ground level. Halfway left the yawed wheels
  inside the first bump once reset shifted the root forward.
  """
  y = size[1] * 0.5
  if not strips:
    return np.array([size[0] * 0.5, y, 0.0]), float(size[0])
  inner = size[1] - 2.0 * border
  back = min(
    strip.x - _footprint_half_x(inner, strip.yaw, profile_half) for strip in strips
  )
  leading = max(float(back), 0.0)
  origin_x = leading - _SPAWN_CLEARANCE_M
  if origin_x < _SPAWN_CLEARANCE_M:
    origin_x = min(_SPAWN_CLEARANCE_M, leading * 0.5)
  return np.array([origin_x, y, 0.0]), leading


def _approach_patches(
  size: tuple[float, float],
  origin: np.ndarray,
  leading: float,
  sampling: dict[str, FlatPatchSamplingCfg] | None,
  rng: np.random.Generator,
) -> dict[str, np.ndarray] | None:
  """Sample flat patches on the approach slab, or None when unset."""
  if not sampling:
    return None
  return {
    name: _sample_approach(size, origin, leading, patch_cfg, rng)
    for name, patch_cfg in sampling.items()
  }


def _sample_approach(
  size: tuple[float, float],
  origin: np.ndarray,
  leading: float,
  patch_cfg: FlatPatchSamplingCfg,
  rng: np.random.Generator,
) -> np.ndarray:
  """Uniform points on flat ground with x before the first bump."""
  count = patch_cfg.num_patches
  if count <= 0:
    return np.zeros((0, 3))
  inset = max(patch_cfg.patch_radius, 0.0)
  x0 = max(0.0, patch_cfg.x_range[0], inset)
  x1 = min(leading, patch_cfg.x_range[1], size[0]) - inset
  y0 = max(0.0, patch_cfg.y_range[0], inset)
  y1 = min(size[1], patch_cfg.y_range[1]) - inset
  z = 0.0
  outside_z = z < patch_cfg.z_range[0] or z > patch_cfg.z_range[1]
  if outside_z or x1 <= x0 or y1 <= y0:
    return np.tile(origin, (count, 1))
  xs = rng.uniform(x0, x1, count)
  ys = rng.uniform(y0, y1, count)
  zs = np.full(count, z)
  return np.stack([xs, ys, zs], axis=-1)


def _add_center_marks(
  body: mujoco.MjsBody,
  tile_id: str,
  centers: list[float],
  y: float,
  geometries: list[TerrainGeometry],
) -> None:
  """Record each center as a site and a non-colliding geom.

  The site stays in the tile frame. The geom is returned in ``geometries``
  so ``TerrainGenerator`` shifts it to world frame. Both use the name
  ``speed_bump_center_{tile_id}_{i}``.
  """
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


def _finish(
  origin: np.ndarray,
  geometries: list[TerrainGeometry],
  patches: dict[str, np.ndarray] | None,
  centers: list[float],
  tile_id: str,
) -> TerrainOutput:
  """Pack a terrain result and hang the center list on it."""
  output = TerrainOutput(
    origin=np.asarray(origin, dtype=float),
    geometries=geometries,
    flat_patches=patches,
  )
  output.bump_center_x = list(centers)
  output.bump_tile_id = tile_id
  return output


def _new_tile_id() -> str:
  return uuid.uuid4().hex


def _quat_yaw(yaw: float) -> np.ndarray:
  """Quaternion (w, x, y, z) for a right-handed yaw about +z."""
  return np.array([math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5)])


def _add_box(
  body: mujoco.MjsBody,
  half: tuple[float, float, float],
  pos: tuple[float, float, float],
  quat: np.ndarray,
  rgba: tuple[float, float, float, float],
  geometries: list[TerrainGeometry],
) -> None:
  """Append one box geom. Half-extents are clamped off zero."""
  geom = body.add_geom(
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=(
      max(half[0], _MIN_BOX_HALF_M),
      max(half[1], _MIN_BOX_HALF_M),
      max(half[2], _MIN_BOX_HALF_M),
    ),
    pos=(float(pos[0]), float(pos[1]), float(pos[2])),
  )
  geom.quat = np.asarray(quat, dtype=float)
  geom.rgba[:] = rgba
  geometries.append(TerrainGeometry(geom=geom, color=rgba))


def _add_step(
  body: mujoco.MjsBody,
  strip: _Strip,
  y_mid: float,
  height: float,
  step_len: float,
  strip_half: float,
  rgba: tuple[float, float, float, float],
  geometries: list[TerrainGeometry],
) -> None:
  """One stair tread: vertical faces, top at ``height``, sunk into the floor.

  Yaw is about +z only, so the risers stay vertical. Local x is the tread
  depth (tile +x at yaw 0) and local y spans the strip.
  """
  half_z = (height + _STEP_EMBED_M) * 0.5
  center_z = (height - _STEP_EMBED_M) * 0.5
  _add_box(
    body,
    (step_len * 0.5, strip_half, half_z),
    (strip.x, y_mid, center_z),
    _quat_yaw(strip.yaw),
    rgba,
    geometries,
  )


def _raster_bumps(
  xs: np.ndarray,
  ys: np.ndarray,
  strips: list[_Strip],
  height: float,
  width: float,
  border: float,
  size: tuple[float, float],
) -> np.ndarray:
  """Half-cosine bumps. Shape is ``(len(ys), len(xs))`` with xs along +x.

  Pixels outside the inner rectangle stay at 0, so the border is flat and
  the strip meets the inner edge of each side border.
  """
  field = np.zeros((ys.size, xs.size), dtype=np.float64)
  if height < _MIN_BUMP_HEIGHT_M or not strips:
    return field
  xx = xs[None, :]
  yy = ys[:, None]
  inner = (
    (xx >= border)
    & (xx <= size[0] - border)
    & (yy >= border)
    & (yy <= size[1] - border)
  )
  y_mid = size[1] * 0.5
  inner_width = size[1] - 2.0 * border
  half_w = width * 0.5
  for strip in strips:
    cos_y = math.cos(strip.yaw)
    sin_y = math.sin(strip.yaw)
    dx = xx - strip.x
    dy = yy - y_mid
    along = dx * cos_y + dy * sin_y
    across = -dx * sin_y + dy * cos_y
    half_len = _strip_half_length(inner_width, strip.yaw)
    mask = inner & (np.abs(along) < half_w) & (np.abs(across) <= half_len)
    profile = height * 0.5 * (1.0 + np.cos((2.0 * math.pi / width) * along))
    field = np.maximum(field, np.where(mask, profile, 0.0))
  return field


def _add_hfield(
  spec: mujoco.MjSpec,
  body: mujoco.MjsBody,
  size: tuple[float, float],
  field_m: np.ndarray,
  vertical_scale: float,
  base_ratio: float,
) -> TerrainGeometry:
  """Add a ground-relative heightfield. Data 0 is z=0 and 1 is the peak."""
  units = np.rint(field_m / vertical_scale)
  peak_units = float(units.max()) if units.size else 0.0
  if peak_units <= 0.0:
    normalized = np.zeros_like(field_m, dtype=np.float32)
    peak_m = _MIN_HFIELD_ELEVATION_M
  else:
    normalized = (units / peak_units).astype(np.float32)
    peak_m = max(peak_units * vertical_scale, _MIN_HFIELD_ELEVATION_M)
  base = max(peak_m * base_ratio, _MIN_BASE_THICKNESS_M)
  unique_id = uuid.uuid4().hex
  hfield = spec.add_hfield(
    name=f"hfield_{unique_id}",
    size=[size[0] / 2.0, size[1] / 2.0, peak_m, base],
    nrow=int(field_m.shape[0]),
    ncol=int(field_m.shape[1]),
    userdata=normalized.flatten().astype(np.float32).tolist(),
  )
  physical = normalized.astype(np.float64) * peak_m
  material = color_by_height(spec, field_m, unique_id, physical)
  geom = body.add_geom(
    type=mujoco.mjtGeom.mjGEOM_HFIELD,
    hfieldname=hfield.name,
    pos=[size[0] / 2.0, size[1] / 2.0, 0.0],
    material=material,
  )
  return TerrainGeometry(geom=geom, hfield=hfield)


@dataclass(kw_only=True)
class HfSpeedBumpRoundCfg(SubTerrainCfg):
  """Half-cosine bumps across the tile, crossed by driving +x.

  The profile is ``h * 0.5 * (1 + cos(2π (s - s_i) / w))`` for ``|s| < w/2``,
  where ``s`` is the short axis (tile +x when yaw is 0). Each bump spans the
  inner width between the side borders. From row 4, yaw is uniform in
  ±``max_yaw_deg`` and the strip is lengthened so it still meets both side
  borders. ``h`` comes from :func:`bump_height`.

  Heightfield axes follow MuJoCo and :class:`HfWaveTerrainCfg`: columns
  (second index) are x and rows (first index) are y, and the wave cosine
  runs along that second index. Sample counts use ``size[0]`` for x and
  ``size[1]`` for y so a non-square patch still crosses bumps along +x.
  On a square tile the counts match ``HfWaveTerrainCfg``.
  """

  size: tuple[float, float] = (8.0, 8.0)
  """Patch extents ``(x, y)`` in meters. The generator overwrites this."""
  terrain_name: str = ""
  """Key prefix for :func:`bump_centers_for`. Empty uses the class name."""
  bump_centers: dict[str, list[float]] = field(
    default_factory=dict, compare=False, repr=False
  )
  """Tile-frame center x lists, keyed by tile id and ``row:{row}``."""
  border_width: float = 1.0
  """Flat margin on every edge, in meters. Bumps fill the inner width."""
  bump_width: float = 0.8
  """Short-axis width ``w`` of each half-cosine, in meters."""
  horizontal_scale: float = 0.05
  """Heightfield resolution along x and y, in meters."""
  vertical_scale: float = 0.001
  """Height quantization step, in meters."""
  base_thickness_ratio: float = 1.0
  """Heightfield base thickness divided by the peak height."""
  spacing_lengths: tuple[float, float] = (1.5, 4.0)
  """Uniform center spacing, in multiples of :data:`ROBOT_LENGTH_M`."""
  max_yaw_deg: float = 20.0
  """Yaw magnitude from row 4 up, in degrees."""
  height_radii: tuple[float, ...] | None = None
  """Height of each row in wheel radii. None keeps :func:`bump_height`."""

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    """Build one round-bump tile. See the class docstring for the origin."""
    _check_tile(self.size, self.border_width)
    self._check_scales()
    row = row_from_difficulty(difficulty)
    height = configured_bump_height(self, row)
    strips = self._strips(row, height, rng)
    tile_id = _new_tile_id()
    centers = [strip.x for strip in strips]
    _remember(self, tile_id, row, centers)
    origin, leading = _origin_and_leading(
      self.size, strips, self.border_width, self.bump_width * 0.5
    )
    body = _terrain_body(spec)
    geometries = [
      _add_hfield(
        spec,
        body,
        self.size,
        self._field(strips, height),
        self.vertical_scale,
        self.base_thickness_ratio,
      )
    ]
    _add_center_marks(body, tile_id, centers, self.size[1] * 0.5, geometries)
    patches = _approach_patches(
      self.size, origin, leading, self.flat_patch_sampling, rng
    )
    return _finish(origin, geometries, patches, centers, tile_id)

  def _check_scales(self) -> None:
    if self.horizontal_scale <= 0.0 or self.vertical_scale <= 0.0:
      raise ValueError("Heightfield scales must be positive.")
    if self.bump_width <= 0.0:
      raise ValueError(f"Bump width must be positive. Got {self.bump_width}.")
    if self.border_width > 0.0 and self.border_width < self.horizontal_scale:
      raise ValueError(
        f"Border width ({self.border_width}) must be >= horizontal scale "
        f"({self.horizontal_scale})."
      )
    _check_spacing(self.spacing_lengths)

  def _strips(
    self, row: int, height: float, rng: np.random.Generator
  ) -> list[_Strip]:
    if height < _MIN_BUMP_HEIGHT_M:
      return []
    return _layout_strips(
      self.size,
      self.border_width,
      row,
      rng,
      self.bump_width * 0.5,
      self.spacing_lengths,
      math.radians(self.max_yaw_deg),
    )

  def _field(self, strips: list[_Strip], height: float) -> np.ndarray:
    # Columns (second axis) are x, rows (first axis) are y. See the class
    # docstring. linspace hits both edges, matching MuJoCo's vertex span.
    ncol = max(int(self.size[0] / self.horizontal_scale), 2)
    nrow = max(int(self.size[1] / self.horizontal_scale), 2)
    xs = np.linspace(0.0, self.size[0], ncol)
    ys = np.linspace(0.0, self.size[1], nrow)
    return _raster_bumps(
      xs, ys, strips, height, self.bump_width, self.border_width, self.size
    )


@dataclass(kw_only=True)
class BoxSpeedBumpCfg(SubTerrainCfg):
  """Single stair steps: one box per bump, vertical risers, crossed by driving +x.

  Each bump is one box. The tread is ``step_length`` deep along the short
  axis and the top face sits at :func:`bump_height`. The faces that meet
  the floor are vertical, so a wheel cannot roll up the edge. Heights under
  about 1 mm are omitted so a zero rise cannot emit a zero-size box. A floor
  box covers the tile at z=0.

  Spacing, the flat border, yaw from row 4, and center recording match
  :class:`HfSpeedBumpRoundCfg`. The strip is full inner width and, once
  yawed, extended along its long axis until it meets both side borders.
  """

  size: tuple[float, float] = (8.0, 8.0)
  """Patch extents ``(x, y)`` in meters. The generator overwrites this."""
  terrain_name: str = ""
  """Key prefix for :func:`bump_centers_for`. Empty uses the class name."""
  bump_centers: dict[str, list[float]] = field(
    default_factory=dict, compare=False, repr=False
  )
  """Tile-frame center x lists, keyed by tile id and ``row:{row}``."""
  border_width: float = 1.0
  """Flat margin on every edge, in meters. Bumps fill the inner width."""
  step_length: float = 0.4
  """Tread depth along the short axis, in meters. The risers are vertical."""
  spacing_lengths: tuple[float, float] = (1.5, 4.0)
  """Uniform center spacing, in multiples of :data:`ROBOT_LENGTH_M`."""
  max_yaw_deg: float = 20.0
  """Yaw magnitude from row 4 up, in degrees."""
  height_radii: tuple[float, ...] | None = None
  """Height of each row in wheel radii. None keeps :func:`bump_height`."""

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    """Build one step tile. See the class docstring for the origin."""
    _check_tile(self.size, self.border_width)
    self._check_lengths()
    row = row_from_difficulty(difficulty)
    height = configured_bump_height(self, row)
    profile_half = self.step_length * 0.5
    strips = self._strips(row, height, profile_half, rng)
    tile_id = _new_tile_id()
    centers = [strip.x for strip in strips]
    _remember(self, tile_id, row, centers)
    origin, leading = _origin_and_leading(
      self.size, strips, self.border_width, profile_half
    )
    body = _terrain_body(spec)
    geometries: list[TerrainGeometry] = []
    self._add_floor(body, geometries)
    self._add_bumps(body, strips, height, geometries)
    _add_center_marks(body, tile_id, centers, self.size[1] * 0.5, geometries)
    patches = _approach_patches(
      self.size, origin, leading, self.flat_patch_sampling, rng
    )
    return _finish(origin, geometries, patches, centers, tile_id)

  def _check_lengths(self) -> None:
    if self.step_length <= 0.0:
      raise ValueError(f"Step length must be positive. Got {self.step_length}.")
    _check_spacing(self.spacing_lengths)

  def _strips(
    self,
    row: int,
    height: float,
    profile_half: float,
    rng: np.random.Generator,
  ) -> list[_Strip]:
    if height < _MIN_BUMP_HEIGHT_M:
      return []
    return _layout_strips(
      self.size,
      self.border_width,
      row,
      rng,
      profile_half,
      self.spacing_lengths,
      math.radians(self.max_yaw_deg),
    )

  def _add_floor(self, body: mujoco.MjsBody, geometries: list[TerrainGeometry]) -> None:
    for geom in make_plane(body, self.size, 0.0, center_zero=False):
      geom.rgba[:] = _FLOOR
      geometries.append(TerrainGeometry(geom=geom, color=_FLOOR))

  def _add_bumps(
    self,
    body: mujoco.MjsBody,
    strips: list[_Strip],
    height: float,
    geometries: list[TerrainGeometry],
  ) -> None:
    if height < _MIN_BUMP_HEIGHT_M:
      return
    y_mid = self.size[1] * 0.5
    inner_width = self.size[1] - 2.0 * self.border_width
    last = max(len(strips) - 1, 1)
    for index, strip in enumerate(strips):
      rgba = brand_ramp(_BLUE, 0.35 + 0.5 * (index / last))
      half_len = _strip_half_length(inner_width, strip.yaw)
      _add_step(
        body,
        strip,
        y_mid,
        height,
        self.step_length,
        half_len,
        rgba,
        geometries,
      )
