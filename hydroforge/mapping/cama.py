# LICENSE HEADER MANAGED BY add-license-header
# Copyright (c) 2025 Shengyu Kang (Wuhan University)
# Licensed under the Apache License, Version 2.0
# http://www.apache.org/licenses/LICENSE-2.0
#

"""CaMa-Flood map readers shared across spatial-mapping producers.

The CaMa map grid is a regular ``(nx, ny)`` geographic grid; the active
catchments are a sparse selection of its cells. These helpers decode the
low-resolution catchment list and the high-resolution (MERIT Hydro) pixels that
each catchment is composed of, returning plain numpy arrays:

* :func:`_read_cama_catchments` -> linear catchment ids on the ``(nx, ny)`` grid.
* :func:`_cama_hires_source_cells` -> per-tile ``(target row, area, source
  cell)`` pixels used to area-weight a runoff grid onto catchments.
* :func:`_cama_cell_targets` -> the low-resolution cell bounds and areas of
  catchments, for maps used without a high-resolution grid.

Precision strings are validated once by the public mapping builders through
:data:`IndexPrecision` and :data:`FloatPrecision`; the readers here consume
validated values.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, NamedTuple

import numpy as np
from pydantic import AfterValidator

from hydroforge.io.binary import binread, read_map
from hydroforge.mapping.engine import _cell_area
from hydroforge.mapping.grid import RegularGrid


def _plain_precision(kind: str, description: str) -> AfterValidator:
    def check(value: str) -> str:
        dtype = np.dtype(value)
        if (
            dtype.kind != kind
            or dtype.hasobject
            or dtype.subdtype is not None
            or dtype.fields is not None
        ):
            raise ValueError(f"must specify a plain {description} dtype")
        return value

    return AfterValidator(check)


IndexPrecision = Annotated[str, _plain_precision("i", "signed integer")]
FloatPrecision = Annotated[str, _plain_precision("f", "floating")]


def _validate_catmxy(catmxy: np.ndarray, *, label: str) -> None:
    if catmxy.dtype.kind != "i":
        raise TypeError(f"{label} must contain signed integer indices")
    x = catmxy[:, :, 0]
    y = catmxy[:, :, 1]
    x_active = x > 0
    y_active = y > 0
    if np.any(x_active != y_active):
        raise ValueError(
            f"{label} must use matching positive 1-based pairs for active pixels"
        )
    inactive = ~x_active
    if np.any(inactive & (x != y)):
        raise ValueError(
            f"{label} inactive pixels must use matching non-positive sentinels"
        )


def _validate_nextxy(nextxy: np.ndarray) -> None:
    """Require the two downstream-pointer components to agree on activity."""

    if nextxy.dtype.kind != "i":
        raise TypeError("nextxy.bin must contain signed integer indices")
    inactive_x = nextxy[:, :, 0] == -9999
    inactive_y = nextxy[:, :, 1] == -9999
    if np.any(inactive_x != inactive_y):
        raise ValueError(
            "nextxy.bin must use (-9999, -9999) for inactive cells; "
            "the downstream x/y components disagree"
        )


def _require_active_catchments(
    nextxy: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    label: str,
) -> None:
    inactive = nextxy[x, y, 0] == -9999
    if np.any(inactive):
        raise ValueError(
            f"{label} assigns {int(np.count_nonzero(inactive))} high-resolution "
            "pixel(s) to inactive CaMa cells"
        )


def _exact_spacing(spacing: float) -> float:
    """``1/n`` degree for a spacing written as that to eight decimals.

    CaMa writes 15 arc-seconds as 0.00416667; over a global axis the rounding
    of the finer grids adds up to whole cells.
    """

    if not np.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("CaMa grid spacing must be finite and positive")
    exact = 1.0 / max(round(1.0 / spacing), 1)
    return exact if abs(exact - spacing) <= 5.001e-9 else spacing


def _grid_offset(delta: float, spacing: float, *, label: str) -> int:
    if not np.isfinite(delta):
        raise ValueError(f"{label} must be finite")
    if not np.isfinite(spacing) or spacing <= 0.0:
        raise ValueError(f"{label} grid spacing must be finite and positive")
    quotient = delta / spacing
    if not np.isfinite(quotient) or abs(quotient) > np.iinfo(np.intp).max:
        raise OverflowError(f"{label} grid offset exceeds the platform index range")
    nearest = round(quotient)
    # Bounds and spacings are decimal text.  Accept their rounding, which
    # across a global axis accumulates to a few thousandths of one cell,
    # while still rejecting any material fraction of a cell.
    tolerance = max(
        512.0 * np.finfo(np.float64).eps * max(abs(quotient), 1.0),
        5.0e-7 * max(abs(quotient), 1.0),
    )
    if abs(quotient - nearest) > tolerance:
        raise ValueError(f"{label} is not aligned to grid spacing {spacing!r}")
    return int(nearest)


def _validate_grid_extent(
    lower: float,
    upper: float,
    spacing: float,
    count: int,
    *,
    label: str,
    latitude: bool = False,
) -> None:
    if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
        raise ValueError(f"{label} bounds must be finite and increasing")
    if latitude and (lower < -90.0 or upper > 90.0):
        raise ValueError(f"{label} bounds must lie within [-90, 90]")
    if type(count) is not int or count < 1:
        raise ValueError(f"{label} cell count must be a positive integer")
    observed = _grid_offset(
        upper - lower,
        spacing,
        label=f"{label} extent",
    )
    if observed != count:
        raise ValueError(
            f"{label} extent contains {observed} cells at spacing "
            f"{spacing!r}, expected {count}"
        )


def _read_region_parameters(
    map_dir: Path,
    nx: int,
    ny: int,
) -> tuple[float, float, float, float, float]:
    with open(map_dir / "params.txt") as stream:
        lines = stream.readlines()
    if len(lines) < 8:
        raise ValueError("params.txt must contain at least eight lines")
    gsize = _exact_spacing(float(lines[3].split()[0]))
    west = float(lines[4].split()[0])
    east = float(lines[5].split()[0])
    south = float(lines[6].split()[0])
    north = float(lines[7].split()[0])
    _validate_grid_extent(west, east, gsize, nx, label="CaMa longitude")
    _validate_grid_extent(south, north, gsize, ny, label="CaMa latitude", latitude=True)
    return gsize, west, east, south, north


def _read_hires_tile(
    directory: Path,
    name: str,
    nx: int,
    ny: int,
    *,
    area_precision: str,
    index_precision: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Read one tile's stored km² areas and validate its catchment indices.

    Areas stay in their stored precision; :func:`_pixel_areas_m2` converts
    only the pixels that are used, which keeps a global tile's footprint
    near its file size.
    """
    areas = read_map(
        directory / f"{name}.grdare.bin", (nx, ny), precision=area_precision
    )
    catchments = read_map(
        directory / f"{name}.catmxy.bin", (nx, ny, 2), precision=index_precision
    )
    _validate_catmxy(catchments, label=f"{name}.catmxy.bin")
    active_areas = areas[catchments[:, :, 0] > 0]
    if np.any(~np.isfinite(active_areas) | (active_areas < 0)):
        raise ValueError(
            f"{name}.grdare.bin active pixel areas must be finite and nonnegative"
        )
    return areas, catchments


def _pixel_areas_m2(areas: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Gather stored km² pixel areas as float64 m²."""

    return np.asarray(areas[x, y], dtype=np.float64) * 1e6


def _read_cama_catchments(
    map_dir: Path,
    *,
    lowres_idx_precision: str = "<i4",
) -> tuple[np.ndarray, int, int, np.ndarray]:
    """Read the linear catchment ids from a CaMa map directory.

    Returns ``(catchment_id, nx, ny, nextxy_data)`` where ``catchment_id`` is the
    C-order ``ix*ny+iy`` index of every active cell and ``nextxy_data`` is the
    validated ``(nx, ny, 2)`` downstream-pointer array.
    """
    with open(map_dir / "mapdim.txt") as f:
        lines = f.readlines()
        nx = int(lines[0].split("!!")[0].strip())
        ny = int(lines[1].split("!!")[0].strip())
    if nx < 1 or ny < 1:
        raise ValueError("mapdim.txt grid dimensions must be positive")

    nextxy_data = binread(
        map_dir / "nextxy.bin",
        (nx, ny, 2),
        dtype_str=lowres_idx_precision,
    )
    _validate_nextxy(nextxy_data)
    catchment_x, catchment_y = np.where(nextxy_data[:, :, 0] != -9999)
    catchment_id = np.ravel_multi_index((catchment_x, catchment_y), (nx, ny))
    return catchment_id, nx, ny, nextxy_data


class _TileCrop(NamedTuple):
    """The part of one tile inside the region: pixels ``x``, ``y`` of the tile,
    ``region_x`` and ``region_y`` pixels from the region's north-west corner."""

    name: str
    shape: tuple[int, int]
    west: float
    north: float
    x: slice
    y: slice
    region_x: int
    region_y: int


class _HiresTilePixels(NamedTuple):
    """Valid pixels of one tile; pixel ``k`` sits at
    ``(lon[x_index[k]], lat[y_index[k]])``."""

    catchment_id: np.ndarray
    area: np.ndarray
    lon: np.ndarray
    lat: np.ndarray
    x_index: np.ndarray
    y_index: np.ndarray


def _lowres_cell_areas(
    map_dir: Path,
    nx: int,
    ny: int,
    x_idx: np.ndarray,
    y_idx: np.ndarray,
    *,
    north: float,
    csize: float,
    map_precision: str,
) -> np.ndarray:
    """Area in m^2 represented by each active CaMa cell.

    ``ctmare.bin`` (unit-catchment area, what CaMa-Flood itself uses to turn
    runoff depth into volume) matches the hires path, whose rows sum the
    hires pixel areas of each catchment.  Without it, the spherical area of
    the low-resolution cell is the closest geometric equivalent.
    """

    catchment_area_path = map_dir / "ctmare.bin"
    if catchment_area_path.exists():
        areas = np.asarray(
            read_map(catchment_area_path, (nx, ny), precision=map_precision),
            dtype=np.float64,
        )[x_idx, y_idx]
        if not np.all(np.isfinite(areas) & (areas > 0.0)):
            raise ValueError(
                "ctmare.bin must hold finite positive unit-catchment areas "
                "(m^2) for every active CaMa cell"
            )
        return areas
    edges = np.clip(north - np.arange(ny + 1, dtype=np.float64) * csize, -90.0, 90.0)
    row_area = _cell_area(csize, edges[1:], edges[:-1], geographic=True)
    areas = row_area[y_idx]
    if not np.all(np.isfinite(areas) & (areas > 0.0)):
        raise ValueError("active low-resolution cell areas must be finite and positive")
    return areas


def _index_offset(
    directory: Path,
    crops: list[_TileCrop],
    offset: tuple[int, int] | None,
    cells_per_pixel: float,
    precision: str,
) -> tuple[int, int]:
    """What to subtract from the catchment indices of a region's tiles.

    Tiles of the global map hold global indices, ``offset`` beyond the
    region's own, which CaMa's ``combine_hires`` writes into the tiles it cuts
    out; the files do not say which. Most pixels drain to the cell they lie
    in, so the reading that places them there is the right one. It is chosen
    once for the whole map: a single tile may drain mostly to a neighbour.
    """

    if offset in {None, (0, 0)}:
        return 0, 0
    active = regional = shifted = 0
    for crop in crops:
        catchments = read_map(
            directory / f"{crop.name}.catmxy.bin", (*crop.shape, 2), precision=precision
        )[crop.x, crop.y]
        x, y = (
            np.floor((start + np.arange(count) + 0.5) * cells_per_pixel).astype("i4")
            for start, count in zip(
                (crop.region_x, crop.region_y), catchments.shape[:2], strict=True
            )
        )
        dx = catchments[:, :, 0] - 1 - x[:, None]
        dy = catchments[:, :, 1] - 1 - y
        active += np.count_nonzero(catchments[:, :, 0] > 0)
        regional += np.count_nonzero((dx == 0) & (dy == 0))
        shifted += np.count_nonzero((dx == offset[0]) & (dy == offset[1]))
    if active and max(regional, shifted) <= 2 * min(regional, shifted):
        raise ValueError(
            f"cannot tell whether the catmxy tiles in {directory} hold the "
            f"region's own or global indices: of {active} active pixels "
            f"{regional} lie in their cell as regional and {shifted} as global "
            "indices"
        )
    return offset if shifted > regional else (0, 0)


def _cama_hires_tiles(
    map_dir: Path,
    nx: int,
    ny: int,
    nextxy_data: np.ndarray,
    *,
    hires_tag: str,
    mapinfo_txt: str,
    hires_idx_precision: str,
    map_precision: str,
) -> Iterator[_HiresTilePixels]:
    """Decode the valid pixels with per-axis coordinates, one tile at a time."""

    hires_map_dir = map_dir / hires_tag
    with open(hires_map_dir / mapinfo_txt) as f:
        loc_lines = f.readlines()
    narea = int(loc_lines[0].split()[0])
    if narea < 1:
        raise ValueError(f"{mapinfo_txt} must describe at least one tile")

    if narea == 1 and not (map_dir / "params.txt").exists():
        # The one tile of a map without the file is the region.
        reg_west, reg_east, reg_south, reg_north = map(float, loc_lines[2].split()[2:6])
        gsize = (reg_east - reg_west) / nx
    else:
        gsize, reg_west, reg_east, reg_south, reg_north = _read_region_parameters(
            map_dir, nx, ny
        )

    # The region's place in the global grid, which starts at (-180, 90).
    try:
        global_offset = (
            _grid_offset(reg_west + 180.0, gsize, label="CaMa western edge"),
            _grid_offset(90.0 - reg_north, gsize, label="CaMa northern edge"),
        )
    except ValueError:
        global_offset = None  # in no global map: the indices are its own
    spacing = float(loc_lines[2].split()[8])
    csize = _exact_spacing(spacing)

    crops: list[_TileCrop] = []
    occupied_tiles: list[tuple[str, int, int, int, int]] = []

    for i in range(narea):
        data = loc_lines[2 + i].split()
        tile_name = data[1]
        tw, te = float(data[2]), float(data[3])
        ts, tn = float(data[4]), float(data[5])
        tnx, tny = int(data[6]), int(data[7])
        tile_csize = _exact_spacing(float(data[8]))
        if tile_csize != csize:
            raise ValueError("all hires tiles must use the same grid spacing")
        _validate_grid_extent(tw, te, csize, tnx, label=f"tile {tile_name} longitude")
        _validate_grid_extent(
            ts, tn, csize, tny, label=f"tile {tile_name} latitude", latitude=True
        )

        if te <= reg_west or tw >= reg_east or tn <= reg_south or ts >= reg_north:
            continue

        ix_start = max(
            0,
            _grid_offset(
                reg_west - tw,
                csize,
                label=f"tile {tile_name} western crop",
            ),
        )
        ix_end = min(
            tnx,
            _grid_offset(
                reg_east - tw,
                csize,
                label=f"tile {tile_name} eastern crop",
            ),
        )
        iy_start = max(
            0,
            _grid_offset(
                tn - reg_north,
                csize,
                label=f"tile {tile_name} northern crop",
            ),
        )
        iy_end = min(
            tny,
            _grid_offset(
                tn - reg_south,
                csize,
                label=f"tile {tile_name} southern crop",
            ),
        )
        if ix_end <= ix_start or iy_end <= iy_start:
            continue

        region_x0 = _grid_offset(
            tw + ix_start * csize - reg_west,
            csize,
            label=f"tile {tile_name} regional x origin",
        )
        region_y0 = _grid_offset(
            reg_north - (tn - iy_start * csize),
            csize,
            label=f"tile {tile_name} regional y origin",
        )
        region_x1 = region_x0 + (ix_end - ix_start)
        region_y1 = region_y0 + (iy_end - iy_start)
        for other_name, other_x0, other_x1, other_y0, other_y1 in occupied_tiles:
            if max(region_x0, other_x0) < min(region_x1, other_x1) and max(
                region_y0, other_y0
            ) < min(region_y1, other_y1):
                raise ValueError(
                    f"hires tiles {other_name!r} and {tile_name!r} overlap "
                    "inside the regional CaMa grid"
                )
        occupied_tiles.append(
            (
                tile_name,
                region_x0,
                region_x1,
                region_y0,
                region_y1,
            )
        )

        crops.append(
            _TileCrop(
                tile_name,
                (tnx, tny),
                tw,
                tn,
                slice(ix_start, ix_end),
                slice(iy_start, iy_end),
                region_x0,
                region_y0,
            )
        )

    offset = _index_offset(
        hires_map_dir,
        crops,
        global_offset,
        csize / gsize,
        hires_idx_precision,
    )
    # Pixels of a global map may drain to a cell outside the region, but not
    # outside the globe; a region's own indices all lie inside it.
    if offset == global_offset:
        limits = round(360.0 / gsize), round(180.0 / gsize)
    else:
        limits = nx, ny

    for crop in crops:
        label = f"{crop.name}.catmxy.bin"
        tile_grdare, tile_catmxy = _read_hires_tile(
            hires_map_dir,
            crop.name,
            *crop.shape,
            area_precision=map_precision,
            index_precision=hires_idx_precision,
        )
        sub_catmxy = tile_catmxy[crop.x, crop.y]
        sub_grdare = tile_grdare[crop.x, crop.y]
        columns = np.arange(crop.x.start, crop.x.stop, dtype=np.float64)
        rows = np.arange(crop.y.start, crop.y.stop, dtype=np.float64)

        xi, yi = np.where(sub_catmxy[:, :, 0] > 0)
        vx = sub_catmxy[xi, yi, 0].astype(np.int64, copy=False)
        vy = sub_catmxy[xi, yi, 1].astype(np.int64, copy=False)
        if np.any(vx > limits[0]) or np.any(vy > limits[1]):
            raise ValueError(
                f"{label} contains catchment indices outside the {limits} CaMa grid"
            )
        vx, vy = vx - 1 - offset[0], vy - 1 - offset[1]
        in_region = (vx >= 0) & (vx < nx) & (vy >= 0) & (vy < ny)
        xi, yi, vx, vy = xi[in_region], yi[in_region], vx[in_region], vy[in_region]
        if len(xi) == 0:
            continue
        _require_active_catchments(nextxy_data, vx, vy, label=label)
        yield _HiresTilePixels(
            np.ravel_multi_index((vx, vy), (nx, ny)),
            _pixel_areas_m2(sub_grdare, xi, yi),
            crop.west + (columns + 0.5) * spacing,
            crop.north - (rows + 0.5) * spacing,
            xi,
            yi,
        )


def _cama_hires_source_cells(
    map_dir: Path,
    nx: int,
    ny: int,
    nextxy_data: np.ndarray,
    source: RegularGrid,
    *,
    target_ids: np.ndarray,
    hires_tag: str = "1min",
    mapinfo_txt: str = "location.txt",
    hires_idx_precision: str = "<i2",
    map_precision: str = "<f4",
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Decode hires pixels directly into target rows and ``source`` cells.

    Each tile's longitude and latitude axes are located on ``source`` once
    and gathered per pixel, so no per-pixel coordinates are built. Yields
    ``(target_row, area_m2, source_index)`` of each tile's pixels whose
    catchment is in ``target_ids``, with ``target_row`` indexing
    ``target_ids`` and ``-1`` source cells for pixels outside the source
    grid. One tile's pixels are held at a time.
    """
    tiles = _cama_hires_tiles(
        map_dir,
        nx,
        ny,
        nextxy_data,
        hires_tag=hires_tag,
        mapinfo_txt=mapinfo_txt,
        hires_idx_precision=hires_idx_precision,
        map_precision=map_precision,
    )
    order = np.argsort(target_ids, kind="stable")
    sorted_ids = target_ids[order]
    source_nx = source.x.size
    for tile in tiles:
        catchment_id = tile.catchment_id.astype(np.int64, copy=False)
        position = np.minimum(
            np.searchsorted(sorted_ids, catchment_id), max(sorted_ids.size - 1, 0)
        )
        if sorted_ids.size:
            selected = sorted_ids[position] == catchment_id
        else:
            selected = np.zeros(catchment_id.shape, dtype=bool)
        ix = source._x_indices(tile.lon)[tile.x_index[selected]]
        iy = source._y_indices(tile.lat)[tile.y_index[selected]]
        yield (
            order[position[selected]].astype(np.int64, copy=False),
            tile.area[selected],
            np.where((ix >= 0) & (iy >= 0), iy * source_nx + ix, -1),
        )


def _cama_cell_targets(
    map_dir: Path,
    nx: int,
    ny: int,
    target_ids: np.ndarray,
    *,
    map_precision: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Low-resolution cell bounds and areas of CaMa catchments.

    Returns ``(bounds, area_m2)`` per target: ``(west, east, south, north)``
    of each catchment's ``(nx, ny)`` grid cell and the area it represents
    (see :func:`_lowres_cell_areas`). Edges are interpolated between the
    region bounds so a rounded ``params.txt`` cell size does not accumulate
    across the grid.
    """
    csize, west, east, south, north = _read_region_parameters(map_dir, nx, ny)
    x_idx, y_idx = np.unravel_index(target_ids, (nx, ny))
    x_edges = west + (east - west) * (np.arange(nx + 1, dtype=np.float64) / nx)
    y_edges = north + (south - north) * (np.arange(ny + 1, dtype=np.float64) / ny)
    x_edges[-1], y_edges[-1] = east, south
    bounds = np.column_stack(
        (x_edges[x_idx], x_edges[x_idx + 1], y_edges[y_idx + 1], y_edges[y_idx])
    )
    areas = _lowres_cell_areas(
        map_dir,
        nx,
        ny,
        x_idx,
        y_idx,
        north=north,
        csize=csize,
        map_precision=map_precision,
    )
    return bounds, areas
