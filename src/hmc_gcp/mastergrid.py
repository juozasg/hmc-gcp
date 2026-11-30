"""Master grid of a place, and per-survey shift fields onto it.

A master grid fixes the CRS, origin, pixel size and extent that every survey of a place
is mosaicked onto, so that the same pixel is the same ground on every day.

A shift field belongs to one survey. For a point (X, Y) of the master grid it gives
(dE, dN) in metres: the same ground is found at (X + dE, Y + dN) in that survey's own
ODM geometry. orthorect adds it when it looks a master cell up in the photos.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from pyproj import CRS, Transformer

from . import geotiff
from .geotiff import Grid

FIELD_CELL = 2.0  # metres per cell of a shift field


@dataclass
class MasterGrid:
    name: str
    epsg: int
    x0: float       # west edge
    y0: float       # north edge
    res: float      # pixel size, metres
    width: int
    height: int
    reference: str = ""   # survey it was made from

    def grid(self, res: float | None = None) -> Grid:
        """The lattice at its own or a coarser pixel size (same origin and extent)."""
        if not res or abs(res - self.res) < 1e-9:
            return Grid(self.x0, self.y0, self.res, self.width, self.height, self.epsg)
        return Grid(self.x0, self.y0, res, int(math.ceil(self.width * self.res / res)),
                    int(math.ceil(self.height * self.res / res)), self.epsg)

    def save(self, path: Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "MasterGrid":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def same_as(self, other: "MasterGrid") -> bool:
        return (self.epsg, self.width, self.height) == (other.epsg, other.width, other.height) \
            and max(abs(self.x0 - other.x0), abs(self.y0 - other.y0), abs(self.res - other.res)) < 1e-6


def location(survey_name: str) -> str:
    """The place a survey is of: its name without the date and the survey-of-the-day
    label. '2026-11-27-L1-pervalka' -> 'pervalka'; '2026-12-02-L2-pervalka2' -> 'pervalka2'."""
    name = re.sub(r"^\d{4}-?\d{2}-?\d{2}[-_ ]*", "", survey_name)
    name = re.sub(r"^L\d+[-_ ]+", "", name, flags=re.I)
    return name or survey_name


def default_path(survey_folder: Path) -> Path:
    """<project>/grids/<place>.json for <project>/surveys/<survey>."""
    survey_folder = Path(survey_folder).resolve()
    return survey_folder.parent.parent / "grids" / f"{location(survey_folder.name)}.json"


def from_dsm(dsm_path: Path, crs: str, res: float, pad: float, name: str,
             reference: str) -> MasterGrid:
    """Master grid covering a DSM's extent plus pad metres, snapped to whole pixels."""
    from tifffile import TiffFile
    with TiffFile(str(dsm_path)) as tf:
        dg, _ = geotiff.page_grid(tf.pages[0], str(dsm_path), square=False)
    dst = CRS.from_user_input(crs)
    if not dst.to_epsg():
        raise ValueError(f"{crs}: the master grid needs a CRS with an EPSG code")
    xmin, ymin, xmax, ymax = dg.bounds
    tr = Transformer.from_crs(CRS.from_epsg(dg.epsg), dst, always_xy=True)
    xs, ys = tr.transform([xmin, xmax, xmax, xmin], [ymin, ymin, ymax, ymax])
    x0 = math.floor((min(xs) - pad) / res) * res
    y0 = math.ceil((max(ys) + pad) / res) * res
    w = int(math.ceil((max(xs) + pad - x0) / res))
    h = int(math.ceil((y0 - (min(ys) - pad)) / res))
    return MasterGrid(name, dst.to_epsg(), round(x0, 6), round(y0, 6), res, w, h, reference)


class ShiftField:
    """dE, dN (metres, master CRS axes) on a coarse grid; bilinear in between."""

    def __init__(self, grid: Grid, de: np.ndarray, dn: np.ndarray, dist: np.ndarray | None = None):
        self.grid = grid
        self.de = np.ascontiguousarray(de, np.float32)
        self.dn = np.ascontiguousarray(dn, np.float32)
        self.dist = None if dist is None else np.ascontiguousarray(dist, np.float32)

    @classmethod
    def for_master(cls, master: MasterGrid, fn, points: np.ndarray | None = None) -> "ShiftField":
        """Evaluate fn(X, Y) -> (dE, dN) at the cell centres of a coarse grid over the master
        extent; points (n x 2) are the control points, for the distance band."""
        w = int(math.ceil(master.width * master.res / FIELD_CELL)) + 1
        h = int(math.ceil(master.height * master.res / FIELD_CELL)) + 1
        g = Grid(master.x0 - FIELD_CELL / 2, master.y0 + FIELD_CELL / 2, FIELD_CELL, w + 1, h + 1,
                 master.epsg)
        C, R = np.meshgrid(np.arange(g.width), np.arange(g.height))
        X, Y = g.xy(C, R)
        de, dn = fn(X.ravel(), Y.ravel())
        dist = None
        if points is not None and len(points):
            d = np.full(X.size, np.inf)
            for px, py in points:
                d = np.minimum(d, np.hypot(X.ravel() - px, Y.ravel() - py))
            dist = d.reshape(X.shape)
        return cls(g, np.reshape(de, X.shape), np.reshape(dn, X.shape), dist)

    def sample(self, X, Y):
        """dE, dN at master coordinates (arrays of any shape)."""
        c, r = self.grid.col_row(X, Y)
        shp = np.shape(c)
        if len(shp) == 2 and max(shp) < 32000:
            c, r = np.asarray(c, np.float32), np.asarray(r, np.float32)
            return tuple(cv2.remap(b, c, r, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                         .astype(np.float64) for b in (self.de, self.dn))
        c = np.asarray(c, np.float32).reshape(-1, 1)
        r = np.asarray(r, np.float32).reshape(-1, 1)
        out = []
        for band in (self.de, self.dn):
            parts = [cv2.remap(band, c[i:i + 30000], r[i:i + 30000], cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE) for i in range(0, len(c), 30000)]
            out.append(np.concatenate(parts).reshape(shp).astype(np.float64))
        return out[0], out[1]

    def save(self, path: Path):
        bands = [self.de, self.dn]
        if self.dist is not None:
            bands.append(self.dist)
        geotiff.write_float_bands(path, np.stack(bands, -1), self.grid,
                                  ["shift east (m)", "shift north (m)",
                                   "distance to nearest control (m)"][:len(bands)])

    @classmethod
    def load(cls, path: Path) -> "ShiftField":
        arr, g, _ = geotiff.read(path)
        arr = np.asarray(arr, np.float32)
        return cls(g, arr[..., 0], arr[..., 1], arr[..., 2] if arr.shape[2] > 2 else None)
