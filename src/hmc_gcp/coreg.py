"""Co-registration: work out a survey's shift field onto the master grid.

Two sources of control:

gcp      Every tagged GCP is traced from its photos through ODM's cameras onto ODM's DSM.
         Where it lands, compared with its surveyed coordinate, is the shift at that point.
         Works for any survey on its own, at any time.
texture  A quick mosaic of the survey is compared, tile by tile, with the quick mosaic of a
         survey that is already on the master grid. Both are band-pass filtered (texture of
         about 5-50 cm; brightness and pixel noise removed) and each tile is located by
         normalised cross-correlation. Only tiles with a clear, unambiguous match that agree
         with the others are kept: ground that changed between the surveys drops out.

The control points are fitted with a smooth model, which becomes the shift field.
"""

from __future__ import annotations

import csv
import json
import math
import re
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from pyproj import CRS, Transformer

from . import geotiff, orthorect
from .geotiff import TileReader
from .mastergrid import MasterGrid, ShiftField
from .odmrecon import Reconstruction


def _log(msg):
    print(msg, flush=True)


# ------------------------------------------------------------------ GCP control
def _gcp_crs(header: str) -> CRS:
    h = header.strip()
    m = re.match(r"WGS84\s+UTM\s+(\d+)\s*([NS])", h, re.I)
    if m:
        return CRS.from_epsg((32600 if m.group(2).upper() == "N" else 32700) + int(m.group(1)))
    return CRS.from_user_input(h)


def read_gcp_list(path: Path):
    """ODM gcp_list.txt -> (CRS, [(x, y, z, u, v, image, name)])."""
    lines = [l for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    crs = _gcp_crs(lines[0])
    rows = []
    for l in lines[1:]:
        f = l.split()
        if len(f) >= 6:
            rows.append((float(f[0]), float(f[1]), float(f[2]), float(f[3]), float(f[4]), f[5],
                         f[6] if len(f) > 6 else f"{f[0]}_{f[1]}"))
    return crs, rows


class _Project:
    """ODM reconstruction plus DSM, with ground lookups in the DSM's coordinates (the ODM
    frame, see odmrecon)."""

    def __init__(self, odm_dir: Path):
        self.rec = Reconstruction(odm_dir)
        dsm, self.dgrid, nodata = geotiff.read(Path(odm_dir) / "odm_dem" / "dsm.tif")
        dsm = dsm.astype(np.float32)
        if dsm.ndim == 3:
            dsm = dsm[..., 0]
        valid = np.isfinite(dsm) & (dsm > -1000)
        if nodata is not None:
            valid &= dsm != nodata
        z = dsm[valid]
        self.dsm = np.where(valid, dsm, np.float32(np.median(z)))
        self.crs = CRS.from_epsg(self.dgrid.epsg)
        self.rec.fit_map(self.crs, self.dgrid.bounds, (float(z.min()) - 5, float(z.max()) + 60))

    def height(self, x: float, y: float) -> float:
        c, r = self.dgrid.col_row(x, y)
        c = float(np.clip(c, 0, self.dgrid.width - 1.001))
        r = float(np.clip(r, 0, self.dgrid.height - 1.001))
        c0, r0 = int(c), int(r)
        fc, fr = c - c0, r - r0
        d = self.dsm
        return float(d[r0, c0] * (1 - fc) * (1 - fr) + d[r0, c0 + 1] * fc * (1 - fr)
                     + d[r0 + 1, c0] * (1 - fc) * fr + d[r0 + 1, c0 + 1] * fc * fr)

    def pixel(self, shot, x: float, y: float):
        P = self.rec.map_to_topo(np.array([x]), np.array([y]), np.array([self.height(x, y)]))
        u, v, depth = shot.project(P.reshape(1, 3))
        return float(u[0]), float(v[0]), float(depth[0])

    def ground(self, shot, u: float, v: float, x: float, y: float):
        """Point of the DSM seen at pixel (u, v) of a photo, starting the search at (x, y)."""
        h = 0.05
        for _ in range(10):
            u0, v0, depth = self.pixel(shot, x, y)
            if depth <= 0:
                return None
            ux, vx, _ = self.pixel(shot, x + h, y)
            uy, vy, _ = self.pixel(shot, x, y + h)
            J = np.array([[(ux - u0) / h, (uy - u0) / h], [(vx - v0) / h, (vy - v0) / h]])
            try:
                step = np.linalg.solve(J, np.array([u - u0, v - v0]))
            except np.linalg.LinAlgError:
                return None
            if np.hypot(*step) > 20:
                return None
            x, y = x + step[0], y + step[1]
            if np.hypot(*step) < 2e-4:
                return x, y
        return None


def gcp_control(odm_dir: Path, master: MasterGrid) -> list[dict]:
    odm_dir = Path(odm_dir)
    f = odm_dir / "gcp_list.txt"
    if not f.exists():
        raise FileNotFoundError(f"{f} not found: the gcp method needs the tags ODM was run with")
    gcrs, rows = read_gcp_list(f)
    prj = _Project(odm_dir)
    mcrs = CRS.from_epsg(master.epsg)
    to_dsm = Transformer.from_crs(gcrs, prj.crs, always_xy=True)
    to_master = Transformer.from_crs(gcrs, mcrs, always_xy=True)
    dsm_to_master = Transformer.from_crs(prj.crs, mcrs, always_xy=True)
    per: dict[str, dict] = {}
    for x, y, z, u, v, image, name in rows:
        shot = prj.rec.shots.get(image)
        if shot is None:
            continue
        xd, yd = prj.rec.to_odm(*to_dsm.transform(x, y))
        hit = prj.ground(shot, u, v, float(xd), float(yd))
        if hit is None:
            continue
        X, Y = to_master.transform(x, y)
        hx, hy = dsm_to_master.transform(*prj.rec.from_odm(*hit))
        g = per.setdefault(name, {"name": name, "X": X, "Y": Y, "d": []})
        g["d"].append((hx - X, hy - Y))
    out = []
    for g in per.values():
        d = np.array(g["d"])
        med = np.median(d, axis=0)
        out.append({"name": g["name"], "X": g["X"], "Y": g["Y"], "dE": float(med[0]),
                    "dN": float(med[1]), "n": len(d),
                    "spread": float(np.median(np.hypot(*(d - med).T))) if len(d) > 1 else 0.0})
    return out


# ------------------------------------------------------------------ texture control
def _bandpass(rgba: np.ndarray, lo: float, hi: float):
    g = rgba[..., :3].astype(np.float32).mean(2)
    ok = rgba[..., 3] > 0 if rgba.shape[2] > 3 else np.ones(g.shape, bool)
    if ok.any():
        g[~ok] = g[ok].mean()
    return cv2.GaussianBlur(g, (0, 0), lo) - cv2.GaussianBlur(g, (0, 0), hi), ok


def _subpixel(m: np.ndarray, iy: int, ix: int):
    def off(a, b, c):
        den = a - 2 * b + c
        return 0.0 if abs(den) < 1e-9 else float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
    return off(m[iy, ix - 1], m[iy, ix], m[iy, ix + 1]), off(m[iy - 1, ix], m[iy, ix], m[iy + 1, ix])


def texture_control(ref_tif: Path, mov_tif: Path, tile_m: float, search_m: float,
                    min_score: float, ratio: float, inside=None) -> list[dict]:
    """Match tiles of mov to ref (both on the same lattice). Each record has the tile's
    master position, the shift (where ref's content is found in mov) and its match scores."""
    ref, mov = TileReader(ref_tif), TileReader(mov_tif)
    g = ref.grid
    if (g.width, g.height) != (mov.grid.width, mov.grid.height) or abs(g.x0 - mov.grid.x0) > 1e-6 \
            or abs(g.y0 - mov.grid.y0) > 1e-6 or abs(g.res - mov.grid.res) > 1e-9:
        raise ValueError(f"{ref_tif} and {mov_tif} are not on the same grid")
    res = g.res
    t, s = int(round(tile_m / res)), int(round(search_m / res))
    lo, hi = max(1.0, 0.04 / res), max(3.0, 0.20 / res)
    pad = int(math.ceil(3 * hi))
    out = []
    for r0 in range(s + pad, g.height - t - s - pad, t):
        for c0 in range(s + pad, g.width - t - s - pad, t):
            X, Y = g.x0 + (c0 + t / 2) * res, g.y0 - (r0 + t / 2) * res
            if inside is not None and not inside(X, Y):
                continue
            a = ref.read_window(c0 - pad, r0 - pad, t + 2 * pad, t + 2 * pad)
            if (a[..., 3] > 0).mean() < 0.95:
                continue
            b = mov.read_window(c0 - s - pad, r0 - s - pad, t + 2 * (s + pad), t + 2 * (s + pad))
            if (b[..., 3] > 0).mean() < 0.9:
                continue
            T = _bandpass(a, lo, hi)[0][pad:-pad, pad:-pad]
            S = _bandpass(b, lo, hi)[0][pad:-pad, pad:-pad]
            if T.std() < 0.8:
                continue
            m = cv2.matchTemplate(S, T, cv2.TM_CCOEFF_NORMED)
            iy, ix = np.unravel_index(int(np.argmax(m)), m.shape)
            score = float(m[iy, ix])
            edge = ix in (0, m.shape[1] - 1) or iy in (0, m.shape[0] - 1)
            m2 = m.copy()
            cv2.circle(m2, (int(ix), int(iy)), max(5, t // 25), -1.0, -1)
            second = float(m2.max())
            sx, sy = (0.0, 0.0) if edge else _subpixel(m, iy, ix)
            out.append({"X": X, "Y": Y, "dE": (ix + sx - s) * res, "dN": -(iy + sy - s) * res,
                        "score": score, "second": second,
                        "ok": (not edge) and score >= min_score and score >= ratio * max(second, 1e-6)})
    ref.close()
    mov.close()
    return out


# ------------------------------------------------------------------ model
def fit(P: np.ndarray, D: np.ndarray, model: str, floor: float, smooth_m: float = 15.0):
    """Robust fit of shifts D (n x 2) at points P (n x 2). Returns (fn, used, info), fn(X, Y)
    -> (dE, dN). Models: shift, similarity (shift + rotation + scale), affine, smooth
    (affine + locally averaged residuals)."""
    n = len(P)
    c = P.mean(0)
    Q = P - c

    def solve(kind, use):
        if kind == "shift" or use.sum() < 3:
            t = np.median(D[use], axis=0)
            return ("shift", t, np.zeros((2, 2)))
        if kind == "similarity":
            x, y = Q[use, 0], Q[use, 1]
            one, zero = np.ones_like(x), np.zeros_like(x)
            A = np.r_[np.c_[one, zero, x, -y], np.c_[zero, one, y, x]]
            p, *_ = np.linalg.lstsq(A, np.r_[D[use, 0], D[use, 1]], rcond=None)
            return ("similarity", p[:2], np.array([[p[2], -p[3]], [p[3], p[2]]]))
        A = np.c_[np.ones(use.sum()), Q[use]]
        px, *_ = np.linalg.lstsq(A, D[use, 0], rcond=None)
        py, *_ = np.linalg.lstsq(A, D[use, 1], rcond=None)
        return ("affine", np.array([px[0], py[0]]), np.array([px[1:], py[1:]]))

    base = "affine" if model == "smooth" else model
    use = np.ones(n, bool)
    for _ in range(8):
        kind, t, M = solve(base, use)
        res = D - (t + Q @ M.T)
        norm = np.hypot(res[:, 0], res[:, 1])
        lim = max(floor, 3 * 1.4826 * float(np.median(norm[use])))
        new = norm <= lim
        if new.sum() < 1 or (new == use).all():
            break
        use = new
    kind, t, M = solve(base, use)
    res = D - (t + Q @ M.T)
    Pu, Ru = P[use], res[use]

    def fn(X, Y):
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        q = np.c_[X.ravel() - c[0], Y.ravel() - c[1]]
        d = t + q @ M.T
        if model == "smooth" and len(Pu):
            for i in range(0, len(q), 4000):
                dx = X.ravel()[i:i + 4000, None] - Pu[None, :, 0]
                dy = Y.ravel()[i:i + 4000, None] - Pu[None, :, 1]
                w = np.exp(-(dx * dx + dy * dy) / (2 * smooth_m ** 2))
                d[i:i + 4000] += (w @ Ru) / (w.sum(1, keepdims=True) + 1.0)
        return d[:, 0].reshape(X.shape), d[:, 1].reshape(X.shape)

    fe, fn_ = fn(P[:, 0], P[:, 1])
    after = np.hypot(D[:, 0] - fe, D[:, 1] - fn_)
    rot = math.degrees(math.atan2(M[1, 0] - M[0, 1], 2 + M[0, 0] + M[1, 1]))
    info = {"model": model if model == "smooth" else kind, "points": int(n), "used": int(use.sum()),
            "shift_median_m": [float(v) for v in np.median(D[use], axis=0)],
            "shift_size_median_m": float(np.median(np.hypot(D[use, 0], D[use, 1]))),
            "shift_size_max_m": float(np.hypot(D[use, 0], D[use, 1]).max()),
            "rotation_deg": float(rot), "scale_ppm": float((M[0, 0] + M[1, 1]) / 2 * 1e6),
            "residual_median_m": float(np.median(after[use])),
            "residual_max_m": float(after[use].max())}
    return fn, use, info


def _mask_fn(path: Path, layer: str | None, master: MasterGrid):
    from . import gpkg
    polys, srs = gpkg.read_polygons(path, layer)
    src = CRS.from_epsg(srs.org_id) if srs.is_epsg else CRS.from_wkt(srs.definition)
    tr = Transformer.from_crs(src, CRS.from_epsg(master.epsg), always_xy=True)
    conv = []
    for rings in polys:
        cr = []
        for ring in rings:
            xs, ys = tr.transform([p[0] for p in ring], [p[1] for p in ring])
            cr.append(np.array([xs, ys], np.float32).T.reshape(-1, 1, 2))
        conv.append(cr)
    if not conv:
        raise ValueError(f"no polygons in {path}")

    def inside(X, Y):
        for rings in conv:
            if cv2.pointPolygonTest(rings[0], (float(X), float(Y)), False) >= 0 and \
                    not any(cv2.pointPolygonTest(h, (float(X), float(Y)), False) > 0 for h in rings[1:]):
                return True
        return False
    return inside, len(conv)


# ------------------------------------------------------------------ run
def _quick_res(mosaic: Path) -> float:
    r = TileReader(mosaic)
    try:
        return r.grid.res
    finally:
        r.close()


def load_registered(folder: Path):
    """(master grid, shift field) saved by coreg in an orthorect output folder, or None."""
    folder = Path(folder)
    if not (folder / "shift.json").exists() or not (folder / "shift.tif").exists():
        return None
    info = json.loads((folder / "shift.json").read_text(encoding="utf-8"))
    return MasterGrid(**info["master"]), ShiftField.load(folder / "shift.tif")


def run(odm_dir: Path, out_dir: Path, master: MasterGrid, method: str = "auto",
        to: Path | None = None, mask: Path | None = None, mask_layer: str | None = None,
        match_res: float = 0.02, tile: float = 5.0, search: float = 1.5, min_score: float = 0.3,
        ratio: float = 1.3, model: str = "auto", images: Path | None = None) -> dict:
    """to: orthorect output folder of a survey that is already co-registered."""
    t0 = time.time()
    odm_dir, out_dir = Path(odm_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cdir = out_dir / "coreg"
    if method == "auto":
        method = "texture" if to else "gcp"
    if method not in ("gcp", "texture", "both", "none"):
        raise ValueError(f"unknown method {method}")
    use_tex, use_gcp = method in ("texture", "both"), method in ("gcp", "both")
    _log(f"Master grid '{master.name}': EPSG:{master.epsg}, {master.res * 100:g} cm, "
         f"{master.width} x {master.height} px. Method: {method}")
    quiet = orthorect.QUIET
    orthorect.QUIET = True
    info: dict = {}
    points: list[dict] = []
    inside = None
    ref = None
    try:
        if use_tex:
            if not to:
                raise ValueError("matching texture needs --to: a survey that is already on the "
                                 "master grid")
            to = Path(to)
            ref = to / "coreg" / "mosaic.tif"
            reg = load_registered(to)
            if reg is None or not ref.exists():
                raise FileNotFoundError(f"{to} has not been co-registered yet (no shift.json and "
                                        "coreg/mosaic.tif): run coreg on that survey first")
            if not reg[0].same_as(master):
                raise ValueError(f"{to} is on master grid '{reg[0].name}', which is not the same "
                                 f"grid as '{master.name}'")
            match_res = _quick_res(ref)
            if mask:
                inside, n_poly = _mask_fn(mask, mask_layer, master)
                _log(f"Mask: only tiles with their centre inside the {n_poly} polygon(s) of {mask}")
            _log(f"Quick mosaic of this survey at {match_res * 100:g} cm, not shifted...")
            orthorect.run(odm_dir, cdir, images, match_res, master=master)
            tex = texture_control(ref, cdir / "mosaic.tif", tile, search, min_score, ratio, inside)
            n_ok = sum(c["ok"] for c in tex)
            _log(f"Tiles of {tile:g} m compared: {len(tex)}; clear matches: {n_ok}")
            if n_ok < 3 and not use_gcp:
                raise ValueError("fewer than 3 clear tile matches: the surface changed too much, "
                                 "the surveys barely overlap, or the offset is larger than --search")
            for c in tex:
                c.update(source="texture", name="", used=False)
            points += tex
            info["reference"] = str(to)
        if use_gcp:
            gc = gcp_control(odm_dir, master)
            if not gc and not use_tex:
                raise ValueError("no tagged GCP could be traced onto the DSM")
            _log(f"GCPs traced through the photos onto the DSM: {len(gc)}")
            for c in gc:
                c.update(source="gcp", ok=True, used=False, score=float("nan"), second=float("nan"))
            points += gc

        good = [c for c in points if c["ok"]]
        if method == "none":
            fn = lambda X, Y: (np.zeros(np.shape(X)), np.zeros(np.shape(X)))  # noqa: E731
            info.update(model="none", points=0, used=0)
            P = np.zeros((0, 2))
        else:
            P = np.array([[c["X"], c["Y"]] for c in good])
            D = np.array([[c["dE"], c["dN"]] for c in good])
            n_tex = sum(c["source"] == "texture" for c in good)
            mdl = model if model != "auto" else (
                "smooth" if n_tex >= 12 else "similarity" if len(good) >= 5 else "shift")
            fn, use, fit_info = fit(P, D, mdl, floor=0.03, smooth_m=3 * tile)
            info.update(fit_info)
            fe, fnn = fn(P[:, 0], P[:, 1])
            for c, u, a, b in zip(good, use, fe, fnn):
                c["used"] = bool(u)
                c["left"] = math.hypot(c["dE"] - a, c["dN"] - b)
            out_gcp = [c for c in good if c["source"] == "gcp" and not c["used"]]
            if out_gcp:
                info["gcp_left_out"] = [c["name"] for c in out_gcp]
                _log("GCPs left out, they disagree with the others: " + ", ".join(
                    f"{c['name']} (by {c['left'] * 100:.1f} cm)" for c in out_gcp))
            P = P[use]
            _log(f"Model: {info['model']}, {info['used']} of {info['points']} control points kept")
            _log(f"Shift onto the master grid: typically {info['shift_size_median_m'] * 100:.1f} cm, "
                 f"largest {info['shift_size_max_m'] * 100:.1f} cm; middle value "
                 f"{info['shift_median_m'][0] * 100:+.1f} cm east, "
                 f"{info['shift_median_m'][1] * 100:+.1f} cm north")
            _log(f"Left at the control points after the model: median "
                 f"{info['residual_median_m'] * 100:.1f} cm, largest "
                 f"{info['residual_max_m'] * 100:.1f} cm")
        field = ShiftField.for_master(master, fn, P)
        field.save(out_dir / "shift.tif")

        _log(f"Quick mosaic on the master grid at {match_res * 100:g} cm"
             + ("" if method == "none" else ", shifted") + "...")
        orthorect.run(odm_dir, cdir, images, match_res, master=master, shift=field)
        if use_tex:
            chk = [c for c in texture_control(ref, cdir / "mosaic.tif", tile, search, min_score,
                                              ratio, inside) if c["ok"]]
            if chk:
                r = np.array([math.hypot(c["dE"], c["dN"]) for c in chk])
                info.update(check_tiles=len(chk), check_median_m=float(np.median(r)),
                            check_p90_m=float(np.percentile(r, 90)))
                _log(f"Check, matched again after shifting: {len(chk)} tiles, offset median "
                     f"{np.median(r) * 100:.1f} cm, 90% of tiles under "
                     f"{np.percentile(r, 90) * 100:.1f} cm")
    finally:
        orthorect.QUIET = quiet
    for name in ("source.tif", "sources.csv", "overlaps.csv"):
        (cdir / name).unlink(missing_ok=True)

    # 'left' = distance between the point's own shift and the fitted model, metres
    keys = ["source", "name", "X", "Y", "dE", "dN", "ok", "used", "left", "score", "second"]
    with open(out_dir / "shift_points.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(keys)
        for c in points:
            c.setdefault("left", float("nan"))
            wr.writerow([f"{c[k]:.4f}" if isinstance(c[k], float) else c[k] for k in keys])
    info.update(method=method, master=asdict(master), odm=str(odm_dir),
                created=time.strftime("%Y-%m-%d %H:%M"))
    (out_dir / "shift.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    _log(f"Wrote shift.tif, shift.json, shift_points.csv and coreg/mosaic.tif in {out_dir} "
         f"({time.time() - t0:.0f} s)")
    return info
