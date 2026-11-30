"""Most-nadir mosaic of the original photos on ODM's DSM, without blending by default.

For every output pixel (ground cell): take its height from the DSM, project it into every
photo that sees it, and copy the colour from the photo whose camera is horizontally closest
(the most-nadir view). Pixel values are only resampled, never adjusted. Also records which
photo each pixel came from, and brightness ratios between overlapping photos for orthogain.

With feather > 0, seams are softened: within `feather` metres of a seam the pixel is a mix
of the two photos that meet there (50/50 on the seam, 100/0 at the feather distance).
Everything farther from a seam is still one photo's unmixed pixels. The second photo and
its weight are recorded (source2.tif, weight2.tif) so orthogain can apply the right gains.
"""

from __future__ import annotations

import csv
import math
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from pyproj import CRS, Transformer

from . import geotiff
from .imgio import ImageCache
from .odmrecon import Reconstruction

PAIR_SAMPLES = 500  # overlap samples kept per photo pair and tile
QUIET = False       # set by coreg for its quick mosaics


def _log(msg):
    if not QUIET:
        print(msg, flush=True)


def run(odm_dir: Path, out_dir: Path, images: Path | None = None, res: float | None = None,
        margin: int = 40, interp: str = "nearest", tile: int = 1024,
        feather: float = 0.0, master=None, shift=None) -> dict:
    """master: a mastergrid.MasterGrid to mosaic onto (its CRS, origin and extent) instead
    of the DSM's own grid; shift: a mastergrid.ShiftField of this survey onto the master."""
    odm_dir, out_dir = Path(odm_dir), Path(out_dir)
    images = Path(images) if images else odm_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    rec = Reconstruction(odm_dir)
    dsm, dgrid, nodata = geotiff.read(odm_dir / "odm_dem" / "dsm.tif")
    dsm = dsm.astype(np.float32)
    if dsm.ndim == 3:
        dsm = dsm[..., 0]
    valid_dsm = np.isfinite(dsm) & (dsm > -1000)
    if nodata is not None:
        valid_dsm &= dsm != nodata
    if not dgrid.epsg:
        raise ValueError("DSM has no EPSG code")
    crs = CRS.from_epsg(dgrid.epsg)
    zvals = dsm[valid_dsm]
    zmin, zmax = float(zvals.min()), float(zvals.max())
    dsm_filled = np.where(valid_dsm, dsm, np.float32(np.median(zvals)))

    shots = [s for s in rec.shots.values() if (images / s.name).exists()]
    missing = len(rec.shots) - len(shots)
    if not shots:
        raise FileNotFoundError(f"none of the reconstructed photos found in {images}")
    if missing:
        _log(f"WARNING: {missing} reconstructed photos not found in {images}")

    err = rec.fit_map(crs, dgrid.bounds, (zmin - 5, zmax + 60))
    z_ground = float(np.median(zvals))
    gsd = np.median([(s.centre_map[2] - z_ground) / s.camera.focal_px for s in shots])
    res = res or (master.res if master else round(float(gsd), 3))
    _log(f"{len(shots)} photos, DSM {dgrid.width}x{dgrid.height} at {dgrid.res:.3f} m, "
         f"photo GSD {gsd * 100:.2f} cm, output {res * 100:.2f} cm/px "
         f"(transform fit {err * 1000:.2f} mm)")

    to_dsm = None
    if master is not None:
        grid = master.grid(res)
        W, H = grid.width, grid.height
        if master.epsg != dgrid.epsg:
            to_dsm = Transformer.from_crs(CRS.from_epsg(master.epsg), crs, always_xy=True)
        _log(f"Master grid '{master.name}' (EPSG:{master.epsg})"
             + (", with this survey's shift field" if shift is not None else ", no shift field"))
    else:
        # output grid: DSM extent, snapped to res
        xmin, ymin, xmax, ymax = dgrid.bounds
        x0 = math.floor(xmin / res) * res
        y0 = math.ceil(ymax / res) * res
        W = int(math.ceil((xmax - x0) / res))
        H = int(math.ceil((y0 - ymin) / res))
        grid = geotiff.Grid(x0, y0, res, W, H, dgrid.epsg)
    _log(f"Mosaic {W} x {H} px ({W * res:.0f} x {H * res:.0f} m)")

    tmp_files = []

    def alloc(shape, dtype, name):
        arr, path = geotiff.alloc(shape, dtype, out_dir, name)
        if path is not None:
            tmp_files.append(path)
        return arr

    mosaic = alloc((H, W, 4), np.uint8, "mosaic")
    source = alloc((H, W), np.uint16, "source")
    if tmp_files:
        _log("Low free memory: working arrays are kept on disk (slower)")
    if feather > 0:
        source2 = alloc((H, W), np.uint16, "source2")
        weight2 = alloc((H, W), np.uint8, "weight2")   # second photo's weight x 255 (0-127)
        _log(f"Feathering seams over {feather * 100:.0f} cm on each side")
    n_mixed = n_filled = 0
    used_set: set = set()
    cache = ImageCache(32)

    # rough ground footprint radius of each photo, for picking candidates per tile
    cams = np.array([s.centre_map for s in shots])
    radius = np.array([(s.centre_map[2] - zmin) * math.hypot(s.camera.width, s.camera.height)
                       / 2 / s.camera.focal_px * 1.15 for s in shots])
    pair_logs: dict[tuple, list] = defaultdict(list)
    rng = np.random.default_rng(0)

    tiles = [(r, c) for r in range(0, H, tile) for c in range(0, W, tile)]
    # visit tiles along the survey's long axis so photos stay in the cache
    if W >= H:
        tiles.sort(key=lambda rc: (rc[1], rc[0]))
    n_done = 0
    for r0, c0 in tiles:
        th, tw = min(tile, H - r0), min(tile, W - c0)
        cols, rows = np.meshgrid(np.arange(c0, c0 + tw), np.arange(r0, r0 + th))
        X, Y = grid.xy(cols, rows)
        if shift is not None:
            sde, sdn = shift.sample(X, Y)
            X, Y = X + sde, Y + sdn
        if to_dsm is not None:
            # master CRS -> DSM CRS; over one tile the two map projections differ by an
            # affine map to well under a millimetre, so fit it on the tile's corners
            cx = np.array([grid.x0 + c0 * res, grid.x0 + (c0 + tw) * res])
            cy = np.array([grid.y0 - r0 * res, grid.y0 - (r0 + th) * res])
            gx, gy = np.meshgrid(cx, cy)
            ux, uy = to_dsm.transform(gx.ravel(), gy.ravel())
            A = np.c_[np.ones(4), gx.ravel() - cx[0], gy.ravel() - cy[0]]
            kx, *_ = np.linalg.lstsq(A, np.asarray(ux), rcond=None)
            ky, *_ = np.linalg.lstsq(A, np.asarray(uy), rcond=None)
            dx_, dy_ = X - cx[0], Y - cy[0]
            X, Y = kx[0] + kx[1] * dx_ + kx[2] * dy_, ky[0] + ky[1] * dx_ + ky[2] * dy_
        if master is not None:
            # the master grid is in true coordinates; ODM's DSM and cameras are in ODM's
            # own slightly stretched frame (see odmrecon)
            X, Y = rec.to_odm(X, Y)
        tx, ty = X.mean(), Y.mean()
        half = math.hypot(tw, th) * res / 2
        cand = np.nonzero(np.hypot(cams[:, 0] - tx, cams[:, 1] - ty) < radius + half)[0]
        if cand.size == 0:
            continue
        dc, dr = dgrid.col_row(X, Y)
        Z = cv2.remap(dsm_filled, dc.astype(np.float32), dr.astype(np.float32), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)
        ok_dsm = cv2.remap(valid_dsm.astype(np.uint8), dc.astype(np.float32),
                           dr.astype(np.float32), cv2.INTER_NEAREST, borderValue=0) > 0
        if not ok_dsm.any():
            continue
        P = rec.map_to_topo(X.ravel(), Y.ravel(), Z.ravel())
        best = np.full(th * tw, np.inf)
        choice = np.full(th * tw, -1, np.int32)
        maps = {}
        dist2 = {}
        for k in cand:
            s = shots[k]
            u, v, depth = s.project(P)
            ok = (depth > 0) & (u >= margin) & (v >= margin) & \
                 (u <= s.camera.width - 1 - margin) & (v <= s.camera.height - 1 - margin) & \
                 ok_dsm.ravel()
            if not ok.any():
                continue
            d2 = (X.ravel() - s.centre_map[0]) ** 2 + (Y.ravel() - s.centre_map[1]) ** 2
            d2 = np.where(ok, d2, np.inf)
            if feather > 0:
                dist2[k] = d2.astype(np.float32)
            better = d2 < best
            best[better] = d2[better]
            choice[better] = k
            maps[k] = (u.reshape(th, tw).astype(np.float32), v.reshape(th, tw).astype(np.float32),
                       ok.reshape(th, tw))
        if not maps:
            continue
        flag = cv2.INTER_NEAREST if interp == "nearest" else cv2.INTER_LINEAR
        choice = choice.reshape(th, tw)
        out = np.zeros((th, tw, 3), np.uint8)
        samples = {}
        for k, (u, v, ok) in maps.items():
            img = cache.get(str(images / shots[k].name))
            px = cv2.remap(img, u, v, flag, borderMode=cv2.BORDER_CONSTANT)
            sel = choice == k
            out[sel] = px[sel]
            samples[k] = (px, ok)
        # overlap statistics for orthogain: log ratios of photo pairs on shared cells
        keys = sorted(samples)
        sub = (slice(None, None, 4), slice(None, None, 4))
        for i, a in enumerate(keys):
            pa, oka = samples[a]
            for b in keys[i + 1:]:
                pb, okb = samples[b]
                both = (oka & okb)[sub]
                if both.sum() < 200:
                    continue
                va = pa[sub][both].astype(np.float32)
                vb = pb[sub][both].astype(np.float32)
                good = (va.min(1) > 10) & (vb.min(1) > 10) & (va.max(1) < 245) & (vb.max(1) < 245)
                if good.sum() < 200:
                    continue
                lr = np.log(va[good]) - np.log(vb[good])
                if len(lr) > PAIR_SAMPLES:
                    lr = lr[rng.choice(len(lr), PAIR_SAMPLES, replace=False)]
                pair_logs[(a, b)].append(lr)
        if feather > 0:
            # second photo = the one whose seam with the chosen photo is nearest; the seam
            # between cameras b and i is their bisector, at (d_i^2 - d_b^2) / (2 |c_i - c_b|)
            sdist = np.full(th * tw, np.inf, np.float32)
            second = np.full(th * tw, -1, np.int32)
            flat = choice.ravel()
            for b in np.unique(flat[flat >= 0]):
                idx = np.nonzero(flat == b)[0]
                db = dist2[b][idx]
                for i, d2i in dist2.items():
                    if i == b:
                        continue
                    base = math.hypot(cams[i, 0] - cams[b, 0], cams[i, 1] - cams[b, 1])
                    if base < 0.05:
                        continue
                    sd = (d2i[idx] - db) / (2 * base)
                    closer = sd < sdist[idx]
                    sdist[idx[closer]] = sd[closer]
                    second[idx[closer]] = i
            w2 = np.clip(0.5 * (1 - sdist / feather), 0, 0.5)
            w2[second < 0] = 0
            w2 = w2.reshape(th, tw)
            second = second.reshape(th, tw)
            mix = w2 > 0
            if mix.any():
                acc = out.astype(np.float32) * (1 - w2[..., None])
                for k in np.unique(second[mix]):
                    m = mix & (second == k)
                    acc[m] += samples[k][0][m].astype(np.float32) * w2[m][:, None]
                out[mix] = np.clip(np.rint(acc[mix]), 0, 255).astype(np.uint8)
                source2[r0:r0 + th, c0:c0 + tw][mix] = (second[mix] + 1).astype(np.uint16)
                weight2[r0:r0 + th, c0:c0 + tw][mix] = np.rint(w2[mix] * 255).astype(np.uint8)
                n_mixed += int(mix.sum())
        sel = choice >= 0
        tile_mosaic = mosaic[r0:r0 + th, c0:c0 + tw]
        tile_mosaic[..., :3][sel] = out[..., ::-1][sel]  # BGR -> RGB
        tile_mosaic[..., 3][sel] = 255
        source[r0:r0 + th, c0:c0 + tw][sel] = (choice[sel] + 1).astype(np.uint16)
        n_filled += int(sel.sum())
        used_set.update(np.unique(choice[sel]).tolist())
        n_done += 1
        if n_done % 20 == 0:
            _log(f"  {n_done}/{len(tiles)} tiles")

    _log("Writing mosaic...")
    geotiff.write(out_dir / "mosaic.tif", mosaic, grid, alpha=True)
    geotiff.write(out_dir / "source.tif", source, grid, nodata=0)
    for name in ("source2.tif", "weight2.tif"):  # never leave files of an earlier feathered run
        (out_dir / name).unlink(missing_ok=True)
    if feather > 0:
        geotiff.write(out_dir / "source2.tif", source2, grid, nodata=0)
        geotiff.write(out_dir / "weight2.tif", weight2, grid)
        _log(f"Feathered (mixed) pixels: {n_mixed / max(n_filled, 1):.1%} of the mosaic")
    with open(out_dir / "sources.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["index", "photo", "camera_x", "camera_y", "camera_z"])
        for k, s in enumerate(shots):
            wr.writerow([k + 1, s.name, f"{s.centre_map[0]:.3f}", f"{s.centre_map[1]:.3f}",
                         f"{s.centre_map[2]:.3f}"])
    with open(out_dir / "overlaps.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["index_a", "index_b", "samples", "logratio_r", "logratio_g", "logratio_b"])
        for (a, b), parts in sorted(pair_logs.items()):
            lr = np.concatenate(parts)
            med = np.median(lr, axis=0)  # BGR order
            wr.writerow([a + 1, b + 1, len(lr), f"{med[2]:.5f}", f"{med[1]:.5f}", f"{med[0]:.5f}"])
    used = len(used_set)
    del mosaic, source
    if feather > 0:
        del source2, weight2
    for f in tmp_files:
        f.unlink(missing_ok=True)
    _log(f"Done in {time.time() - t0:.0f} s: {used} photos used, {len(pair_logs)} overlapping "
         f"photo pairs measured. Outputs in {out_dir}")
    return {"photos": used, "pairs": len(pair_logs), "grid": grid}
