"""Command line: hmc-gcp <tool> ...; hmc-gcp help lists the tools."""

from __future__ import annotations

import argparse
from pathlib import Path


def _size(s: str) -> tuple[int, int]:
    w, h = s.lower().split("x")
    return int(w), int(h)


def _default_out(images: Path) -> Path:
    images = images.resolve()
    return images.parent / f"{images.name}_gcp"


def _build_odm(s, a, out: Path, sv, r: dict):
    from .odm import build_project, default_dir
    odm_dir = a.odm_dir or default_dir(a.images, sv.folder if sv else None)
    photos = [Path(sh.path) for sh in s.shots.values()]
    cmds = build_project(odm_dir, photos, out / "gcp_list.txt", a.odm_cameras, a.odm_threads)
    geo = Path(odm_dir) / "geo.txt"
    if a.no_geo:
        if geo.exists():
            geo.unlink()
    else:
        n = s.write_geo(geo)
        print(f"geo.txt: {n} photo positions with corrected heights")
    if r.get("control", 0) < 3:
        print("WARNING: fewer than 3 control GCPs in gcp_list.txt; ODM needs at least 3.")
    print("\nRun in the ODM Console:")
    for title, why, cmd in cmds:
        print(f"\n{title}: {why}\n{cmd}")
    print(f"\n(also saved in {Path(odm_dir) / 'odm_command.txt'})")


def _ask(prompt: str) -> str:
    while True:
        ans = input(prompt).strip().lower()
        if ans in ("y", "yes", "n", "no", "q", "quit"):
            return ans[0]
        print("  please answer y (yes), n (no) or q (stop asking)")


def _pick_checkpoints(s, a, out: Path):
    """Suggest checkpoints among the control GCPs, ask, save and re-export."""
    from .checkpoints import save, suggest
    from .session import ACCEPTED
    if a.reset:
        s.settings["checkpoints"] = list(a.checkpoint)
    current = list(s.settings["checkpoints"])
    n_photos = {g["name"]: 0 for g in s.gcps}
    for it in s.items:
        if it.status in ACCEPTED and it.px:
            n_photos[it.gcp] += 1
    control = [dict(g, n_photos=n_photos[g["name"]]) for g in s.gcps
               if n_photos[g["name"]] >= s.settings["min_images"] and g["name"] not in current]
    print(f"\nControl GCPs: {len(control)}. Checkpoints already chosen: "
          f"{', '.join(current) if current else 'none'}")
    count = a.count if a.count is not None else max(2, round(len(control) / 4))
    picks = suggest(control, count, a.min_control)
    if not picks:
        print(f"No suggestions: keeping at least {a.min_control} control GCPs "
              "(change with --min-control).")
        return None
    print("Suggested checkpoints (most redundant control GCPs first; the GCPs at both ends of "
          "the survey are never suggested):\n")
    chosen = []
    for g in picks:
        line = (f"  {g['name']}: {g['n_photos']} photos, {g['along_m']:.0f} m along the survey, "
                f"nearest control GCP {g['nearest_control_m']:.0f} m away")
        if a.yes:
            print(line + "  -> checkpoint")
            chosen.append(g["name"])
            continue
        print(line)
        ans = _ask("  Use as checkpoint? [y/n/q] ")
        if ans == "q":
            break
        if ans == "y":
            chosen.append(g["name"])
    if not chosen:
        print("Nothing changed.")
        return None
    s.settings["checkpoints"] = sorted(set(current) | set(chosen))
    save(out, s.settings["checkpoints"])
    s.save()
    r = s.export()
    print(f"\nCheckpoints now: {', '.join(s.settings['checkpoints'])} "
          f"(saved in {out / 'checkpoints.txt'})")
    print(f"Exported {r['control']} control GCPs, {r['checkpoints']} checkpoints, "
          f"{r['untagged']} untagged to {out}")
    return r


def _odm_folder(p, folder: Path) -> Path:
    """Survey folder -> <survey>/odm; ODM folder as is."""
    folder = Path(folder)
    for cand in (folder / "odm", folder):
        if (cand / "opensfm").is_dir() or (cand / "odm_dem").is_dir():
            return cand
    p.error(f"no ODM project found in {folder}")


def _ortho_folder(p, folder: Path) -> Path:
    folder = Path(folder)
    for cand in (folder, folder / "orthorect", folder / "odm" / "orthorect"):
        if (cand / "mosaic.tif").exists() and (cand / "source.tif").exists():
            return cand
    p.error(f"no orthorect output (mosaic.tif, source.tif) found in {folder}; run orthorect first")


def _mosaic_path(p, ref: Path) -> Path:
    ref = Path(ref)
    if ref.is_file():
        return ref
    d = _ortho_folder(p, ref)
    return d / "mosaic_gain.tif" if (d / "mosaic_gain.tif").exists() else d / "mosaic.tif"


def _resolve_inputs(p, a, sv):
    """Fill GeoPackage, layer and plan from the survey folder; error if missing."""
    if sv:
        a.gpkg = a.gpkg or sv.gpkg
        a.layer = a.layer or sv.layer
        if not a.plan and not a.no_plan:
            a.plan = sv.plan
        print(f"  GCPs: {a.gpkg} / {a.layer}")
        print(f"  plan: {a.plan or 'none'}")
    if a.no_plan:
        a.plan = None
    if not a.gpkg or not a.layer:
        msg = "GeoPackage and layer were not given"
        if sv:
            msg += f" and not found for survey {sv.name}"
        if a.gpkg:
            from .gpkg import list_layers
            msg += f". Layers in {a.gpkg}: {', '.join(list_layers(a.gpkg))}"
        p.error(msg)


def _add_session_args(t):
    """Arguments shared by tag and pick-checkpoints."""
    t.add_argument("images", type=Path,
                   help="survey folder (finds uav/ortho, uav/mission/waypoints.csv, gcp.gpkg and "
                        "the '<survey> gcp' layer), or a folder with the drone photos (JPG)")
    t.add_argument("gpkg", type=Path, nargs="?",
                   help="GeoPackage with the surveyed GCP points (found automatically in "
                        "survey-folder mode)")
    t.add_argument("layer", nargs="?",
                   help="point layer in the GeoPackage (default in survey-folder mode: "
                        "'<survey> gcp')")
    t.add_argument("-o", "--out", type=Path,
                   help="output folder (default: <images folder>_gcp next to it)")
    t.add_argument("--name-field", default="name", help="attribute with the GCP name (default: feature id)")
    t.add_argument("--z-field", help="attribute with the GCP height, if the points are 2D")
    t.add_argument("--takeoff-alt", type=float,
                   help="starting take-off height, in the same height system as the GCPs "
                        "(default: median GCP height); refined per flight from the tags")
    t.add_argument("--flight-gap", type=float, default=120.0, metavar="SECONDS",
                   help="a pause between photos longer than this starts a new flight with its "
                        "own learned take-off height (default 120)")
    t.add_argument("--plan", type=Path,
                   help="flight plan CSV (Litchi style); heading and gimbal pitch are taken from it "
                        "(default in survey-folder mode: uav/mission/waypoints.csv)")
    t.add_argument("--no-plan", action="store_true", help="do not use a flight plan")
    t.add_argument("--target-size", type=float, default=0.40,
                   help="target side length in metres (default 0.40)")
    t.add_argument("--search-radius", type=float, default=10.0,
                   help="search radius in metres before any tag is confirmed (default 10)")
    t.add_argument("--refine-radius", type=float, default=2.5,
                   help="search radius in metres once 2 tags are confirmed (default 2.5)")
    t.add_argument("--focal35", type=float,
                   help="35 mm equivalent focal length, if missing from EXIF (Mini 3: 24)")
    t.add_argument("--min-images", type=int, default=2,
                   help="photos a GCP needs to go into gcp_list.txt (default 2)")
    t.add_argument("--checkpoint", action="append", default=[], metavar="NAME",
                   help="keep this GCP out of gcp_list.txt and export it as a checkpoint "
                        "(repeatable)")
    t.add_argument("--auto-accept", type=float, default=0.75, metavar="SCORE",
                   help="detect all unreviewed pairs first and accept those scoring at least "
                        "SCORE (0-1) with a visible centre dot (default 0.75)")
    t.add_argument("--no-auto", action="store_true",
                   help="do not auto-accept; review every pair by hand")
    t.add_argument("--odm-dir", type=Path,
                   help="ODM project folder to build on exit (default: <survey>/odm, or "
                        "<images folder>_odm next to it)")
    t.add_argument("--no-odm", action="store_true", help="do not build the ODM project folder")
    t.add_argument("--odm-cameras", type=Path, metavar="CAMERAS_JSON",
                   help="cameras.json from an earlier ODM run; adds --cameras and "
                        "--use-fixed-camera-params to the printed ODM command")
    t.add_argument("--no-geo", action="store_true",
                   help="do not write geo.txt (corrected photo positions) to the ODM folder")
    t.add_argument("--odm-threads", type=int, metavar="N",
                   help="--max-concurrency for ODM (default: logical processors minus 2)")
    t.add_argument("--show-rejected", action="store_true",
                   help="also stop at pairs marked not visible when stepping (toggle with V)")
    t.add_argument("--export-only", action="store_true",
                   help="write the output files from saved tags without opening the window")
    t.add_argument("--window", type=_size, default=(1500, 950), help="window size, e.g. 1500x950")


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="hmc-gcp",
        description="Ground control tagging for ODM, mosaics from the original photos, and "
                    "tools to bring surveys onto one grid. 'hmc-gcp help' lists the tools; "
                    "'hmc-gcp help <tool>' explains one.")
    sub = p.add_subparsers(dest="cmd")

    t = sub.add_parser("tag", help="find and confirm GCP targets in the photos")
    _add_session_args(t)

    c = sub.add_parser("pick-checkpoints",
                       help="suggest GCPs to hold out as checkpoints and ask yes/no for each")
    _add_session_args(c)
    c.add_argument("--count", type=int, metavar="N",
                   help="number of checkpoints to suggest (default: about a quarter of the "
                        "control GCPs, at least 2)")
    c.add_argument("--min-control", type=int, default=5,
                   help="never leave fewer control GCPs than this (default 5)")
    c.add_argument("--reset", action="store_true",
                   help="forget the earlier checkpoint choice and start over")
    c.add_argument("--yes", action="store_true", help="accept all suggestions without asking")

    v = sub.add_parser("view", help="page through the photos and see the tags")
    v.add_argument("images", type=Path, help="survey folder, or folder with the drone photos (JPG)")
    v.add_argument("-o", "--out", type=Path,
                   help="output folder used by 'tag' (default: <images folder>_gcp)")
    v.add_argument("--window", type=_size, default=(1500, 950), help="window size, e.g. 1500x950")

    o = sub.add_parser("orthorect",
                       help="mosaic the original photos on ODM's DSM (most-nadir pixel, no blending)")
    o.add_argument("folder", type=Path, help="survey folder or ODM project folder")
    o.add_argument("-o", "--out", type=Path, help="output folder (default: <ODM folder>/orthorect)")
    o.add_argument("--images", type=Path,
                   help="photos to mosaic (default: <ODM folder>/images). File names must match; "
                        "e.g. TIFFs developed from RAW with the same names")
    o.add_argument("--res", type=float, metavar="M",
                   help="pixel size in metres (default: the photos' ground pixel size, ~0.01; "
                        "on a master grid: the grid's pixel size)")
    o.add_argument("--margin", type=int, default=40,
                   help="photo border in pixels never used (default 40)")
    o.add_argument("--interp", choices=["nearest", "bilinear"], default="nearest",
                   help="resampling (default nearest: keeps the original pixel values)")
    o.add_argument("--feather", type=float, default=0.0, metavar="M",
                   help="soften seams: mix the two photos within this distance of a seam "
                        "(e.g. 0.15; default 0 = hard seams, every pixel from one photo)")
    o.add_argument("--grid", type=Path, metavar="FILE",
                   help="master grid file to mosaic onto (made by 'grid'). Not needed after "
                        "'coreg': the survey's master grid and shift field are then used "
                        "automatically")
    o.add_argument("--own-grid", action="store_true",
                   help="ignore the co-registration (shift.json): mosaic on the survey's own "
                        "grid, without shift")

    g = sub.add_parser("orthogain",
                       help="balance photo brightness in an orthorect mosaic, optionally to a "
                            "reference mosaic")
    g.add_argument("folder", type=Path, help="orthorect output folder, ODM folder or survey folder")
    g.add_argument("--reference", type=Path,
                   help="mosaic to match overall brightness to (a .tif, or a survey / ODM / "
                        "orthorect folder: its mosaic_gain.tif, else mosaic.tif)")
    g.add_argument("-o", "--out", type=Path, help="output file (default: mosaic_gain.tif)")

    m = sub.add_parser("orthomatch",
                       help="give an orthophoto (e.g. ODM's) the large-scale brightness of a "
                            "gain-balanced orthorect mosaic, keeping its own detail")
    m.add_argument("target", type=Path, help="orthophoto to correct (RGB(A) GeoTIFF, tiled)")
    m.add_argument("--reference", type=Path, required=True,
                   help="gain-balanced mosaic of the same survey (orthogain's mosaic_gain.tif)")
    m.add_argument("-o", "--out", type=Path,
                   help="output file (default: <target>_gain.tif next to the target)")
    m.add_argument("--window", type=float, default=3.0, metavar="M",
                   help="size of the brightness transfer in metres (default 3); smaller follows "
                        "the reference more closely but carries more of its seams")

    c = sub.add_parser("colormatch",
                       help="match the colours of an orthophoto (e.g. day 1) to another of the "
                            "same place (day 2): one robust colour transform for the scene")
    c.add_argument("target", type=Path, help="orthophoto to change (RGB(A) GeoTIFF, tiled)")
    c.add_argument("--reference", type=Path, required=True, help="orthophoto to match")
    c.add_argument("-o", "--out", type=Path,
                   help="output file (default: <target>_match.tif next to the target)")
    c.add_argument("--method", choices=["gain", "curves"], default="gain",
                   help="gain: brightness and colour balance (gain and offset per channel in "
                        "linear light); curves: also a tone curve per channel to match "
                        "contrast (default gain)")
    c.add_argument("--cell", type=float, default=0.5, metavar="M",
                   help="averaging cell in metres; larger tolerates more misalignment between "
                        "the days (default 0.5)")

    sh = sub.add_parser("shadows",
                        help="remove cast sun shadows from an orthophoto, using the DSM and the "
                             "sun position to find them and the image to calibrate")
    sh.add_argument("ortho", type=Path, help="orthophoto (RGB(A) GeoTIFF, tiled)")
    sh.add_argument("--dsm", type=Path, required=True, help="DSM of the same survey (odm_dem/dsm.tif)")
    tm = sh.add_mutually_exclusive_group(required=True)
    tm.add_argument("--photos", type=Path,
                    help="folder with the survey's photos: the sun is computed for their median "
                         "capture time")
    tm.add_argument("--time", help="capture time, e.g. 2026-11-06T12:47 (local, see --utc-offset) "
                                   "or 2026-11-06T10:47Z")
    tm.add_argument("--sun", type=float, nargs=2, metavar=("AZ", "EL"),
                    help="sun azimuth and elevation in degrees, instead of a time")
    sh.add_argument("--utc-offset", type=float, default=2.0, metavar="H",
                    help="camera clock / --time offset from UTC in hours (default 2: Lithuanian "
                         "winter time; 3 in summer)")
    sh.add_argument("-o", "--out", type=Path,
                    help="output file (default: <ortho>_noshadow.tif next to it)")
    sh.add_argument("--mask", action="store_true",
                    help="also write the predicted shadow mask (<ortho>_shadowmask.tif, DSM grid)")
    sh.add_argument("--tolerance", type=float, default=0.05, metavar="M",
                    help="height an obstacle must rise above the sun line to cast a shadow "
                         "(default 0.05; larger ignores DSM noise)")
    sh.add_argument("--search", type=float, default=0.3, metavar="M",
                    help="margin around predicted shadows where pixels are checked, for DSM "
                         "inaccuracy (default 0.3)")
    sh.add_argument("--band", type=float, default=0.3, metavar="M",
                    help="width of the inside/outside bands used for calibration (default 0.3)")

    u = sub.add_parser("unmix",
                       help="unmix an RGB orthophoto into quartz, heavy-mineral and shadow "
                            "fractions from three picked map points")
    u.add_argument("raster", type=Path, help="orthophoto (RGB(A) GeoTIFF, tiled)")
    for name, what in (("quartz", "clean quartz sand"), ("minerals", "pure heavy-mineral lamina"),
                       ("shadow", "quartz sand in full shadow")):
        u.add_argument(f"--{name}", type=float, nargs=2, required=True, metavar=("E", "N"),
                       help=f"map coordinate of {what}")
    u.add_argument("--crs", default="EPSG:3346",
                   help="CRS of the coordinates (default EPSG:3346, LKS94, as in QGIS)")
    u.add_argument("--radius", type=float, default=0.05, metavar="M",
                   help="average the colour within this radius of each point (default 0.05)")
    u.add_argument("--max-shadow", type=float, default=0.7,
                   help="mask the mineral share where the shadow fraction is above this "
                        "(default 0.7)")
    u.add_argument("-o", "--out", type=Path, help="output folder (default: next to the raster)")

    w = sub.add_parser("worldfiles",
                       help="roughly georeference photos from their metadata (one .vrt per "
                            "photo, for previews in QGIS)")
    w.add_argument("images", type=Path, help="folder with the drone photos (JPG)")
    w.add_argument("-o", "--out", type=Path,
                   help="output folder (default: a 'vrt' subfolder of the photo folder)")
    w.add_argument("--crs", default="EPSG:3346", help="output CRS (default EPSG:3346, LKS94)")
    w.add_argument("--plan", type=Path, help="Litchi waypoint CSV for headings (default: EXIF)")
    w.add_argument("--height-offset", type=float, default=0.0, metavar="M",
                   help="add to the height above take-off, e.g. if you took off from a dune "
                        "(negative) or below the beach (positive); default 0")
    w.add_argument("--focal35", type=float,
                   help="35 mm equivalent focal length (default: EXIF, else 26 mm)")
    w.add_argument("--height", type=float, metavar="M",
                   help="camera height above ground for photos without a drone height "
                        "(phone photos, e.g. 1.5); they are taken as looking straight down")
    w.add_argument("--no-overlap", action="store_true",
                   help="shift photos north (map y) as needed so that no footprints overlap")
    w.add_argument("--heading", type=float, metavar="DEG",
                   help="direction the top of the photo points, degrees from north, for photos "
                        "without a heading or compass direction (default 0 = north)")

    gr = sub.add_parser("grid", help="define the master grid of a place from one survey")
    gr.add_argument("folder", type=Path,
                    help="survey folder or ODM project folder whose DSM extent the grid covers")
    gr.add_argument("-o", "--out", type=Path, metavar="FILE",
                    help="grid file to write (default: <project>/grids/<place>.json, the place "
                         "being the survey name without its date and L-number: "
                         "2026-11-27-L1-pervalka -> grids/pervalka.json)")
    gr.add_argument("--crs", default="EPSG:3346",
                    help="coordinate system of the grid (default EPSG:3346, LKS94)")
    gr.add_argument("--res", type=float, default=0.01, metavar="M",
                    help="pixel size in metres (default 0.01)")
    gr.add_argument("--pad", type=float, default=20.0, metavar="M",
                    help="margin added around the DSM extent, for later surveys that reach "
                         "further (default 20)")
    gr.add_argument("--name", help="name of the grid (default: the place)")
    gr.add_argument("--force", action="store_true",
                    help="replace an existing grid file (mosaics on the old grid must then be "
                         "built again)")

    cg = sub.add_parser("coreg",
                        help="work out a survey's shift field onto the master grid, from its "
                             "GCPs or by matching texture to a survey already on the grid")
    cg.add_argument("folder", type=Path, help="survey folder or ODM project folder")
    cg.add_argument("--grid", type=Path, metavar="FILE",
                    help="master grid file (default: <project>/grids/<place>.json, the place "
                         "taken from the survey name: 2026-11-27-L1-pervalka -> pervalka)")
    cg.add_argument("--to", type=Path, metavar="SURVEY",
                    help="survey (or ODM folder) that is already co-registered, to match "
                         "texture against")
    cg.add_argument("--method", choices=["auto", "gcp", "texture", "both", "none"], default="auto",
                    help="where the control comes from: gcp (this survey's tagged GCPs), "
                         "texture (tiles matched to --to), both, or none (no shift; the survey "
                         "is taken as it is). Default auto: texture with --to, otherwise gcp")
    cg.add_argument("--mask", type=Path, metavar="GPKG",
                    help="texture: use only tiles whose centre is inside the polygons of this "
                         "GeoPackage (the static zones). Default: all tiles, with changed "
                         "ground rejected automatically")
    cg.add_argument("--mask-layer", metavar="NAME",
                    help="polygon layer in --mask (default: the first polygon layer)")
    cg.add_argument("--model", choices=["auto", "shift", "similarity", "affine", "smooth"],
                    default="auto",
                    help="shape of the shift field: shift (one offset), similarity (offset, "
                         "rotation, scale), affine (also shear), smooth (affine plus a smooth "
                         "local correction that fades away from the control points). Default "
                         "auto: smooth with 12 or more texture tiles, similarity with 5 or more "
                         "points, else shift")
    cg.add_argument("--match-res", type=float, default=0.02, metavar="M",
                    help="pixel size of the quick mosaic used for checking and matching "
                         "(default 0.02). With --to, the reference survey's value is used")
    cg.add_argument("--tile", type=float, default=5.0, metavar="M",
                    help="texture: tile size in metres (default 5). Smaller follows local "
                         "distortion more closely but matches less reliably")
    cg.add_argument("--search", type=float, default=1.5, metavar="M",
                    help="texture: largest offset looked for, in metres (default 1.5)")
    cg.add_argument("--min-score", type=float, default=0.3,
                    help="texture: lowest correlation (0-1) for a tile to count (default 0.3)")
    cg.add_argument("--ratio", type=float, default=1.3,
                    help="texture: the best match must score this many times the second best "
                         "place (default 1.3)")
    cg.add_argument("--images", type=Path,
                    help="photos to use (default: <ODM folder>/images)")

    hp = sub.add_parser("help", help="list the tools, or explain one with all its parameters")
    hp.add_argument("tool", nargs="?", help="tool to explain (default: list all tools)")

    a = p.parse_args(argv)
    if a.cmd in (None, "help"):
        from . import helptext
        name = getattr(a, "tool", None)
        if not name:
            print(helptext.overview())
        elif name not in sub.choices:
            p.error(f"no tool called '{name}'. Tools: {', '.join(sub.choices)}")
        else:
            print(helptext.tool(name, sub.choices[name].format_help()))
        return
    if a.cmd == "grid":
        from . import mastergrid
        odm = _odm_folder(p, a.folder)
        survey = odm.parent if odm.name == "odm" else odm
        out = a.out or mastergrid.default_path(survey)
        if out.exists() and not a.force:
            p.error(f"{out} already exists; surveys may already be on that grid. Use --force to "
                    "replace it, or -o for another file")
        try:
            m = mastergrid.from_dsm(odm / "odm_dem" / "dsm.tif", a.crs, a.res, a.pad,
                                    a.name or mastergrid.location(survey.resolve().name),
                                    survey.resolve().name)
        except (ValueError, FileNotFoundError) as e:
            p.error(str(e))
        m.save(out)
        print(f"Master grid '{m.name}': EPSG:{m.epsg}, pixel {m.res * 100:g} cm, "
              f"{m.width} x {m.height} px ({m.width * m.res:.0f} x {m.height * m.res:.0f} m), "
              f"west edge {m.x0:.2f}, north edge {m.y0:.2f}")
        print(f"Saved to {out}\nNext: hmc-gcp coreg <survey>, for each survey of this place.")
        return
    if a.cmd == "coreg":
        from . import coreg, mastergrid
        odm = _odm_folder(p, a.folder)
        survey = odm.parent if odm.name == "odm" else odm
        gfile = a.grid or mastergrid.default_path(survey)
        if not gfile.exists():
            p.error(f"master grid {gfile} not found; make it first with: hmc-gcp grid <survey>")
        to = None
        if a.to:
            to = _odm_folder(p, a.to) / "orthorect"
        try:
            coreg.run(odm, odm / "orthorect", mastergrid.MasterGrid.load(gfile), a.method, to,
                      a.mask, a.mask_layer, a.match_res, a.tile, a.search, a.min_score, a.ratio,
                      a.model, a.images)
        except (ValueError, FileNotFoundError, RuntimeError) as e:
            p.error(str(e))
        print("Next: hmc-gcp orthorect <survey> builds the full mosaic on the master grid.")
        return
    if a.cmd == "orthorect":
        odm = _odm_folder(p, a.folder)
        from . import orthorect
        out = a.out or odm / "orthorect"
        master = shift = None
        try:
            if a.grid:
                from .mastergrid import MasterGrid
                master = MasterGrid.load(a.grid)
            if not a.own_grid:
                from .coreg import load_registered
                reg = load_registered(odm / "orthorect")
                if reg and (master is None or reg[0].same_as(master)):
                    master, shift = reg
                elif reg:
                    p.error(f"this survey was co-registered on master grid '{reg[0].name}', not "
                            f"the grid in {a.grid}; run coreg again with that grid")
            orthorect.run(odm, out, a.images, a.res, a.margin, a.interp,
                          feather=a.feather, master=master, shift=shift)
        except (ValueError, FileNotFoundError, RuntimeError) as e:
            p.error(str(e))
        return
    if a.cmd == "unmix":
        from . import unmix
        pts = {"quartz": tuple(a.quartz), "minerals": tuple(a.minerals), "shadow": tuple(a.shadow)}
        try:
            unmix.run(a.raster, pts, a.crs, a.out, a.radius, a.max_shadow)
        except (ValueError, FileNotFoundError) as e:
            p.error(str(e))
        return
    if a.cmd == "shadows":
        from datetime import datetime, timedelta, timezone
        from . import shadows
        when = None
        if a.photos:
            when, first, last = shadows.photo_time(a.photos, a.utc_offset)
            print(f"Photos taken {first:%H:%M}-{last:%H:%M} UTC; using the median {when:%H:%M} UTC")
        elif a.time:
            t = a.time.replace("Z", "+00:00")
            when = datetime.fromisoformat(t)
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone(timedelta(hours=a.utc_offset)))
        out = a.out or a.ortho.with_name(a.ortho.stem + "_noshadow.tif")
        mask = a.ortho.with_name(a.ortho.stem + "_shadowmask.tif") if a.mask else None
        try:
            shadows.run(a.ortho, a.dsm, out, when, tuple(a.sun) if a.sun else None,
                        a.tolerance, a.search, a.band, mask)
        except (ValueError, FileNotFoundError) as e:
            p.error(str(e))
        return
    if a.cmd == "colormatch":
        from . import colormatch
        out = a.out or a.target.with_name(a.target.stem + "_match.tif")
        try:
            colormatch.run(a.target, a.reference, out, a.method, a.cell)
        except (ValueError, FileNotFoundError) as e:
            p.error(str(e))
        return
    if a.cmd == "orthomatch":
        from . import orthomatch
        out = a.out or a.target.with_name(a.target.stem + "_gain.tif")
        try:
            orthomatch.run(a.target, a.reference, out, a.window)
        except (ValueError, FileNotFoundError) as e:
            p.error(str(e))
        return
    if a.cmd == "orthogain":
        from . import orthogain
        ref = _mosaic_path(p, a.reference) if a.reference else None
        try:
            orthogain.run(_ortho_folder(p, a.folder), ref, a.out)
        except (ValueError, FileNotFoundError) as e:
            p.error(str(e))
        return
    if a.cmd == "worldfiles":
        if not a.images.is_dir():
            p.error(f"folder not found: {a.images}")
        from . import worldfiles
        out = a.out or a.images / "vrt"
        n = worldfiles.run(a.images, out, a.crs, a.plan, a.height_offset, a.focal35,
                            a.height, a.heading, a.no_overlap)
        print(f"Wrote {n} .vrt files to {out} (replacing any existing ones). In QGIS: drag them into a group "
              f"(Layer > Add Layer > Add Raster Layer, select all).")
        return
    if not a.images.is_dir():
        p.error(f"folder not found: {a.images}"
                + ("  (in bash, quote Windows paths or use forward slashes)"
                   if "\\" not in str(a.images) and ":" in str(a.images) else ""))
    from .survey import resolve
    sv = resolve(a.images)
    if sv:
        a.images = sv.images
        print(f"Survey {sv.name}: photos {sv.images}")
    out = a.out or _default_out(a.images)

    if a.cmd in ("tag", "pick-checkpoints"):
        _resolve_inputs(p, a, sv)
        from .session import Session
        try:
            s = Session.create(
                a.images, a.gpkg, a.layer, out, name_field=a.name_field, z_field=a.z_field,
                takeoff_alt=a.takeoff_alt, plan=a.plan, target_size=a.target_size,
                search_radius=a.search_radius, refine_radius=a.refine_radius,
                focal35=a.focal35, min_images=a.min_images, checkpoints=a.checkpoint,
                flight_gap=a.flight_gap)
        except (ValueError, FileNotFoundError) as e:
            p.error(str(e))
        if a.cmd == "pick-checkpoints":
            r = _pick_checkpoints(s, a, out)
            if r is not None and not a.no_odm:
                _build_odm(s, a, out, sv, r)
            return
        if not a.no_auto:
            s.auto_pass(a.auto_accept)
        if a.export_only:
            s.save()
            r = s.export()
            print(f"Exported {r['control']} control GCPs, {r['checkpoints']} checkpoints, "
                  f"{r['untagged']} untagged to {out}")
        else:
            from .tag_ui import TagApp
            r = TagApp(s, a.window, show_rejected=a.show_rejected).run()
        if not a.no_odm:
            _build_odm(s, a, out, sv, r)
    else:
        from .view_ui import ViewApp
        ViewApp(a.images, out, a.window).run()


if __name__ == "__main__":
    main()
