"""Explanations for `hmc-gcp help` and `hmc-gcp help <tool>`."""

from __future__ import annotations

import textwrap

# (group title, [tool names]) in the order the tools are used
GROUPS = [
    ("Before ODM: ground control", ["tag", "pick-checkpoints", "view"]),
    ("After ODM: mosaics from the original photos", ["orthorect", "orthogain", "orthomatch"]),
    ("Several surveys on one grid", ["grid", "coreg"]),
    ("Colour and content of orthophotos", ["colormatch", "shadows", "unmix"]),
    ("Previews", ["worldfiles"]),
    ("Help", ["help"]),
]

# tool -> (one line, explanation)
TOOLS = {
    "tag": (
        "find the GCP targets in the photos, confirm them, and prepare the ODM project",
        """
        ODM needs to know where each surveyed ground control point (GCP) appears in the
        photos. tag predicts, from each photo's GPS position, heading and height, which GCPs
        fall inside which photos, looks for the target near the predicted place, and shows
        each photo-GCP pair for you to accept, move or reject.

        The prediction improves as you go: confirmed tags correct the take-off height and
        the position error of each flight, so later pairs start much closer. Pairs with a
        clear detection are accepted automatically (--auto-accept); the rest are yours.

        On exit it writes gcp_list.txt (the format ODM reads), keeps every decision in
        tags.json so that you can stop and continue, and builds the ODM project folder with
        the photos, gcp_list.txt, geo.txt (photo positions with corrected heights) and the
        ODM command to run.

        Give it a survey folder (photos in uav/ortho, plan in uav/mission, GCPs in the
        project's gcp.gpkg, layer '<survey> gcp') or the photo folder, GeoPackage and layer.
        """),
    "pick-checkpoints": (
        "choose GCPs to hold back from ODM, to measure accuracy afterwards",
        """
        A GCP that ODM uses is fitted, so its reported error only says how well the model
        bent to it. A checkpoint is a tagged GCP that ODM does not use: its error afterwards
        is an honest measure of accuracy.

        This tool suggests which control GCPs can be spared: those with close neighbours,
        never the ones at the ends of the survey, and never so many that fewer than
        --min-control remain. It asks yes or no for each, then writes gcp_list.txt again
        without them and lists them in checkpoints.txt.
        """),
    "view": (
        "page through the photos and see the saved tags",
        """
        A viewer for checking the result of tag: every photo with its GCP tags drawn on it.
        It changes nothing.
        """),
    "orthorect": (
        "mosaic the original photos on ODM's surface model, without blending",
        """
        ODM's own orthophoto is blended from textures and loses fine detail. orthorect builds
        the mosaic directly from the photos: for each ground cell it takes the height from
        ODM's DSM, finds the cell in every photo through ODM's solved cameras, and copies the
        pixel from the photo whose camera is most nearly overhead. Pixel values are copied,
        not adjusted, so grains and laminae stay as sharp as in the photo.

        The price is seams where neighbouring photos meet. --feather mixes the two photos
        within a set distance of each seam and leaves everything else untouched.

        Outputs, in <ODM folder>/orthorect: mosaic.tif; source.tif (which photo each pixel
        came from); sources.csv; overlaps.csv (brightness ratios of overlapping photos, for
        orthogain); and with --feather source2.tif and weight2.tif.

        If the survey has been co-registered (coreg wrote shift.json here), the mosaic is
        built on the master grid with the survey's shift applied, so that mosaics of all
        co-registered surveys of a place line up pixel for pixel. --own-grid turns this off.

        On its own grid the mosaic lines up with ODM's orthophoto and DSM. Those are about
        0.04% too large (ODM leaves out the map projection's scale factor: 4 cm per 100 m
        from the middle of the survey). On the master grid this is corrected, so there the
        mosaic fits the surveyed coordinates and differs from ODM's orthophoto by that much.
        """),
    "orthogain": (
        "even out brightness between the photos of an orthorect mosaic",
        """
        Photos of the same sand differ in brightness (changing light, vignetting, exposure).
        orthogain compares every pair of overlapping photos where they see the same ground
        and solves for one gain per photo and colour channel that makes all pairs agree,
        then applies the gains to the mosaic (mosaic_gain.tif). Nothing is blended or
        smoothed: each photo is only multiplied by its own three numbers.

        With --reference the whole result is also scaled to the overall brightness and
        colour of another mosaic, for example another day's.
        """),
    "orthomatch": (
        "give ODM's orthophoto the brightness of a gain-balanced mosaic",
        """
        For when you prefer ODM's seamless orthophoto but want orthogain's even brightness.
        The large-scale brightness (averaged over --window metres) is taken from the
        gain-balanced mosaic and the detail from the orthophoto itself, so no seams are
        carried over.
        """),
    "grid": (
        "define the master grid of a place, once",
        """
        To compare surveys pixel by pixel they must share one raster grid: the same
        coordinate system, pixel size, origin and extent. grid defines it for a place from
        the extent of one survey's DSM plus a margin, and saves it as a small text file.

        The file is named after the place: the survey name without its date and its
        L-number (which only counts the surveys of a day). 2026-11-27-L1-pervalka and
        2026-11-28-L2-pervalka both use <project>/grids/pervalka.json, and coreg finds it
        there by itself. A survey named ...-pervalka2 is another place with its own grid,
        even if it is nearby.

        The grid is in absolute coordinates (default LKS94, EPSG:3346). It holds no image
        and no shift: it is only the lattice that every survey of the place is brought
        onto with coreg. Make it once, from the survey that covers the largest area, and do
        not change it afterwards; a different grid means building every mosaic again.
        """),
    "coreg": (
        "work out how a survey must be shifted to fit the master grid",
        """
        Two ODM runs of the same beach agree near their GCPs and drift apart elsewhere, by
        centimetres to decimetres. coreg measures that drift for one survey and stores it as
        a shift field: for every place on the master grid, how far east and north the same
        ground lies in this survey's own ODM geometry. orthorect then reads the photos
        through that field, so the correction is made while the mosaic is built and no
        finished image is ever warped or resampled twice.

        Where the control comes from (--method):
          gcp      each tagged GCP is traced from its photos through ODM's cameras onto the
                   DSM; the gap between where it lands and its surveyed coordinate is the
                   shift there. Needs nothing but the survey itself, so it works for any
                   day, however much the beach has changed.
          texture  the survey is compared with one that is already on the master grid
                   (--to), tile by tile, on band-pass filtered images: only texture about
                   5 to 50 cm across is kept, so lighting and pixel noise do not count. A
                   tile is used only if its match is clear, clearly better than the second
                   best place, and consistent with the other tiles. Ground that moved or
                   changed between the surveys fails these tests and drops out; what is left
                   is the static ground. --mask limits the tiles to polygons you draw.
          both     GCPs and texture tiles together.
          none     no shift: the survey is taken as it is. For the survey that defines
                   where the master grid's ground is.
        Default: texture when --to is given, otherwise gcp.

        The control points are fitted with a smooth model (--model): one shift; shift with
        rotation and scale; or a smooth surface through many tiles that fades back to the
        overall fit away from them. Points that disagree with the rest are left out.

        Order of work: the first survey with gcp or none, then each other survey either
        against one that is done (texture, for surveys close in time) or by its own GCPs.
        A survey matched to an already corrected one lands on the same grid, so chains
        (day 3 to day 2 to day 1) need nothing special, but errors add up along a chain.

        Outputs, in <ODM folder>/orthorect: shift.tif (east shift, north shift and distance
        to the nearest control point, metres, 2 m cells; open it in QGIS); shift.json (grid,
        method, model, sizes and leftovers); shift_points.csv (every control point, used or
        not); coreg/mosaic.tif (a quick mosaic on the master grid, for checking and as the
        reference for later surveys). Run orthorect afterwards for the full mosaic.
        """),
    "colormatch": (
        "match the colours of one orthophoto to another of the same place",
        """
        Finds one colour transform for the whole scene (a gain and offset per channel, in
        linear light) that makes the target look like the reference, from cells where both
        show the same ground. Robust to parts that changed. --method curves also matches
        contrast with a tone curve per channel.
        """),
    "shadows": (
        "remove cast sun shadows from an orthophoto",
        """
        Computes the sun's direction for the time of the flight, traces it over the DSM to
        find where shadows should fall, and then lets the image decide: around the predicted
        shadows it keeps the pixels that are both darker and bluer than their sunlit
        neighbours, and brightens them to match the sunlit side.
        """),
    "unmix": (
        "split an orthophoto into quartz, heavy-mineral and shadow fractions",
        """
        You give three map points: clean quartz sand, a pure heavy-mineral lamina and quartz
        sand in full shadow. Every pixel's colour is then described as a mixture of those
        three, with fractions between 0 and 1 that add up to 1. Outputs the three fractions
        and the mineral share with shadow taken out.
        """),
    "worldfiles": (
        "place single photos roughly on the map for previews in QGIS",
        """
        Writes a small .vrt file per photo that positions, scales and rotates it from its
        own metadata (GPS, height, heading), good to several metres. Nothing is processed;
        it is for looking at photos in QGIS before or without ODM.
        """),
    "help": (
        "this list, or one tool explained with all its parameters",
        """
        hmc-gcp help          lists the tools in the order they are used.
        hmc-gcp help <tool>   explains what the tool is for and how it works, then lists
                              every parameter.
        """),
}


def overview() -> str:
    lines = ["hmc-gcp tools, in the order they are used:", ""]
    width = max(len(n) for n in TOOLS)
    for title, names in GROUPS:
        lines.append(title)
        for n in names:
            lines.append(f"  {n.ljust(width)}  {TOOLS[n][0]}")
        lines.append("")
    lines.append("hmc-gcp help <tool> explains a tool and all its parameters.")
    return "\n".join(lines)


def tool(name: str, usage: str) -> str:
    one, text = TOOLS[name]
    body = textwrap.dedent(text).strip("\n")
    return f"hmc-gcp {name}: {one}\n\n{body}\n\nParameters\n\n{usage.rstrip()}\n"
