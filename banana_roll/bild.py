"""
write_bild.py
=============
Write a ChimeraX BILD file visualising the LRR beta-sheet geometry:

  - Beta-sheet direction vectors b_i as arrows (pos3 -> pos5, coloured by
    tilt angle theta_i if available, otherwise a single colour)
  - Pos-4 Ca anchor spheres (one per repeat)
  - Fitted circle arc (from the 3D circle fit centre + radius)
  - Optional: superhelix axis line

BILD format reference:
  https://www.cgl.ucsf.edu/chimera/docs/UsersGuide/bild.html
  (ChimeraX reads the same format via: open file.bild)

Usage
-----
    banana-roll-bild model.cif --chain A --sheets S4 S5 --out vectors.bild

    banana-roll-bild model.cif --chain A --anchor-file my_anchors.txt --out vectors.bild

Then in ChimeraX:
    open vectors.bild

Requirements
------------
    pip install gemmi numpy scipy matplotlib
    (same dependencies as banana-roll / pip install banana-roll)
"""

import argparse
import sys
import numpy as np

from banana_roll.analysis import (
    load_structure,
    _build_ca_map,
    extract_anchors_from_sheets,
    anchors_from_resnums,
    read_anchor_file,
    compute_bsheet_vectors,
    fit_circle_3d,
    compute_tilt,
)


# ---------------------------------------------------------------------------
# Colour utilities
# ---------------------------------------------------------------------------

def _theta_to_rgb(theta_deg: float) -> tuple:
    """
    Map tilt angle theta (-180 to +180 deg) to an RGB colour.
    Uses a blue-white-red diverging scheme centred at 0.
    Returns (r, g, b) floats in [0, 1].
    """
    t = np.clip(theta_deg / 180.0, -1.0, 1.0)   # normalise to [-1, 1]
    if t < 0:
        # negative: blue -> white
        r = 1.0 + t
        g = 1.0 + t
        b = 1.0
    else:
        # positive: white -> red
        r = 1.0
        g = 1.0 - t
        b = 1.0 - t
    return (float(np.clip(r, 0, 1)),
            float(np.clip(g, 0, 1)),
            float(np.clip(b, 0, 1)))


def _repeat_index_to_rgb(i: int, N: int) -> tuple:
    """
    Colour arrows by repeat index using a rainbow (N-colour) scheme.
    i=0 -> blue, i=N-1 -> red.
    """
    t   = i / max(N - 1, 1)
    # simple HSV hue sweep 240 -> 0 (blue to red)
    hue = (1.0 - t) * 240.0 / 360.0
    import colorsys
    r, g, b = colorsys.hsv_to_rgb(hue, 1.0, 1.0)
    return float(r), float(g), float(b)


# ---------------------------------------------------------------------------
# BILD primitives
# ---------------------------------------------------------------------------

def bild_color(r: float, g: float, b: float) -> str:
    return f".color {r:.3f} {g:.3f} {b:.3f}\n"


def bild_sphere(x: float, y: float, z: float, radius: float) -> str:
    return f".sphere {x:.3f} {y:.3f} {z:.3f} {radius:.3f}\n"


def bild_arrow(x1, y1, z1, x2, y2, z2,
               r1: float = 0.15, r2: float = 0.35,
               frac: float = 0.75) -> str:
    """
    Draw a cylinder+cone arrow from (x1,y1,z1) to (x2,y2,z2).
    r1 = cylinder radius, r2 = cone base radius, frac = fraction that is cylinder.
    """
    return (f".arrow {x1:.3f} {y1:.3f} {z1:.3f} "
            f"{x2:.3f} {y2:.3f} {z2:.3f} "
            f"{r1:.3f} {r2:.3f} {frac:.3f}\n")


def bild_cylinder(x1, y1, z1, x2, y2, z2, radius: float = 0.10) -> str:
    return (f".cylinder {x1:.3f} {y1:.3f} {z1:.3f} "
            f"{x2:.3f} {y2:.3f} {z2:.3f} {radius:.3f}\n")


def bild_comment(text: str) -> str:
    return f"# {text}\n"


# ---------------------------------------------------------------------------
# Arc drawing helper
# ---------------------------------------------------------------------------

def _arc_points(circle: dict, n_pts: int = 120) -> np.ndarray:
    """Return (n_pts, 3) points along the fitted arc."""
    c  = circle["centre"]
    R  = circle["radius_A"]
    e1 = circle["e1"]
    e2 = circle["e2"]
    a0, a1 = circle["angles_rad"][0], circle["angles_rad"][-1]
    t  = np.linspace(a0, a1, n_pts)
    return c + R * (np.outer(np.cos(t), e1) + np.outer(np.sin(t), e2))


# ---------------------------------------------------------------------------
# Main BILD writer
# ---------------------------------------------------------------------------

def write_bild(pos4_pts: np.ndarray,
               pos3_pts: np.ndarray,
               pos5_pts: np.ndarray,
               circle: dict,
               tilt: dict,
               out_path: str,
               scale: float = 1.0,
               colour_by: str = "theta",
               arrow_r1: float = 0.15,
               arrow_r2: float = 0.35,
               anchor_radius: float = 0.40,
               arc_radius: float = 0.12,
               arc_color: tuple = (0.2, 0.2, 0.2),
               anchor_color: tuple = (0.9, 0.7, 0.1)) -> None:
    """
    Write the BILD file.

    Parameters
    ----------
    pos4_pts      : (N, 3) Ca positions at position 4 (anchor spheres)
    pos3_pts      : (N, 3) strand start positions (arrow tails)
    pos5_pts      : (N, 3) strand end positions   (arrow heads)
    circle        : output dict from fit_circle_3d()
    tilt          : output dict from compute_tilt(), or None
    out_path      : output filename (.bild)
    scale         : scale factor for arrow length (1.0 = actual pos3->pos5)
    colour_by     : "theta"  -- colour by tilt angle (diverging blue-white-red)
                    "index"  -- colour by repeat index (rainbow)
                    "single" -- all arrows one colour (steelblue)
    arrow_r1      : cylinder radius of arrow shaft (Angstroms)
    arrow_r2      : cone base radius of arrow head (Angstroms)
    anchor_radius : radius of pos-4 anchor spheres (Angstroms)
    arc_radius    : radius of the circle-arc tube (Angstroms)
    """
    N = len(pos4_pts)
    has_tilt = tilt is not None

    lines = []

    # ---- Header comment ----
    lines.append(bild_comment("LRR beta-sheet direction vectors"))
    lines.append(bild_comment(
        f"Generated by write_bild.py  |  {N} repeats  |  colour_by={colour_by}"))
    lines.append(bild_comment(
        f"Circle fit: R={circle['radius_A']:.2f} A  "
        f"phi={circle['phi_deg']:.1f} deg  "
        f"D={circle['D_A']:.3f} A"))
    lines.append("\n")

    # ---- Section 1: Fitted circle arc ----
    lines.append(bild_comment("--- Fitted circle arc ---"))
    arc_pts = _arc_points(circle, n_pts=120)
    lines.append(bild_color(*arc_color))
    for i in range(len(arc_pts) - 1):
        p1, p2 = arc_pts[i], arc_pts[i+1]
        lines.append(bild_cylinder(p1[0], p1[1], p1[2],
                                   p2[0], p2[1], p2[2],
                                   radius=arc_radius))
    # Circle centre marker
    lines.append(bild_comment("Circle centre"))
    lines.append(bild_color(0.1, 0.1, 0.1))
    c = circle["centre"]
    lines.append(bild_sphere(c[0], c[1], c[2], 0.6))
    lines.append("\n")

    # ---- Section 2: Pos-4 anchor spheres ----
    lines.append(bild_comment("--- Pos-4 Ca anchor spheres ---"))
    lines.append(bild_color(*anchor_color))
    for i, pt in enumerate(pos4_pts):
        lines.append(bild_sphere(pt[0], pt[1], pt[2], anchor_radius))
    lines.append("\n")

    # ---- Section 3: Beta-sheet direction vector arrows ----
    lines.append(bild_comment("--- Beta-sheet direction vectors b_i ---"))
    lines.append(bild_comment("Arrow: tail = Ca(pos3), head = Ca(pos5), scaled by scale factor"))
    if colour_by == "theta" and has_tilt:
        lines.append(bild_comment(
            "Colour: blue = negative theta, white = 0, red = positive theta"))
    elif colour_by == "index":
        lines.append(bild_comment("Colour: blue (repeat 1) -> red (last repeat)"))

    for i in range(N):
        # Vector from pos3 to pos5, scaled about pos4
        tail = pos3_pts[i]
        head = pos5_pts[i]

        if scale != 1.0:
            # Scale the vector about the pos4 midpoint
            mid  = pos4_pts[i]
            bv   = head - tail
            tail = mid - (bv * scale / 2.0)
            head = mid + (bv * scale / 2.0)

        # Pick colour
        if colour_by == "theta" and has_tilt:
            r, g, b = _theta_to_rgb(tilt["tilt_deg"][i])
        elif colour_by == "index":
            r, g, b = _repeat_index_to_rgb(i, N)
        else:
            r, g, b = 0.27, 0.51, 0.71   # steelblue

        lines.append(bild_comment(f"repeat {i+1}"))
        lines.append(bild_color(r, g, b))
        lines.append(bild_arrow(tail[0], tail[1], tail[2],
                                head[0], head[1], head[2],
                                r1=arrow_r1, r2=arrow_r2))

    # ---- Section 4: Pos3-pos4-pos5 connector lines (optional thin lines) ----
    lines.append("\n")
    lines.append(bild_comment("--- Pos3-pos5 strand extent lines ---"))
    lines.append(bild_color(0.6, 0.6, 0.6))
    for i in range(N):
        p3, p5 = pos3_pts[i], pos5_pts[i]
        lines.append(bild_cylinder(p3[0], p3[1], p3[2],
                                   p5[0], p5[1], p5[2],
                                   radius=0.05))

    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(lines)

    print(f"Written: {out_path}  ({N} vectors,  colour_by={colour_by})")
    print(f"  Open in ChimeraX: open {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Write ChimeraX BILD file of LRR beta-sheet vectors",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    p.add_argument("cif",  help="mmCIF or PDB input file")
    p.add_argument("--chain",   default="A", help="Chain ID (default: A)")

    src = p.add_argument_group("Anchor source (choose one)")
    src.add_argument("--sheets",  nargs="+", default=None,
                     help="CIF sheet IDs, e.g. S8 S9")
    src.add_argument("--anchor-file", metavar="PATH", default=None,
                     help="Three-line anchor file (pos4, pos3, pos5 lists)")
    src.add_argument("--anchors", nargs="+", type=int, default=None,
                     help="Pos-4 Ca residue numbers (one per repeat)")
    src.add_argument("--pos3",    nargs="+", type=int, default=None,
                     help="Pos-3 residue numbers (strand start)")
    src.add_argument("--pos5",    nargs="+", type=int, default=None,
                     help="Pos-5 residue numbers (strand end)")

    vis = p.add_argument_group("Visual options")
    vis.add_argument("--colour-by", default="theta",
                     choices=["theta", "index", "single"],
                     help="Arrow colour scheme: theta (tilt angle, default), "
                          "index (rainbow by repeat), single (steelblue)")
    vis.add_argument("--scale", type=float, default=1.0,
                     help="Scale factor for arrow length about pos4 midpoint "
                          "(default 1.0 = actual pos3->pos5 distance; "
                          "2.0 = double length for visibility)")
    vis.add_argument("--arrow-r1", type=float, default=0.15,
                     help="Arrow shaft radius in Angstroms (default 0.15)")
    vis.add_argument("--arrow-r2", type=float, default=0.35,
                     help="Arrow head radius in Angstroms (default 0.35)")
    vis.add_argument("--anchor-radius", type=float, default=0.40,
                     help="Pos-4 sphere radius in Angstroms (default 0.40)")
    vis.add_argument("--arc-radius", type=float, default=0.12,
                     help="Circle arc tube radius in Angstroms (default 0.12)")

    p.add_argument("--out", default="lrr_vectors.bild",
                   help="Output BILD filename (default: lrr_vectors.bild)")
    return p.parse_args()


def main():
    args = parse_args()

    print(f"\nLoading: {args.cif}  chain={args.chain}")
    st     = load_structure(args.cif)
    ca_map = _build_ca_map(st, args.chain)
    print(f"  {len(ca_map)} Ca atoms loaded")

    pos3_pts = pos5_pts = None

    if args.anchor_file is not None:
        if args.anchors is not None or args.sheets is not None:
            sys.exit("ERROR: use only one of --anchor-file, --anchors, or --sheets.")
        args.anchors, args.pos3, args.pos5 = read_anchor_file(args.anchor_file)
        print(f"  Loaded anchors from {args.anchor_file}")

    if args.sheets is not None:
        print(f"  Extracting anchors from sheets: {args.sheets}")
        pos4_pts, pos3_pts, pos5_pts, _ = \
            extract_anchors_from_sheets(args.cif, args.chain, args.sheets)
        print(f"  {len(pos4_pts)} repeats")

    elif args.anchors is not None:
        print(f"  Using {len(args.anchors)} manually supplied anchors")
        pos4_pts, pos3_pts, pos5_pts = anchors_from_resnums(
            ca_map, args.anchors, args.pos3, args.pos5)
        if not (args.pos3 and args.pos5):
            sys.exit("ERROR: --pos3 and --pos5 are required for vector output. "
                     "Without them there are no arrows to draw.")

    else:
        sys.exit("ERROR: supply --sheets or --anchors + --pos3 + --pos5.")

    N = len(pos4_pts)
    if N < 2:
        sys.exit("ERROR: Need at least 2 repeats.")

    # Fit circle for the arc overlay
    print(f"Fitting 3D circle to {N} reference atoms...")
    circle = fit_circle_3d(pos4_pts)
    print(f"  R={circle['radius_A']:.2f} A  phi={circle['phi_deg']:.1f} deg  "
          f"D={circle['D_A']:.3f} A")

    # Tilt angles for colouring
    tilt = None
    if pos3_pts is not None and pos5_pts is not None:
        bvecs = compute_bsheet_vectors(pos3_pts, pos5_pts)
        tilt  = compute_tilt(pos4_pts, bvecs, circle)
        print(f"  mean tilt {tilt['mean_deg']:.2f} deg, "
              f"theta_t {tilt['theta_t_deg']:.1f} deg/turn")

    if args.colour_by == "theta" and tilt is None:
        print("  WARNING: --colour-by theta requires pos3/pos5; "
              "falling back to index colouring.")
        args.colour_by = "index"

    write_bild(pos4_pts, pos3_pts, pos5_pts, circle, tilt,
               out_path=args.out,
               scale=args.scale,
               colour_by=args.colour_by,
               arrow_r1=args.arrow_r1,
               arrow_r2=args.arrow_r2,
               anchor_radius=args.anchor_radius,
               arc_radius=args.arc_radius)


if __name__ == "__main__":
    main()