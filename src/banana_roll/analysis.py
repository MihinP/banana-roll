"""
banana-roll (banana_roll.analysis)
==================================
Quantitative geometric analysis of solenoid repeat proteins — combining
the paper's validated methods with robust practical extensions.

PRIMARY REFERENCE
-----------------
Enkhbayar P, Kamiya M, Osaki M, Matsumoto T, Matsushima N.
"Structural principles of leucine-rich repeat (LRR) proteins."
Proteins 2003;54:394-403.  doi:10.1002/prot.10605

WHAT THIS SCRIPT COMPUTES
--------------------------
Two complementary arc/axis models are always run in parallel:

  MODEL A — 3D Circle Fit  (Enkhbayar et al. 2003, exact implementation)
    Fits the reference Cα atoms to a planar arc, which is the correct
    model for LRR domains (nearly zero axial rise per repeat).
    Outputs: R, phi, phi_bar = phi/(N-1), N_t = 360/phi_bar,
             D = 2R sin(phi_bar/2)  [conserved ~4.5-5.1 A across all LRRs]

  MODEL B — 3D Superhelix Fit  (multi-start L-BFGS-B)
    Fits a parametric helix (radius + pitch). Equivalent to Model A when
    pitch -> 0. Useful for non-LRR solenoids (ARM, HEAT, TPR) and for
    quantifying any residual axial rise in LRR caps.
    Outputs: superhelix radius, pitch, rise/repeat, total arc.

STRAND VECTOR ANALYSIS  (Enkhbayar 2003 Method 2)
    beta-sheet direction vector: b_i = Ca(pos5_i) - Ca(pos3_i)
    theta : beta-sheet tilt — angle of b_i relative to the circle plane
            (paper eq. 4-5, Fig. 2c).  Primary metric for publication use.
    tau   : optional beta-sheet twist between adjacent repeats (--no-twist to
            skip).  tau_simple (paper Fig. 2b) and tau_ptrans (corrected).

LOCAL GEOMETRY  (per-repeat, from anchor positions)
    chord distance, axial rise (projected onto superhelix axis),
    curvature (turning angle between successive steps).

ANCHOR SELECTION  (three modes, auto-fallback)
    1. --sheets S4 S5    : extract from CIF beta-strand records (recommended).
    2. --anchors 38 62 … : explicit pos-4 residue numbers; use --pos3/--pos5
                           to additionally supply strand endpoints for
                           twist/tilt analysis.
    3. (no flag)         : auto-detect repeat length from Cα distance matrix
                           autocorrelation, then tile the chain.

USAGE
-----
    # Step 1 — inspect secondary structure to find the right sheet IDs:
    banana-roll model.cif --chain A --inspect

    # Step 2a — recommended: extract anchors from beta-sheet records:
    banana-roll model.cif --chain A --sheets S4 S5

    # Step 2b — explicit residue numbers (full twist/tilt needs pos3 + pos5):
    banana-roll model.cif --chain A \\
        --anchors 38 62 85 109 133 157 \\
        --pos3    37 61 84 108 132 156 \\
        --pos5    39 63 86 110 134 158

    # Step 2c — auto-detect everything from the chain alone:
    banana-roll model.cif --chain A

    # Curated anchors from a three-line file (pos4, pos3, pos5):
    banana-roll model.cif --chain A --anchor-file my_anchors.txt \\
        --no-twist --export-csv plot_data.csv --out-prefix my_lrr

    # Additional options:
    banana-roll model.cif --chain A --sheets S8 S9 \\
        --repeat-length 23 --n-starts 20 --dump --no-twist --out-prefix my_lrr

REQUIREMENTS
------------
    pip install gemmi numpy scipy matplotlib

VERSION: 0.1.0
"""

__version__ = "0.1.0"

import argparse
import sys
import numpy as np
import gemmi
from scipy.optimize import minimize
from scipy.signal import find_peaks
import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

if not sys.stdout.isatty():
    matplotlib.use("Agg")

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


# ===========================================================================
# SECTION 1 — Structure loading
# ===========================================================================

def load_structure(path: str) -> gemmi.Structure:
    try:
        return gemmi.read_structure(path)
    except FileNotFoundError:
        sys.exit(f"ERROR: File not found: {path}")
    except OSError as exc:
        sys.exit(f"ERROR: Could not read structure file {path}: {exc}")


def _build_ca_map(structure: gemmi.Structure, chain_id: str) -> dict:
    """Return {resnum: np.array([x,y,z])} for every Cα in the chain."""
    ca_map = {}
    for res in structure[0][chain_id]:
        for atom in res:
            if atom.name == "CA":
                ca_map[res.seqid.num] = np.array(
                    [atom.pos.x, atom.pos.y, atom.pos.z])
                break
    if not ca_map:
        sys.exit(f"ERROR: No Cα atoms found in chain '{chain_id}'.")
    return ca_map


def _get_all_ca(structure: gemmi.Structure, chain_id: str):
    """Return (positions array, resnum list) for all Cα — used by auto-detect."""
    positions, resnums = [], []
    for res in structure[0][chain_id]:
        for atom in res:
            if atom.name == "CA":
                positions.append([atom.pos.x, atom.pos.y, atom.pos.z])
                resnums.append(res.seqid.num)
                break
    return np.array(positions), resnums


def _nearest_ca(ca_map: dict, resnum: int, radius: int = 3):
    """Return (pos, actual_resnum) of the nearest Cα to resnum, within radius."""
    for delta in range(radius + 1):
        for sign in (0, 1, -1):
            r = resnum + sign * delta
            if r in ca_map:
                return ca_map[r], r
    return None, None


# ===========================================================================
# SECTION 2 — Secondary structure inspection
# ===========================================================================

def inspect_secondary_structure(cif_path: str, chain_id: str) -> None:
    """
    Print all beta-strand and helix records for a chain, grouped by sheet.
    The 'mid(pos4)' column shows the midpoint residue of each strand —
    this is Cα at position 4 of the LRR conserved segment, i.e. the
    reference atom used by Enkhbayar 2003 for the 3D circle fit.
    Run this first to identify which sheet IDs contain the canonical LRRs.
    """
    doc   = gemmi.cif.read(cif_path)
    block = doc.sole_block()

    print(f"\n=== Beta-strands (_struct_sheet_range) for chain {chain_id} ===")
    try:
        sr   = block.find("_struct_sheet_range.",
                          ["sheet_id", "id",
                           "beg_auth_asym_id", "beg_auth_seq_id",
                           "end_auth_asym_id", "end_auth_seq_id"])
        rows = [r for r in sr if str(r[2]) == chain_id]
        if not rows:
            print("  (none found)")
        else:
            print(f"  {'sheet':>6}  {'strand':>6}  {'start':>6}  "
                  f"{'end':>6}  {'mid(pos4)':>10}")
            for row in rows:
                s, e = int(row[3]), int(row[5])
                print(f"  {row[0]:>6}  {row[1]:>6}  {s:>6}  "
                      f"{e:>6}  {(s+e)//2:>10}")
    except Exception as exc:
        print(f"  Error reading _struct_sheet_range: {exc}")

    print(f"\n=== Helices (_struct_conf) for chain {chain_id} ===")
    try:
        sc   = block.find("_struct_conf.",
                          ["conf_type_id", "id",
                           "beg_auth_asym_id", "beg_auth_seq_id",
                           "end_auth_asym_id", "end_auth_seq_id"])
        rows = [r for r in sc if str(r[2]) == chain_id]
        if not rows:
            print("  (none found)")
        else:
            print(f"  {'type':>8}  {'id':>8}  {'start':>6}  {'end':>6}")
            for row in rows:
                print(f"  {row[0]:>8}  {row[1]:>8}  {row[3]:>6}  {row[5]:>6}")
    except Exception as exc:
        print(f"  Error reading _struct_conf: {exc}")

    print(f"\n=== Sheet summary (chain {chain_id}) ===")
    try:
        sr      = block.find("_struct_sheet_range.",
                             ["sheet_id", "id",
                              "beg_auth_asym_id", "beg_auth_seq_id",
                              "end_auth_asym_id", "end_auth_seq_id"])
        by_sheet = {}
        for row in sr:
            if str(row[2]) != chain_id:
                continue
            sid = str(row[0])
            s, e = int(row[3]), int(row[5])
            by_sheet.setdefault(sid, []).append((s, e, (s + e) // 2))
        for sid in sorted(by_sheet):
            mids = [x[2] for x in by_sheet[sid]]
            print(f"  Sheet {sid}: {len(by_sheet[sid])} strands  "
                  f"pos-4 midpoints: {mids}")
        top2 = sorted(by_sheet, key=lambda s: len(by_sheet[s]),
                      reverse=True)[:2]
        print(f"\n  Tip: pass canonical parallel-sheet IDs to --sheets, e.g.:")
        print(f"    banana-roll {cif_path} "
              f"--chain {chain_id} --sheets {' '.join(top2)}")
    except Exception as exc:
        print(f"  Error: {exc}")
    print()


# ===========================================================================
# SECTION 3 — Anchor extraction
# ===========================================================================

def extract_anchors_from_sheets(
        cif_path: str, chain_id: str,
        sheet_ids: list = None,
) -> tuple:
    """
    Extract pos3, pos4, pos5 Cα positions for each beta-strand from CIF records.

    Per Enkhbayar 2003:
      pos4 (strand midpoint)  — Cα at position 4 of the conserved segment,
                                used as the reference atom for the 3D circle fit.
      pos3 (strand start)     — Cα at position 3 (first residue of beta-strand).
      pos5 (strand end)       — Cα at position 5 (last residue of beta-strand).
      b_i = Ca(pos5) - Ca(pos3) is the beta-sheet direction vector.

    sheet_ids: list of sheet IDs to include (e.g. ['S4','S5']); None = all.

    Returns (pos4_pts, pos3_pts, pos5_pts, strand_info) sorted by residue number.
    """
    doc    = gemmi.cif.read(cif_path)
    block  = doc.sole_block()
    st     = gemmi.read_structure(cif_path)
    ca_map = _build_ca_map(st, chain_id)

    sr = block.find("_struct_sheet_range.",
                    ["sheet_id", "id",
                     "beg_auth_asym_id", "beg_auth_seq_id",
                     "end_auth_asym_id", "end_auth_seq_id"])

    strand_info = []
    for row in sr:
        if str(row[2]) != chain_id:
            continue
        sid = str(row[0])
        if sheet_ids is not None and sid not in sheet_ids:
            continue
        s, e = int(row[3]), int(row[5])
        strand_info.append((sid, str(row[1]), s, e, (s + e) // 2))
    strand_info.sort(key=lambda x: x[4])

    pos3_pts, pos4_pts, pos5_pts, used = [], [], [], []
    for info in strand_info:
        sid, stid, s, e, mid = info
        ca3, _ = _nearest_ca(ca_map, s)
        ca4, _ = _nearest_ca(ca_map, mid)
        ca5, _ = _nearest_ca(ca_map, e)
        if ca3 is None or ca4 is None or ca5 is None:
            print(f"  WARNING: missing Cα near strand {sid}/{stid} "
                  f"(res {s}-{e}), skipping")
            continue
        pos3_pts.append(ca3); pos4_pts.append(ca4); pos5_pts.append(ca5)
        used.append(info)

    if not pos4_pts:
        sys.exit(f"ERROR: No strand anchors found for chain '{chain_id}'.")
    return (np.array(pos4_pts), np.array(pos3_pts),
            np.array(pos5_pts), used)


def anchors_from_resnums(
        ca_map: dict,
        anchor_resnums: list,
        pos3_resnums: list = None,
        pos5_resnums: list = None,
) -> tuple:
    """
    Build anchor arrays from user-supplied residue numbers.
    anchor_resnums = pos4 (circle reference); pos3/pos5 optional for twist/tilt.
    """
    def _get(rlist, label):
        pts = []
        for r in rlist:
            ca, actual = _nearest_ca(ca_map, r)
            if ca is None:
                sys.exit(f"ERROR: No Cα found near residue {r} ({label}).")
            if actual != r:
                print(f"  NOTE: {label} residue {r} -> using nearest Cα at {actual}")
            pts.append(ca)
        return np.array(pts)

    p4 = _get(anchor_resnums, "pos4")
    p3 = _get(pos3_resnums, "pos3") if pos3_resnums else None
    p5 = _get(pos5_resnums, "pos5") if pos5_resnums else None
    return p4, p3, p5


# ===========================================================================
# SECTION 4 — Auto-detection of repeat length and boundaries
# ===========================================================================

def detect_repeat_length(ca_pos: np.ndarray,
                         min_repeat: int = 5, max_repeat: int = 50,
                         plot_prefix: str = None) -> int:
    """
    Detect the dominant repeat length from the Cα inter-residue distance matrix.

    Builds the off-diagonal distance profile d(k) = mean Cα-Cα distance for
    residues k apart, then identifies its dominant period via power spectrum
    and refines with autocorrelation peak-picking.
    (Practical extension — not in Enkhbayar 2003.)
    """
    N     = len(ca_pos)
    max_k = min(max_repeat * 3, N - 1)
    diff  = ca_pos[:, None, :] - ca_pos[None, :, :]
    D_mat = np.sqrt((diff**2).sum(-1))
    diag  = np.array([D_mat[np.arange(N-k), np.arange(k, N)].mean()
                      for k in range(1, max_k + 1)])

    ps    = np.abs(np.fft.rfft(diag - diag.mean()))**2
    freqs = np.fft.rfftfreq(len(diag))
    with np.errstate(divide="ignore", invalid="ignore"):
        period = np.where(freqs > 0, 1.0 / freqs, 0.0)
    valid = (period >= min_repeat) & (period <= max_repeat)

    if not valid.any():
        print("  WARNING: No clear repeat period found. Defaulting to 24.")
        return 24

    ps_v       = ps.copy(); ps_v[~valid] = 0
    rep_est    = int(round(1.0 / freqs[np.argmax(ps_v)]))

    dm    = diag - diag.mean()
    acorr = np.correlate(dm, dm, mode="full")[len(dm)-1:]
    acorr /= acorr[0]
    peaks, props = find_peaks(acorr[1:], height=0.05)
    peaks += 1
    if len(peaks):
        window = (peaks >= rep_est * 0.7) & (peaks <= rep_est * 1.3)
        if window.any():
            rep_est = int(peaks[window][
                np.argmax(props["peak_heights"][window])])

    if plot_prefix:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        im = axes[0].imshow(D_mat, cmap="viridis", aspect="auto")
        axes[0].set_title("Cα distance matrix")
        axes[0].set_xlabel("Residue index"); axes[0].set_ylabel("Residue index")
        plt.colorbar(im, ax=axes[0], label="Distance (A)")
        axes[1].plot(range(1, max_k+1), diag, color="steelblue")
        axes[1].axvline(rep_est, color="tomato", linestyle="--",
                        label=f"Detected = {rep_est} residues")
        for m in range(2, max_k // rep_est + 1):
            axes[1].axvline(m * rep_est, color="tomato", linestyle=":", alpha=0.5)
        axes[1].set_xlabel("Sequence separation (residues)")
        axes[1].set_ylabel("Mean Cα-Cα distance (A)")
        axes[1].set_title("Off-diagonal distance profile")
        axes[1].legend(fontsize=9)
        axes[2].plot(range(len(acorr)), acorr, color="seagreen")
        axes[2].axvline(rep_est, color="tomato", linestyle="--")
        axes[2].set_xlim(0, max_k)
        axes[2].set_xlabel("Lag (residues)")
        axes[2].set_ylabel("Autocorrelation")
        axes[2].set_title(f"Autocorrelation (repeat = {rep_est})")
        plt.tight_layout()
        fname = f"{plot_prefix}_repeat_detection.png"
        plt.savefig(fname, dpi=150); plt.close()
        print(f"  Saved: {fname}")

    return rep_est


def detect_repeat_boundaries(ca_pos: np.ndarray, resnums: list,
                              repeat_length: int) -> tuple:
    """Find the best phase offset for repeat tiling (minimises mean Cα-Cα
    distance between residues exactly repeat_length apart)."""
    N = len(ca_pos)
    best_start, best_score = 0, np.inf
    for phase in range(repeat_length):
        idxs = list(range(phase, N - repeat_length, repeat_length))
        if len(idxs) < 2:
            continue
        dists = np.linalg.norm(
            ca_pos[idxs] - ca_pos[[i + repeat_length for i in idxs]], axis=1)
        score = dists.mean()
        if score < best_score:
            best_score, best_start = score, phase
    n_repeats = (N - best_start) // repeat_length
    return best_start, best_start + n_repeats * repeat_length - 1


def extract_repeat_centroids(ca_pos: np.ndarray, resnums: list,
                              start_idx: int, repeat_length: int) -> tuple:
    """Return centroid of each repeat window and the central residue number."""
    N = len(ca_pos)
    centroids, anchor_resnums = [], []
    idx = start_idx
    while idx + repeat_length <= N:
        centroids.append(ca_pos[idx: idx + repeat_length].mean(axis=0))
        anchor_resnums.append(resnums[idx + repeat_length // 2])
        idx += repeat_length
    return np.array(centroids), anchor_resnums


def autodetect_anchors(structure: gemmi.Structure, chain_id: str,
                       repeat_length: int = None,
                       min_repeat: int = 5, max_repeat: int = 50,
                       plot_prefix: str = None) -> tuple:
    """
    Full auto-detection pipeline: detect repeat length, find best phase,
    extract per-repeat centroids as pos4 proxies.
    Returns (pos4_pts, None, None, anchor_resnums, repeat_length).
    pos3/pos5 are unavailable without strand annotation.
    """
    ca_pos, resnums = _get_all_ca(structure, chain_id)
    print(f"  {len(ca_pos)} Cα atoms (residues {resnums[0]}-{resnums[-1]})")

    if repeat_length is None:
        print("  Auto-detecting repeat length from Cα distance matrix...")
        repeat_length = detect_repeat_length(
            ca_pos, min_repeat, max_repeat, plot_prefix)
        print(f"  Detected repeat length: {repeat_length} residues")
    else:
        print(f"  Using supplied repeat length: {repeat_length} residues")

    start_idx, end_idx = detect_repeat_boundaries(ca_pos, resnums, repeat_length)
    print(f"  Repeat region: residues {resnums[start_idx]}-{resnums[end_idx]}")
    pos4_pts, anchor_resnums = extract_repeat_centroids(
        ca_pos, resnums, start_idx, repeat_length)
    print(f"  Extracted {len(pos4_pts)} repeat centroids")
    return pos4_pts, None, None, anchor_resnums, repeat_length


# ===========================================================================
# SECTION 5 — MODEL A: 3D Circle Fit  (Enkhbayar 2003, exact)
# ===========================================================================

def _least_squares_plane_normal(pts: np.ndarray) -> np.ndarray:
    """
    Unit normal of the least-squares plane through pts.
    Minimises Σ (n · (x_i - centroid))².
    SVD implementation of Shakarji 1998 (ref 29 in the paper).
    """
    _, _, Vt = np.linalg.svd(pts - pts.mean(axis=0))
    return Vt[-1]   # row with smallest singular value


def _algebraic_2d_circle(pts2d: np.ndarray) -> tuple:
    """Initial 2D circle estimate via linear least squares."""
    x, y = pts2d[:, 0], pts2d[:, 1]
    A    = np.column_stack([2*x, 2*y, np.ones_like(x)])
    b    = x**2 + y**2
    res, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = res[0], res[1]
    R = float(np.sqrt(max(res[2] + cx**2 + cy**2, 0.0)))
    return np.array([cx, cy]), R


def fit_circle_3d(pts: np.ndarray) -> dict:
    """
    Fit a 3D circle to the Cα reference positions (Enkhbayar 2003, Method 1).

    Four-step pipeline:
      Step 1 — least-squares plane of the data (SVD).
      Step 2 — project data onto that plane.
      Step 3 — algebraic 2D circle fit (initial estimate).
      Step 4 — full 3D L-BFGS-B minimisation of Σ d_i^2, where
                d_i = sqrt(g_i^2 + (f_i^c - R)^2)  [paper eq. 1-2].
                g_i = n.(x_i - c) is the out-of-plane distance;
                f_i^c is the in-plane distance from centre to x_i.

    Returns dict with R, phi, phi_bar = phi/(N-1), N_t = 360/phi_bar,
    D = 2R sin(phi_bar/2), fit RMSD, and geometry for subsequent analyses.
    """
    N        = len(pts)
    centroid = pts.mean(axis=0)

    # Steps 1-2
    n0       = _least_squares_plane_normal(pts)
    pts_proj = pts - np.outer(np.dot(pts - centroid, n0), n0)

    # Step 3 — build 2D basis and fit
    e1 = pts_proj[0] - centroid
    if np.linalg.norm(e1) < 1e-8:
        e1 = pts_proj[1] - centroid
    e1 /= np.linalg.norm(e1)
    e2    = np.cross(n0, e1)
    pts2d = np.column_stack([(pts_proj - centroid) @ e1,
                             (pts_proj - centroid) @ e2])
    c2d, R0 = _algebraic_2d_circle(pts2d)
    c0_3d   = centroid + c2d[0]*e1 + c2d[1]*e2

    # Step 4 — full 3D minimisation (paper eq. 1-3)
    def objective(x):
        c     = x[0:3]
        n_hat = x[3:6]
        R     = abs(x[6])
        nn    = np.linalg.norm(n_hat)
        if nn < 1e-8:
            return 1e18
        n_hat = n_hat / nn
        g_i   = np.dot(pts - c, n_hat)
        f_i_c = np.linalg.norm(pts - c - np.outer(g_i, n_hat), axis=1)
        return float((g_i**2 + (f_i_c - R)**2).sum())

    res   = minimize(objective, np.concatenate([c0_3d, n0, [R0]]),
                     method="L-BFGS-B",
                     options={"maxiter": 10000, "ftol": 1e-15, "gtol": 1e-10})
    x     = res.x
    c     = x[0:3]
    n_fit = x[3:6] / np.linalg.norm(x[3:6])
    R_fit = abs(x[6])
    rmsd  = float(np.sqrt(res.fun / N))

    # Compute phi — build plane basis for fitted circle, unwrap arc angles
    e1f = pts[0] - c - np.dot(pts[0] - c, n_fit) * n_fit
    if np.linalg.norm(e1f) < 1e-8:
        e1f = pts[1] - c - np.dot(pts[1] - c, n_fit) * n_fit
    e1f /= np.linalg.norm(e1f)
    e2f     = np.cross(n_fit, e1f)
    radials = pts - c - np.outer(np.dot(pts - c, n_fit), n_fit)
    angles  = np.arctan2(radials @ e2f, radials @ e1f)
    angles_uw = np.unwrap(angles)
    phi_deg   = float(np.degrees(abs(angles_uw[-1] - angles_uw[0])))
    phi_bar   = phi_deg / (N - 1)
    N_t       = 360.0 / phi_bar if phi_bar > 1e-6 else np.inf
    D         = 2.0 * R_fit * np.sin(np.radians(phi_bar / 2.0))
    projections = pts - np.outer(np.dot(pts - c, n_fit), n_fit)

    return dict(
        centre      = c,
        normal      = n_fit,
        radius_A    = R_fit,
        phi_deg     = phi_deg,
        phi_bar_deg = phi_bar,
        N_t         = N_t,
        D_A         = D,
        fit_rmsd_A  = rmsd,
        projections = projections,
        e1          = e1f,
        e2          = e2f,
        angles_rad  = angles_uw,
    )


# ===========================================================================
# SECTION 6 — MODEL B: Superhelix Fit  (multi-start L-BFGS-B)
# ===========================================================================

def _helix_point(t, c, u, e, R, pitch):
    """Point on a parametric helix at phase t."""
    u = u / np.linalg.norm(u)
    e = e - np.dot(e, u) * u
    if np.linalg.norm(e) < 1e-8:
        e = np.array([0., 1., 0.]) - np.dot(np.array([0., 1., 0.]), u) * u
    e /= np.linalg.norm(e)
    f = np.cross(u, e)
    return c + pitch * t * u + R * (np.cos(t) * e + np.sin(t) * f)


def fit_superhelix(pts: np.ndarray, n_starts: int = 12,
                   rng_seed: int = 42) -> dict:
    """
    Fit a parametric superhelix to repeat anchor positions using multi-start
    L-BFGS-B optimisation, avoiding local minima that plague nearly-flat
    solenoids.  (Practical extension — not in Enkhbayar 2003.)

    For a planar LRR arc, the fitted pitch will be near zero and the
    superhelix radius will match the circle fit radius closely.

    Returns dict with superhelix radius, pitch, rise/repeat, total arc,
    radius of curvature, axis unit vector, and fit RMSD.
    """
    N   = len(pts)
    rng = np.random.default_rng(rng_seed)
    c0  = pts.mean(axis=0)

    _, _, Vt = np.linalg.svd(pts - c0)
    u_pca    = Vt[0]
    proj     = (pts - c0) @ u_pca
    t0       = proj / (np.ptp(proj) / (2*np.pi) + 1e-9)
    perp     = pts - c0 - np.outer(proj, u_pca)
    R0       = float(np.linalg.norm(perp, axis=1).mean())
    e0       = perp[0]; e0 /= (np.linalg.norm(e0) + 1e-9)
    p0       = np.ptp(proj) / (np.ptp(t0) + 1e-9)

    def _cost(x):
        cx,cy,cz = x[0:3]; ux,uy,uz = x[3:6]; ex,ey,ez = x[6:9]
        R,pitch = x[9], x[10]; ts = x[11:]
        c_v = np.array([cx,cy,cz]); u_v = np.array([ux,uy,uz])
        e_v = np.array([ex,ey,ez])
        r = np.array([pts[i] - _helix_point(ts[i], c_v, u_v, e_v, R, pitch)
                      for i in range(N)]).ravel()
        return float(np.dot(r, r))

    best_res, best_cost = None, np.inf
    for i in range(n_starts):
        if i == 0:
            u_try, R_try, p_try = u_pca.copy(), R0, p0
        else:
            perp_v = np.cross(u_pca, rng.standard_normal(3))
            nn = np.linalg.norm(perp_v)
            if nn < 1e-8:
                continue
            perp_v /= nn
            theta  = rng.uniform(-np.radians(40), np.radians(40))
            u_try  = (u_pca * np.cos(theta)
                      + np.cross(perp_v, u_pca) * np.sin(theta)
                      + perp_v * np.dot(perp_v, u_pca) * (1 - np.cos(theta)))
            u_try /= np.linalg.norm(u_try)
            R_try  = R0 * rng.uniform(0.5, 2.0)
            p_try  = p0 * rng.uniform(0.5, 2.0)

        proj_t = (pts - c0) @ u_try
        t_try  = proj_t / (np.ptp(proj_t) / (2*np.pi) + 1e-9)
        perp_t = pts - c0 - np.outer(proj_t, u_try)
        e_try  = perp_t[0]; e_try /= (np.linalg.norm(e_try) + 1e-9)
        x0     = np.concatenate([c0, u_try, e_try, [R_try, p_try], t_try])

        res = minimize(_cost, x0, method="L-BFGS-B",
                       options={"maxiter": 8000, "ftol": 1e-14, "gtol": 1e-10})
        if res.fun < best_cost:
            best_cost, best_res = res.fun, res

    x        = best_res.x
    R_fit    = abs(x[9])
    pitch    = x[10]
    ts_fit   = x[11:]
    axis_fit = x[3:6] / np.linalg.norm(x[3:6])
    dt       = np.diff(ts_fit)
    rise_rpt = float(abs(pitch) * np.mean(np.abs(dt)))
    twist_rpt = float(np.degrees(np.mean(dt)))
    kappa    = R_fit / (R_fit**2 + pitch**2 + 1e-12)
    roc      = 1.0 / kappa if kappa > 1e-9 else np.inf

    return dict(
        radius_A             = R_fit,
        pitch_A_per_rad      = pitch,
        rise_per_repeat_A    = rise_rpt,
        total_rise_A         = float(abs(pitch) * abs(ts_fit[-1] - ts_fit[0])),
        twist_per_repeat_deg = twist_rpt,
        total_arc_deg        = float(abs(np.degrees(ts_fit[-1] - ts_fit[0]))),
        radius_of_curvature_A= roc,
        fit_rmsd_A           = float(np.sqrt(best_cost / N)),
        axis_unit            = axis_fit,
        fitted_ts            = ts_fit,
        centre               = x[0:3],
    )


# ===========================================================================
# SECTION 7 — Local geometry
# ===========================================================================

def local_geometry(pts: np.ndarray, axis: np.ndarray) -> dict:
    """
    Per-repeat chord distance, axial rise (projected onto superhelix axis),
    and curvature (turning angle between successive step vectors).
    (Practical extension — not in Enkhbayar 2003.)
    """
    axis = axis / np.linalg.norm(axis)
    v    = np.diff(pts, axis=0)
    nv   = v / np.linalg.norm(v, axis=1, keepdims=True)
    axial_rise    = np.abs(v @ axis)
    cos_angles    = np.einsum("ij,ij->i", nv[:-1], nv[1:]).clip(-1, 1)
    curvature_deg = np.degrees(np.arccos(cos_angles))
    chord         = np.linalg.norm(v, axis=1)
    return dict(
        axial_rise_A    = axial_rise,
        axial_rise_mean = float(axial_rise.mean()),
        axial_rise_sd   = float(axial_rise.std()),
        curvature_deg   = curvature_deg,
        curvature_mean  = float(curvature_deg.mean()),
        curvature_sd    = float(curvature_deg.std()),
        chord_A         = chord,
        chord_mean      = float(chord.mean()),
        chord_sd        = float(chord.std()),
    )


# ===========================================================================
# SECTION 8 — Beta-sheet direction vector analysis  (Enkhbayar 2003 Method 2)
# ===========================================================================

def compute_bsheet_vectors(pos3_pts: np.ndarray,
                           pos5_pts: np.ndarray) -> np.ndarray:
    """
    Beta-sheet direction vector b_i = Ca(pos5_i) - Ca(pos3_i).
    (Enkhbayar 2003, Methods: "vector joining the atomic coordinates of
    the alpha-carbon of the residue at two positions, 3 and 5".)
    Returns (N, 3) unnormalised vectors.
    """
    return pos5_pts - pos3_pts


def compute_twist_simple(pos4_pts: np.ndarray,
                         bvecs: np.ndarray) -> dict:
    """
    Beta-sheet twist tau_i — paper's exact definition (Enkhbayar 2003,
    Methods and Fig. 2b):

      tau_i = acute angle between b_i and b_{i+1}.
      Sign: positive (right-handed) when (d_{i,i+1} x b_i) . b_{i+1} > 0,
            where d_{i,i+1} = Ca_pos4(i+1) - Ca_pos4(i).

    This is the value tabulated in Table III of the paper (|tau| = 3-8 deg).
    """
    N = len(pos4_pts)
    twist_deg = []
    for i in range(N - 1):
        bi   = bvecs[i]   / (np.linalg.norm(bvecs[i])   + 1e-12)
        bi1  = bvecs[i+1] / (np.linalg.norm(bvecs[i+1]) + 1e-12)
        d    = pos4_pts[i+1] - pos4_pts[i]
        cos_tau = np.clip(np.dot(bi, bi1), -1.0, 1.0)
        tau_rad = np.arccos(abs(cos_tau))
        sign    = np.sign(np.dot(np.cross(d, bi), bi1))
        twist_deg.append(float((sign if sign != 0 else 1.0) * np.degrees(tau_rad)))

    arr = np.array(twist_deg)
    return dict(twist_deg=arr, mean_deg=float(arr.mean()),
                sd_deg=float(arr.std()), total_deg=float(arr.sum()))


def compute_twist_ptrans(pts: np.ndarray,
                         bvecs: np.ndarray) -> dict:
    """
    Beta-sheet twist with parallel-transport correction.

    For each successive strand pair i -> i+1:
      1. Define local path tangent t_i = normalised(pts_{i+1} - pts_i).
      2. Project each strand vector perpendicular to its local tangent.
      3. Parallel-transport the projected s_i from frame t_i to frame t_{i+1}
         using the minimal Rodrigues rotation mapping t_i -> t_{i+1}.
         This removes the curvature contribution to the apparent rotation.
      4. Twist = signed angle from the transported s_i to s_{i+1},
         measured about t_{i+1}.

    Strand vectors are first oriented consistently (all same hemisphere
    relative to the middle strand) to handle cap strands or CIF records
    stored in the reverse sense.

    This estimator is more informative for strongly curved arcs or
    non-LRR solenoids where the simple acute angle conflates twist with
    curvature.  For LRR (low curvature) results closely match the simple
    definition.
    """
    N = len(pts)
    steps      = np.diff(pts, axis=0)
    step_norms = np.linalg.norm(steps, axis=1, keepdims=True)
    tangents   = steps / np.where(step_norms < 1e-8, 1.0, step_norms)

    # Orient all vectors to the same sense as the middle strand
    ref = bvecs[N // 2].copy()
    oriented = bvecs.copy()
    for i in range(N):
        if np.dot(oriented[i], ref) < 0:
            oriented[i] = -oriented[i]

    def _perp(v, t):
        p = v - np.dot(v, t) * t
        n = np.linalg.norm(p)
        return p / n if n > 1e-8 else None

    def _rodrigues(vec, t1, t2):
        ax    = np.cross(t1, t2)
        sin_a = np.linalg.norm(ax)
        cos_a = np.clip(np.dot(t1, t2), -1.0, 1.0)
        if sin_a < 1e-8:
            return vec
        ax /= sin_a
        return (vec * cos_a + np.cross(ax, vec) * sin_a
                + ax * np.dot(ax, vec) * (1.0 - cos_a))

    twist_deg = []
    for i in range(N - 1):
        t1 = tangents[i]
        t2 = tangents[i+1] if i + 1 < len(tangents) else tangents[i]
        s1 = _perp(oriented[i],     t1)
        s2 = _perp(oriented[i + 1], t2)
        if s1 is None or s2 is None:
            twist_deg.append(0.0); continue
        s1t = _rodrigues(s1, t1, t2)
        s1t = s1t - np.dot(s1t, t2) * t2
        n1  = np.linalg.norm(s1t)
        if n1 < 1e-8:
            twist_deg.append(0.0); continue
        s1t /= n1
        cos_tw = np.clip(np.dot(s1t, s2), -1.0, 1.0)
        sin_tw = np.dot(np.cross(s1t, s2), t2)
        twist_deg.append(float(np.degrees(np.arctan2(sin_tw, cos_tw))))

    arr = np.array(twist_deg)
    return dict(twist_deg=arr, mean_deg=float(arr.mean()),
                sd_deg=float(arr.std()), total_deg=float(arr.sum()))


def compute_tilt(pos4_pts: np.ndarray,
                 bvecs: np.ndarray,
                 circle: dict) -> dict:
    """
    Tilt angle theta_i for each repeat (Enkhbayar 2003, Methods, eq. 4-5,
    Fig. 2c):

      rho_i = unit radial vector from circle centre to Ca(pos4_i) projected
              in the circle plane.
      tau_i = n x rho_i  (tangential unit vector).
      {n, rho_i, tau_i} form an orthonormal frame.

      Decompose b_i:
          b_i^tau = (b_i . tau_i) * tau_i          [tangential component, eq. 5]
          b_i^{n,rho} = b_i - b_i^tau              [in the n-rho plane, eq. 4]

      theta_i = angle between b_i^{n,rho} and n.
      Sign: positive when b_i . rho_i > 0.

    Derived: Delta_theta/Delta_N (linear slope), theta_t per turn
    (slope x repeats per turn from the circle fit).
    """
    c   = circle["centre"]
    n   = circle["normal"]
    N_t = circle["N_t"]
    N   = len(pos4_pts)

    tilt_deg = []
    for i in range(N):
        bi    = bvecs[i] / (np.linalg.norm(bvecs[i]) + 1e-12)
        r_vec = pos4_pts[i] - c
        r_vec = r_vec - np.dot(r_vec, n) * n
        r_norm = np.linalg.norm(r_vec)
        if r_norm < 1e-8:
            tilt_deg.append(0.0); continue
        rho_i = r_vec / r_norm
        tau_i = np.cross(n, rho_i)
        b_tau  = np.dot(bi, tau_i) * tau_i     # eq. 5
        b_nrho = bi - b_tau                     # eq. 4
        bnorm  = np.linalg.norm(b_nrho)
        if bnorm < 1e-8:
            tilt_deg.append(0.0); continue
        b_nrho_hat = b_nrho / bnorm
        cos_theta  = np.clip(np.dot(b_nrho_hat, n), -1.0, 1.0)
        theta_rad  = np.arccos(cos_theta)
        sign       = np.sign(np.dot(bi, rho_i))
        tilt_deg.append(float((sign if sign != 0 else 1.0) * np.degrees(theta_rad)))

    arr   = np.array(tilt_deg)
    slope = float(np.polyfit(np.arange(N, dtype=float), arr, 1)[0])
    theta_t = slope * N_t if np.isfinite(N_t) else np.nan
    return dict(tilt_deg=arr, mean_deg=float(arr.mean()),
                sd_deg=float(arr.std()),
                delta_theta_per_repeat=slope, theta_t_deg=theta_t)


# ===========================================================================
# SECTION 9 — Reporting
# ===========================================================================

def print_report(circle: dict, superhelix: dict, local: dict,
                 twist_simple: dict, twist_ptrans: dict, tilt: dict,
                 N: int, repeat_length: int, anchor_info: str) -> None:
    line = "=" * 66
    print(f"\n{line}")
    print("  LRR / SOLENOID GEOMETRY REPORT")
    print(f"  Implements: Enkhbayar et al. 2003 + extended local geometry")
    print(line)
    print(f"  Repeats analysed (N)      : {N}")
    print(f"  Repeat length             : {repeat_length} residues")
    if anchor_info:
        print(f"  Anchor residues           : {anchor_info}")
    print()

    print("  MODEL A — 3D Circle Fit  (Enkhbayar 2003, Method 1)")
    print(f"    Arc radius R              : {circle['radius_A']:.2f} A")
    print(f"    Total arc angle phi       : {circle['phi_deg']:.1f} deg")
    print(f"    Per-repeat angle phi_bar  : {circle['phi_bar_deg']:.2f} deg")
    print(f"    Repeats per turn N_t      : {circle['N_t']:.1f}")
    print(f"    D = 2R sin(phi_bar/2)     : {circle['D_A']:.3f} A"
          f"   [expect 4.5-5.1 A for LRR]")
    print(f"    Fit RMSD                  : {circle['fit_rmsd_A']:.3f} A")
    print()

    print("  MODEL B — Superhelix Fit  (multi-start L-BFGS-B)")
    print(f"    Superhelix radius         : {superhelix['radius_A']:.2f} A")
    print(f"    Pitch                     : {superhelix['pitch_A_per_rad']:.2f} A/rad")
    print(f"    Rise per repeat           : {superhelix['rise_per_repeat_A']:.2f} A")
    print(f"    Total arc                 : {superhelix['total_arc_deg']:.1f} deg")
    print(f"    Radius of curvature       : {superhelix['radius_of_curvature_A']:.1f} A")
    print(f"    Fit RMSD                  : {superhelix['fit_rmsd_A']:.3f} A")
    print(f"    [For a planar LRR arc: pitch ~ 0, radius ~ Model A radius]")
    print()

    print("  LOCAL GEOMETRY  (per-repeat, axis-projected)")
    print(f"    Chord distance            : {local['chord_mean']:.2f} +/- {local['chord_sd']:.2f} A")
    print(f"    Axial rise / repeat       : {local['axial_rise_mean']:.2f} +/- {local['axial_rise_sd']:.2f} A")
    print(f"    Curvature / repeat        : {local['curvature_mean']:.2f} +/- {local['curvature_sd']:.2f} deg")
    print(f"    Total arc (local)         : {local['curvature_mean'] * len(local['curvature_deg']):.1f} deg")
    print()

    if tilt is not None:
        print("  BETA-SHEET TILT  (Enkhbayar 2003 Method 2b)")
        print(f"    Mean tilt theta           : {tilt['mean_deg']:.2f} +/- {tilt['sd_deg']:.2f} deg")
        print(f"    Delta_theta / Delta_N     : {tilt['delta_theta_per_repeat']:.2f} deg/repeat")
        print(f"    theta_t (tilt per turn)   : {tilt['theta_t_deg']:.1f} deg")
        print()

    if twist_simple is not None:
        hand = "right-handed" if twist_simple["mean_deg"] > 0 else "left-handed"
        print("  BETA-SHEET TWIST  (optional; Enkhbayar 2003 Method 2a)")
        print(f"    tau simple (paper def.)   : {twist_simple['mean_deg']:.2f} "
              f"+/- {twist_simple['sd_deg']:.2f} deg  ({hand})")
        print(f"    tau ptrans (corrected)    : {twist_ptrans['mean_deg']:.2f} "
              f"+/- {twist_ptrans['sd_deg']:.2f} deg")
        print(f"    Total twist (simple)      : {twist_simple['total_deg']:.1f} deg")
        print()

    if tilt is None and twist_simple is None:
        print("  BETA-SHEET TILT/TWIST not computed.")
        print("    Supply --sheets or --pos3/--pos5 for strand vectors.\n")
    print(line + "\n")


# ===========================================================================
# SECTION 10 — Plots
# ===========================================================================

def plot_all(pos4_pts: np.ndarray, circle: dict, superhelix: dict,
             local: dict, twist_simple: dict, twist_ptrans: dict,
             tilt: dict, bvecs: np.ndarray, out_prefix: str) -> None:

    N = len(pos4_pts)

    # ---- 3D trajectory: anchor points + both fitted models ----
    fig = plt.figure(figsize=(9, 7))
    ax  = fig.add_subplot(111, projection="3d")
    ax.plot(pos4_pts[:, 0], pos4_pts[:, 1], pos4_pts[:, 2],
            "o-", color="steelblue", markersize=7, linewidth=1.5,
            label="Cα pos-4 anchors", zorder=3)

    # Circle arc
    c, n_fit = circle["centre"], circle["normal"]
    R_c, e1, e2 = circle["radius_A"], circle["e1"], circle["e2"]
    a0, a1 = circle["angles_rad"][0], circle["angles_rad"][-1]
    t_arc  = np.linspace(a0 - 0.08, a1 + 0.08, 300)
    ax.plot(c[0] + R_c*(np.cos(t_arc)*e1[0] + np.sin(t_arc)*e2[0]),
            c[1] + R_c*(np.cos(t_arc)*e1[1] + np.sin(t_arc)*e2[1]),
            c[2] + R_c*(np.cos(t_arc)*e1[2] + np.sin(t_arc)*e2[2]),
            "--", color="tomato", linewidth=1.5,
            label=f"Circle fit  R={R_c:.1f} A")

    # Superhelix
    sh = superhelix
    c_sh = sh["centre"]; u_sh = sh["axis_unit"]; ts_sh = sh["fitted_ts"]
    R_sh = sh["radius_A"]; p_sh = sh["pitch_A_per_rad"]
    r0   = pos4_pts[0] - c_sh
    r0  -= np.dot(r0, u_sh) * u_sh - p_sh * ts_sh[0] * u_sh
    if np.linalg.norm(r0) < 1e-6:
        r0 = pos4_pts[1] - c_sh; r0 -= np.dot(r0, u_sh) * u_sh
    e_sh = r0 / np.linalg.norm(r0); f_sh = np.cross(u_sh, e_sh)
    tf   = np.linspace(ts_sh.min(), ts_sh.max(), 300)
    ax.plot(c_sh[0] + p_sh*tf*u_sh[0] + R_sh*(np.cos(tf)*e_sh[0]+np.sin(tf)*f_sh[0]),
            c_sh[1] + p_sh*tf*u_sh[1] + R_sh*(np.cos(tf)*e_sh[1]+np.sin(tf)*f_sh[1]),
            c_sh[2] + p_sh*tf*u_sh[2] + R_sh*(np.cos(tf)*e_sh[2]+np.sin(tf)*f_sh[2]),
            ":", color="seagreen", linewidth=1.5,
            label=f"Superhelix  R={R_sh:.1f} A")

    ax.set_xlabel("X (A)"); ax.set_ylabel("Y (A)"); ax.set_zlabel("Z (A)")
    ax.set_title("Repeat anchors with fitted models")
    ax.legend(fontsize=9)
    plt.tight_layout()
    fname = f"{out_prefix}_3d.png"
    plt.savefig(fname, dpi=150); plt.close(); print(f"  Saved: {fname}")

    # ---- 2D arc view (along circle normal) ----
    fig, ax = plt.subplots(figsize=(7, 7))
    proj = circle["projections"]
    x2d  = (proj - c) @ e1; y2d = (proj - c) @ e2
    theta_full = np.linspace(0, 2*np.pi, 360)
    ax.plot(R_c*np.cos(theta_full), R_c*np.sin(theta_full),
            ":", color="lightgray", linewidth=1)
    ax.plot(x2d, y2d, "o-", color="steelblue", markersize=8, linewidth=2)
    for i, (x, y) in enumerate(zip(x2d, y2d)):
        ax.annotate(str(i+1), (x, y), fontsize=8, ha="center", va="bottom",
                    xytext=(0, 7), textcoords="offset points")
    ax.set_aspect("equal")
    ax.set_xlabel("e1 (A)"); ax.set_ylabel("e2 (A)")
    ax.set_title(f"Arc viewed along circle normal\n"
                 f"R={R_c:.2f} A  phi={circle['phi_deg']:.1f} deg  "
                 f"D={circle['D_A']:.3f} A")
    plt.tight_layout()
    fname = f"{out_prefix}_arc_2d.png"
    plt.savefig(fname, dpi=150); plt.close(); print(f"  Saved: {fname}")

    # ---- Curvature-coloured 2D Cα trace (PCA projection) ----
    fig, ax = plt.subplots(figsize=(10, 5))
    _, _, Vt = np.linalg.svd(pos4_pts - pos4_pts.mean(axis=0))
    p1, p2   = Vt[0], Vt[1]
    x2d_pca  = (pos4_pts - pos4_pts.mean(axis=0)) @ p1
    y2d_pca  = (pos4_pts - pos4_pts.mean(axis=0)) @ p2
    curv     = local["curvature_deg"]
    curv_n   = np.concatenate([[curv[0]], curv, [curv[-1]]])
    cmap     = plt.cm.RdYlGn_r
    norm     = plt.Normalize(vmin=curv_n.min(), vmax=max(curv_n.max(), 15))
    for i in range(len(x2d_pca) - 1):
        ax.plot(x2d_pca[i:i+2], y2d_pca[i:i+2],
                color=cmap(norm(curv_n[i])), linewidth=2.5)
    sc = ax.scatter(x2d_pca, y2d_pca, c=curv_n, cmap=cmap, norm=norm,
                    s=60, zorder=3)
    plt.colorbar(sc, ax=ax, label="Curvature (deg)")
    for i in range(len(x2d_pca)):
        ax.annotate(str(i+1), (x2d_pca[i], y2d_pca[i]), fontsize=7,
                    ha="center", va="bottom",
                    xytext=(0, 6), textcoords="offset points")
    ax.set_xlabel("PC1 (A)"); ax.set_ylabel("PC2 (A)")
    ax.set_title("Repeat anchors — coloured by curvature")
    ax.set_aspect("equal"); plt.tight_layout()
    fname = f"{out_prefix}_ca_trace.png"
    plt.savefig(fname, dpi=150); plt.close(); print(f"  Saved: {fname}")

    # ---- Per-repeat bar charts ----
    ang_uw  = circle["angles_rad"]
    per_rep = np.degrees(np.diff(ang_uw))   # length N-1
    has_tv  = twist_simple is not None
    has_tp  = twist_ptrans is not None
    has_tl  = tilt is not None
    n_panels = 3 + has_tv + has_tp + has_tl
    fig, axes = plt.subplots(n_panels, 1,
                             figsize=(9, 3.2 * n_panels), squeeze=False)
    axes = axes.flatten(); panel = 0

    # phi_bar per step
    ax = axes[panel]; panel += 1
    ax.bar(range(1, len(per_rep)+1), per_rep, color="steelblue")
    ax.axhline(circle["phi_bar_deg"], color="k", linestyle="--",
               label=f"phi_bar = {circle['phi_bar_deg']:.2f} deg")
    ax.set_ylabel("Rotation (deg)")
    ax.set_title(f"Per-step arc rotation  "
                 f"(D = {circle['D_A']:.3f} A,  N_t = {circle['N_t']:.1f})")
    ax.legend(fontsize=8)

    # chord + axial rise
    ax = axes[panel]; panel += 1
    n = len(local["axial_rise_A"])
    ax.bar(range(1, n+1), local["chord_A"],
           color="steelblue", alpha=0.3, label="Chord")
    ax.bar(range(1, n+1), local["axial_rise_A"],
           color="steelblue", label="Axial rise")
    ax.axhline(local["axial_rise_mean"], color="k", linestyle="--")
    ax.set_ylabel("Distance (A)")
    ax.set_title(f"Rise per repeat — axial {local['axial_rise_mean']:.2f} A,  "
                 f"chord {local['chord_mean']:.2f} A")
    ax.legend(fontsize=8)

    # curvature
    ax = axes[panel]; panel += 1
    n2 = len(local["curvature_deg"])
    ax.bar(range(1, n2+1), local["curvature_deg"], color="seagreen")
    ax.axhline(local["curvature_mean"], color="k", linestyle="--")
    ax.set_ylabel("Curvature (deg)")
    ax.set_title(f"Curvature between steps — mean {local['curvature_mean']:.2f} deg  "
                 f"(N-2 steps)")

    if has_tv:
        ax = axes[panel]; panel += 1
        ax.bar(range(1, len(twist_simple["twist_deg"])+1),
               twist_simple["twist_deg"], color="orchid", alpha=0.8,
               label="tau simple (paper)")
        ax.axhline(twist_simple["mean_deg"], color="k", linestyle="--")
        ax.axhline(0, color="grey", linewidth=0.8)
        ax.set_ylabel("Twist tau (deg)")
        ax.set_title(f"beta-sheet twist (simple)  "
                     f"mean {twist_simple['mean_deg']:.2f} deg")
        ax.legend(fontsize=8)

    if has_tp:
        ax = axes[panel]; panel += 1
        ax.bar(range(1, len(twist_ptrans["twist_deg"])+1),
               twist_ptrans["twist_deg"], color="tomato", alpha=0.8,
               label="tau ptrans (corrected)")
        ax.axhline(twist_ptrans["mean_deg"], color="k", linestyle="--")
        ax.axhline(0, color="grey", linewidth=0.8)
        ax.set_ylabel("Twist tau (deg)")
        ax.set_title(f"beta-sheet twist (parallel-transport corrected)  "
                     f"mean {twist_ptrans['mean_deg']:.2f} deg")
        ax.legend(fontsize=8)

    if has_tl:
        ax = axes[panel]; panel += 1
        reps     = np.arange(1, N+1)
        ax.bar(reps, tilt["tilt_deg"], color="darkorange",
               alpha=0.7, label="theta_i")
        fit_line = (np.arange(N) * tilt["delta_theta_per_repeat"]
                    + tilt["tilt_deg"][0])
        ax.plot(reps, fit_line, "k--",
                label=f"Slope {tilt['delta_theta_per_repeat']:.2f} deg/repeat")
        ax.axhline(0, color="grey", linewidth=0.8)
        ax.set_ylabel("Tilt theta (deg)")
        ax.set_xlabel("Repeat index")
        ax.set_title(f"beta-sheet tilt angle  "
                     f"(theta_t = {tilt['theta_t_deg']:.1f} deg per solenoid turn)")
        ax.legend(fontsize=8)

    plt.tight_layout()
    fname = f"{out_prefix}_per_repeat.png"
    plt.savefig(fname, dpi=150); plt.close(); print(f"  Saved: {fname}")

    # ---- 3D beta-sheet direction vectors (Fig. 4 of paper) ----
    if bvecs is not None:
        fig = plt.figure(figsize=(8, 7))
        ax  = fig.add_subplot(111, projection="3d")
        scale = 3.0
        for i, (pt, bv) in enumerate(zip(pos4_pts, bvecs)):
            bv_n = bv / (np.linalg.norm(bv) + 1e-12) * scale
            ax.quiver(pt[0], pt[1], pt[2],
                      bv_n[0], bv_n[1], bv_n[2],
                      color="steelblue", linewidth=1.2, arrow_length_ratio=0.35)
            ax.text(pt[0], pt[1], pt[2], str(i+1), fontsize=7)
        ax.plot(pos4_pts[:, 0], pos4_pts[:, 1], pos4_pts[:, 2],
                "o--", color="lightgray", markersize=4, linewidth=0.8)
        ax.set_xlabel("X (A)"); ax.set_ylabel("Y (A)"); ax.set_zlabel("Z (A)")
        ax.set_title("beta-sheet direction vectors b_i  (cf. Fig. 4, Enkhbayar 2003)")
        plt.tight_layout()
        fname = f"{out_prefix}_bvectors_3d.png"
        plt.savefig(fname, dpi=150); plt.close(); print(f"  Saved: {fname}")


# ===========================================================================
# SECTION 11 — TSV dump
# ===========================================================================

def dump_tsv(circle: dict, local: dict, twist_simple: dict,
             twist_ptrans: dict, tilt: dict, N: int) -> None:
    ang_uw  = circle["angles_rad"]
    per_rep = list(np.degrees(np.diff(ang_uw)))   # length N-1

    cols = ["repeat", "phi_step_deg", "chord_A", "axial_rise_A"]
    if len(local["curvature_deg"]) == N - 1:
        cols.append("curvature_deg")
    if twist_simple is not None:
        cols += ["twist_tau_simple_deg", "twist_tau_ptrans_deg"]
    if tilt is not None:
        cols.append("tilt_theta_deg")

    print("\n--- PER-REPEAT VALUES (TSV) ---")
    print("\t".join(cols))

    def fmt(v):
        return f"{v:.3f}" if v is not None else ""

    for i in range(N):
        row = [str(i+1),
               fmt(per_rep[i]) if i < len(per_rep) else "",
               fmt(local["chord_A"][i]) if i < len(local["chord_A"]) else "",
               fmt(local["axial_rise_A"][i]) if i < len(local["axial_rise_A"]) else ""]
        if "curvature_deg" in cols:
            row.append(fmt(local["curvature_deg"][i])
                       if i < len(local["curvature_deg"]) else "")
        if twist_simple is not None:
            row.append(fmt(twist_simple["twist_deg"][i])
                       if i < len(twist_simple["twist_deg"]) else "")
            row.append(fmt(twist_ptrans["twist_deg"][i])
                       if i < len(twist_ptrans["twist_deg"]) else "")
        if tilt is not None:
            row.append(fmt(tilt["tilt_deg"][i]))
        print("\t".join(row))
    print("--- END TSV ---\n")


def curvature_at_anchors(local: dict, N: int) -> np.ndarray:
    """Per-anchor curvature (N values), padded from step-wise values."""
    curv = np.asarray(local["curvature_deg"], dtype=float)
    if len(curv) == N:
        return curv
    if len(curv) == N - 1:
        return curv
    if len(curv) == N - 2:
        return np.concatenate([[curv[0]], curv, [curv[-1]]])
    return np.full(N, np.nan)


def read_anchor_file(path: str) -> tuple[list[int], list[int], list[int]]:
    """
    Read mode-B anchor lists from a text file.

    Format: three whitespace-separated lines (comments with # allowed):
      line 1 — pos4 anchor residue numbers
      line 2 — pos3 residue numbers
      line 3 — pos5 residue numbers
    """
    lines = []
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.split("#", 1)[0].strip()
            if line:
                lines.append(line)
    if len(lines) < 3:
        sys.exit(f"ERROR: Anchor file {path} needs 3 lines: anchors, pos3, pos5.")
    anchors = [int(x) for x in lines[0].split()]
    pos3 = [int(x) for x in lines[1].split()]
    pos5 = [int(x) for x in lines[2].split()]
    if not (len(anchors) == len(pos3) == len(pos5)):
        sys.exit("ERROR: Anchor file lists must have the same length.")
    return anchors, pos3, pos5


def export_plot_csv(
        path: str,
        pos4_pts: np.ndarray,
        anchor_resnums: list,
        local: dict,
        tilt: dict = None,
        twist_simple: dict = None,
) -> None:
    """Write per-repeat CSV for R/plot_geometry.R.

    Column notes:
      chord_A, axial_rise_A — step i -> i+1 (N-1 values; last anchor blank).
      curvature_deg — angle between successive steps (N-2 values; padded at
        first/last anchor for plotting only).
    """
    import csv

    N = len(pos4_pts)
    cent = pos4_pts.mean(axis=0)
    _, _, Vt = np.linalg.svd(pos4_pts - cent)
    x2d = (pos4_pts - cent) @ Vt[0]
    y2d = (pos4_pts - cent) @ Vt[1]
    curv_n = curvature_at_anchors(local, N)

    rows = []
    for i, res in enumerate(anchor_resnums):
        rise = local["axial_rise_A"][i] if i < len(local["axial_rise_A"]) else ""
        chord = local["chord_A"][i] if i < len(local["chord_A"]) else ""
        row = {
            "repeat": i + 1,
            "resnum": int(res),
            "pc1": round(float(x2d[i]), 4),
            "pc2": round(float(y2d[i]), 4),
            "curvature_deg": round(float(curv_n[i]), 3),
            "axial_rise_A": round(float(rise), 4) if rise != "" else "",
            "chord_A": round(float(chord), 4) if chord != "" else "",
        }
        if tilt is not None:
            row["tilt_theta_deg"] = round(float(tilt["tilt_deg"][i]), 3)
        if twist_simple is not None and i < len(twist_simple["twist_deg"]):
            row["twist_tau_simple_deg"] = round(
                float(twist_simple["twist_deg"][i]), 3)
        rows.append(row)

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"  Exported plot data: {path}")


# ===========================================================================
# SECTION 12 — CLI
# ===========================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="LRR/solenoid geometry — Enkhbayar 2003 + extended",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    p.add_argument("cif", help="mmCIF or PDB input file")
    p.add_argument("--version", action="version",
                   version=f"%(prog)s {__version__}")
    p.add_argument("--chain", default="A",
                   help="Chain ID (default: A)")
    p.add_argument("--inspect", action="store_true",
                   help="Print secondary structure records and exit")

    src = p.add_argument_group(
        "Anchor source (choose one; default: auto-detect)")
    src.add_argument(
        "--sheets", nargs="+", default=None,
        help="CIF sheet IDs containing the canonical parallel beta-strands, "
             "e.g. S4 S5.  Extracts pos3/pos4/pos5 automatically.")
    src.add_argument(
        "--anchor-file", metavar="PATH", default=None,
        help="Mode B: file with three lines (anchors, pos3, pos5 residue lists).")
    src.add_argument(
        "--anchors", nargs="+", type=int, default=None,
        help="Explicit Cα residue numbers at position 4 (one per repeat). "
             "Combine with --pos3/--pos5 for tilt (and twist unless --no-twist).")
    src.add_argument(
        "--pos3", nargs="+", type=int, default=None,
        help="Residue numbers of Cα at position 3 (strand start). "
             "Used with --anchors.")
    src.add_argument(
        "--pos5", nargs="+", type=int, default=None,
        help="Residue numbers of Cα at position 5 (strand end). "
             "Used with --anchors.")
    src.add_argument(
        "--repeat-length", type=int, default=None,
        help="Override auto-detected repeat length (residues).")

    fit = p.add_argument_group("Fitting options")
    fit.add_argument(
        "--n-starts", type=int, default=12,
        help="Optimiser random starts for superhelix fit (default: 12).")
    fit.add_argument(
        "--min-repeat", type=int, default=5,
        help="Min repeat length for auto-detection (default: 5).")
    fit.add_argument(
        "--max-repeat", type=int, default=50,
        help="Max repeat length for auto-detection (default: 50).")

    strand = p.add_argument_group("Strand vectors")
    strand.add_argument(
        "--no-twist", action="store_true",
        help="Skip beta-sheet twist (tau); compute tilt only (recommended for "
             "publication LRR analysis).")

    out = p.add_argument_group("Output")
    out.add_argument("--out-prefix", default="solenoid",
                     help="Output file prefix (default: solenoid)")
    out.add_argument("--no-plot", action="store_true",
                     help="Skip all plot generation")
    out.add_argument("--dump", action="store_true",
                     help="Print per-repeat TSV table to stdout")
    out.add_argument("--export-csv", metavar="PATH", default=None,
                     help="Write per-repeat CSV for R/plot_geometry.R")
    return p.parse_args()


def main():
    args = parse_args()

    if args.inspect:
        inspect_secondary_structure(args.cif, args.chain)
        sys.exit(0)

    print(f"\nLoading: {args.cif}  chain={args.chain}")
    st     = load_structure(args.cif)
    ca_map = _build_ca_map(st, args.chain)
    print(f"  {len(ca_map)} Cα atoms loaded")

    # ---- Select anchors ----
    pos3_pts = pos5_pts = None
    strand_info = None
    anchor_resnums = []
    repeat_length = args.repeat_length or 0
    anchor_info   = ""

    if args.anchor_file is not None:
        if args.anchors is not None or args.sheets is not None:
            sys.exit("ERROR: use only one of --anchor-file, --anchors, or --sheets.")
        file_anchors, file_pos3, file_pos5 = read_anchor_file(args.anchor_file)
        args.anchors = file_anchors
        args.pos3 = file_pos3
        args.pos5 = file_pos5
        print(f"  Loaded anchors from {args.anchor_file}")

    if args.sheets is not None:
        print(f"  Extracting anchors from sheets: {args.sheets}")
        pos4_pts, pos3_pts, pos5_pts, strand_info = \
            extract_anchors_from_sheets(args.cif, args.chain, args.sheets)
        anchor_resnums = [si[4] for si in strand_info]
        repeat_length = repeat_length or int(round(
            np.mean(np.diff(anchor_resnums))))
        anchor_info = (f"{strand_info[0][4]} - {strand_info[-1][4]}"
                       f"  (sheets {args.sheets})")
        print(f"  {len(pos4_pts)} repeats, mean inter-anchor spacing "
              f"{repeat_length} residues")

    elif args.anchors is not None:
        resnum_map = {r: i for i, r in enumerate(sorted(ca_map))}
        print(f"  Using {len(args.anchors)} manually supplied pos-4 anchors")
        pos4_pts, pos3_pts, pos5_pts = anchors_from_resnums(
            ca_map, args.anchors, args.pos3, args.pos5)
        anchor_resnums = list(args.anchors)
        repeat_length = repeat_length or int(round(
            np.mean(np.diff(anchor_resnums))))
        anchor_info = f"{anchor_resnums[0]} - {anchor_resnums[-1]}"
        if not (args.pos3 and args.pos5):
            print("  NOTE: --pos3/--pos5 not given; tilt/twist will be skipped.")

    else:
        print("  No anchor source given — auto-detecting repeats...")
        pos4_pts, pos3_pts, pos5_pts, anchor_resnums, repeat_length = \
            autodetect_anchors(
                st, args.chain,
                repeat_length=args.repeat_length,
                min_repeat=args.min_repeat, max_repeat=args.max_repeat,
                plot_prefix=(None if args.no_plot else args.out_prefix))
        anchor_info = "(auto-detected centroids)"

    N = len(pos4_pts)
    if N < 4:
        sys.exit("ERROR: Fewer than 4 repeats — cannot fit geometry reliably.\n"
                 "Check --chain, --sheets, or supply --anchors manually.")

    # ---- Model A: 3D circle fit ----
    print(f"\nFitting 3D circle to {N} reference atoms...")
    circle = fit_circle_3d(pos4_pts)
    print(f"  R={circle['radius_A']:.2f} A  phi={circle['phi_deg']:.1f} deg  "
          f"phi_bar={circle['phi_bar_deg']:.2f} deg  "
          f"D={circle['D_A']:.3f} A  RMSD={circle['fit_rmsd_A']:.3f} A")

    # ---- Model B: superhelix fit ----
    print(f"Fitting superhelix ({args.n_starts} starts)...")
    superhelix = fit_superhelix(pos4_pts, n_starts=args.n_starts)
    print(f"  R={superhelix['radius_A']:.2f} A  "
          f"pitch={superhelix['pitch_A_per_rad']:.2f} A/rad  "
          f"rise/repeat={superhelix['rise_per_repeat_A']:.2f} A  "
          f"RMSD={superhelix['fit_rmsd_A']:.3f} A")

    # ---- Local geometry ----
    print("Computing local geometry...")
    local = local_geometry(pos4_pts, superhelix["axis_unit"])

    # ---- Beta-sheet direction vectors ----
    twist_simple = twist_ptrans = tilt = bvecs = None
    if pos3_pts is not None and pos5_pts is not None:
        print("Computing beta-sheet direction vectors...")
        bvecs = compute_bsheet_vectors(pos3_pts, pos5_pts)

        print("Computing beta-sheet tilt theta...")
        tilt = compute_tilt(pos4_pts, bvecs, circle)
        print(f"  mean tilt: {tilt['mean_deg']:.2f} +/- {tilt['sd_deg']:.2f} deg  "
              f"(slope {tilt['delta_theta_per_repeat']:.2f} deg/repeat, "
              f"theta_t {tilt['theta_t_deg']:.1f} deg/turn)")

        if not args.no_twist:
            print("Computing beta-sheet twist (simple + parallel-transport)...")
            twist_simple = compute_twist_simple(pos4_pts, bvecs)
            twist_ptrans = compute_twist_ptrans(pos4_pts, bvecs)
            hand = "right" if twist_simple["mean_deg"] > 0 else "left"
            print(f"  tau simple: {twist_simple['mean_deg']:.2f} +/- "
                  f"{twist_simple['sd_deg']:.2f} deg  ({hand}-handed)")
            print(f"  tau ptrans: {twist_ptrans['mean_deg']:.2f} +/- "
                  f"{twist_ptrans['sd_deg']:.2f} deg")

    # ---- Report ----
    print_report(circle, superhelix, local, twist_simple, twist_ptrans,
                 tilt, N, repeat_length, anchor_info)

    # ---- TSV dump ----
    if args.dump:
        dump_tsv(circle, local, twist_simple, twist_ptrans, tilt, N)

    if args.export_csv:
        export_plot_csv(
            args.export_csv, pos4_pts, anchor_resnums, local,
            tilt=tilt, twist_simple=twist_simple)

    # ---- Plots ----
    if not args.no_plot:
        print("Generating plots...")
        plot_all(pos4_pts, circle, superhelix, local,
                 twist_simple, twist_ptrans, tilt, bvecs, args.out_prefix)
