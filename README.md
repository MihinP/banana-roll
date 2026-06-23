<p align="center">
  <img src="lrr.png" alt="LRR repeat stack" width="720"/>
</p>

# banana-roll

Python package for quantifying the geometry of LRR and solenoid repeat proteins. It fits a 3D circle and superhelix to the repeat anchor positions, and computes per-repeat chord distance, axial rise, curvature, and β-sheet tilt (θ) following Enkhbayar *et al.* (2003).

---

## Installation

Requires Python ≥ 3.9.

```bash
git clone https://github.com/your-org/banana-roll.git
cd banana-roll

# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python -m venv .venv
source .venv/bin/activate

pip install -e .
```

---

## Quick start

### Step 1 — Inspect the structure

Sheet IDs differ between structures. Run this first to see which sheet IDs correspond to the canonical LRR β-strands:

```bash
banana-roll model.cif --chain A --inspect
```

Look for the two sheets with the most strands — those are your inner β-sheet repeats. Note the sheet IDs (e.g. `S4 S5`).

### Step 2 — Run the analysis

**From CIF sheet records (recommended):**

```bash
banana-roll model.cif --chain A --sheets S4 S5 --no-twist --out-prefix myprotein
```

**From a curated anchor file:**

```bash
banana-roll model.cif --chain A --anchor-file my_anchors.txt --no-twist --out-prefix myprotein
```

Anchor file format — three lines of residue numbers (comments with `#` allowed):

```
59 83 106 130
57 81 105 129
61 85 107 131
```

Line 1 = pos4 (strand midpoint Cα), line 2 = pos3, line 3 = pos5.

**From explicit residue numbers:**

```bash
banana-roll model.cif --chain A \
  --anchors 59 83 106 130 \
  --pos3    57 81 105 129 \
  --pos5    61 85 107 131 \
  --no-twist --out-prefix myprotein
```

Use `--no-twist` for publication runs — it reports β-sheet tilt (θ) only, which is the primary metric from the paper.

---

## Output

With `--out-prefix myprotein` the following plots are written:

| File | Contents |
|------|----------|
| `myprotein_3d.png` | Anchor path with fitted circle and superhelix |
| `myprotein_arc_2d.png` | Arc viewed along the circle normal |
| `myprotein_ca_trace.png` | Anchor path coloured by curvature |
| `myprotein_per_repeat.png` | Per-repeat φ, chord/rise, curvature, tilt |
| `myprotein_bvectors_3d.png` | β-strand direction vectors |

To export per-repeat values for your own plots, add `--export-csv`:

```bash
banana-roll model.cif --chain A --sheets S4 S5 --no-twist \
  --export-csv myprotein.csv --no-plot
```

The CSV contains one row per repeat with columns: `repeat`, `resnum`, `pc1`, `pc2`, `curvature_deg`, `axial_rise_A`, `chord_A`, and (when available) `tilt_theta_deg`, `twist_tau_simple_deg`.

---

## ChimeraX visualisation

To write a BILD file with β-strand direction vectors coloured by tilt angle:

```bash
banana-roll-bild model.cif --chain A --sheets S4 S5 --out vectors.bild
```

Then in ChimeraX:

```
open vectors.bild
```

---

## Command reference

```
banana-roll MODEL.cif [--chain A] [--inspect]

Anchors (choose one):
  --sheets S4 S5          extract from mmCIF beta-strand records
  --anchor-file PATH      three-line file (pos4, pos3, pos5 lists)
  --anchors N [N ...]     explicit pos4 residue numbers
  --pos3    N [N ...]     pos3 residue numbers (used with --anchors)
  --pos5    N [N ...]     pos5 residue numbers (used with --anchors)

Analysis:
  --no-twist              skip twist (τ); report tilt (θ) only

Output:
  --out-prefix PREFIX     plot filename prefix (default: solenoid)
  --no-plot               skip figures
  --export-csv PATH       write per-repeat CSV
```

---

## Citation

1. Citation information will be available upon publication.
2. **Enkhbayar P, *et al.* (2003)** Structural principles of leucine-rich repeat (LRR) proteins. *Proteins* **54**, 394–403. <https://doi.org/10.1002/prot.10605>

---

## License

MIT — see [LICENSE](LICENSE).
