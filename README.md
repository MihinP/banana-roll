<p align="center">
  <img src="lrr.png" alt="LRR repeat stack" width="720"/>
</p>

# banana-roll

*β-strand and arc-based normal-plane analysis of near-planar angles in repeating optimised local LRR geometry.*

Python package for **LRR / solenoid geometry**: circle and superhelix fits to repeat anchors, per-repeat **chord**, **axial rise**, **curvature**, and **β-sheet tilt** (Enkhbayar *et al.*, 2003). Optional β-sheet twist (τ) is available but off by default for publication-style runs (`--no-twist`).

---

## Features

| Output | Description |
|--------|-------------|
| **Circle fit** | Arc radius *R*, total arc φ, in-plane spacing *D* = 2*R* sin(φ̄/2) |
| **Superhelix fit** | Radius, pitch, axial rise/repeat, superhelix axis |
| **Per-repeat** | Chord distance, axial rise, curvature, **β-sheet tilt (θ)** |
| **Optional** | β-sheet twist (τ) unless `--no-twist`; ChimeraX BILD vectors |
| **Plots** | Matplotlib diagnostics; R figures via `--export-csv` |

---

## Installation

**Requirements:** Python ≥ 3.9

```bash
git clone https://github.com/your-org/banana-roll.git
cd banana-roll
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -e .
```

**Optional (R figures):** `ggplot2`, `dplyr`, `readr`  
**Optional (tests):** `pip install -e ".[test]"` then `python -m pytest tests/`

---

## Choosing how to define repeats

| Mode | Command | Best for |
|------|---------|----------|
| **A. CIF sheets** | `--sheets S4 S5` | Annotated β-strands in mmCIF (run `--inspect` first) |
| **B. Manual / file** | `--anchors` + `--pos3` + `--pos5`, or `--anchor-file` | Curated repeat sets when caps or extra strands must be excluded |
| **C. Auto-detect** | *(no anchor flag)* | Quick arc/chord preview without strand endpoints |

**Important:** `--sheets` includes **every** strand listed in those sheet records. Use mode B when you need a hand-curated repeat count.

### Anchor file format (`--anchor-file`)

Three lines of residue numbers (comments with `#` allowed):

```
59 83 106 130
57 81 105 129
61 85 107 131
```

Line 1 = pos4 (strand midpoint Cα), line 2 = pos3, line 3 = pos5 (same length each).

### What each mode computes

| Quantity | A `--sheets` | B anchors / file | C auto-detect |
|----------|:------------:|:----------------:|:-------------:|
| Circle + superhelix | yes | yes | yes |
| Chord, axial rise, curvature | yes | yes | yes |
| β-sheet tilt (θ) | yes | yes | **no** |
| β-sheet twist (τ) | yes* | yes* | **no** |

\*Omitted when `--no-twist` (recommended for publication).

### Terminology

| Term | Meaning |
|------|---------|
| **Chord distance** | Straight-line Cα–Cα distance from one repeat anchor to the next |
| **Axial rise** | Part of that step along the fitted superhelix long axis |
| **Curvature** | How much the anchor path bends between successive steps |
| **β-sheet tilt (θ)** | Angle of each inner β-strand out of the plane of the best-fit horseshoe circle |

**pos4** = Cα at strand midpoint (arc reference). **pos3 / pos5** = Cα at strand ends (define β-strand direction for tilt).

---

## Quick start

### 1. Inspect secondary structure

```bash
banana-roll-inspect model.cif --chain A
```

Sheet IDs differ between models — always run `--inspect` before choosing `--sheets`.

### 2. Run analysis

**From CIF sheets:**

```bash
banana-roll model.cif --chain A --sheets S4 S5 --no-twist --out-prefix myprotein
```

**Manual residues:**

```bash
banana-roll model.cif --chain A \
  --anchors 59 83 106 130 \
  --pos3    57 81 105 129 \
  --pos5    61 85 107 131 \
  --no-twist --out-prefix myprotein
```

**Auto-detect:**

```bash
banana-roll model.cif --chain A --out-prefix myprotein
```

### 3. R figures

```bash
banana-roll model.cif --chain A --sheets S4 S5 \
  --no-twist --export-csv plot_data.csv --no-plot

Rscript R/plot_geometry.R plot_data.csv myprotein "My protein"
```

Produces `*_axial_rise.*` (chord + rise) and `*_tilt_curvature.*` (tilt coloured by curvature).

### 4. ChimeraX (optional)

```bash
banana-roll-bild model.cif --chain A --sheets S4 S5 --out vectors.bild
```

---

## Plots and exports

With `--out-prefix PREFIX` and modes A/B (tilt enabled):

| File | Contents |
|------|----------|
| `PREFIX_3d.png` | Anchor path, circle and superhelix |
| `PREFIX_arc_2d.png` | Arc in circle plane |
| `PREFIX_per_repeat.png` | φ step, chord/rise, curvature, tilt (4 panels with `--no-twist`) |
| `PREFIX_bvectors_3d.png` | β-strand vectors |
| `--export-csv` | Per-repeat table for R (`chord_A`, `axial_rise_A`, `curvature_deg`, `tilt_theta_deg`, …) |
| `--dump` | TSV on stdout |

With `--no-twist`, twist panels and CSV columns are omitted.

---

## Command reference

```
banana-roll MODEL.cif [--chain A] [options]

Anchors (pick one):
  --anchor-file PATH      three-line residue lists (anchors, pos3, pos5)
  --sheets S4 S5          from mmCIF strand records
  --anchors N1 N2 ...     manual pos4; use --pos3 and --pos5 for tilt

Strand analysis:
  --no-twist              skip τ; report tilt only (publication default)

Output:
  --out-prefix PREFIX     matplotlib plots
  --export-csv PATH       CSV for R/plot_geometry.R
  --dump                  TSV to stdout
  --no-plot               skip figures
  --inspect               list strands and exit
```

---

## Repository layout

```
banana-roll/
├── README.md
├── tests/test_cli.py
├── src/banana_roll/
│   ├── analysis.py
│   ├── inspect.py
│   └── bild.py
└── R/plot_geometry.R
```

---

## Citation

1. Citation information will be available upon publication.
2. **Enkhbayar P, *et al.* (2003)** Structural principles of leucine-rich repeat (LRR) proteins. *Proteins* **54**, 394–403. https://doi.org/10.1002/prot.10605

---

## Notes

- **Windows:** set `PYTHONIOENCODING=utf-8` if “Cα” does not print correctly.

---

## Publish to GitHub

From this directory (after replacing `your-org` in `pyproject.toml` and the clone URL below):

```bash
git init
git add .
git commit -m "Initial release: banana-roll v0.1.0"
git branch -M main
git remote add origin https://github.com/your-org/banana-roll.git
git push -u origin main
```

Create the empty repository on GitHub first (no README licence — this repo already includes them).

---

## License

MIT — see [LICENSE](LICENSE).
