# Poster figure conventions (shared by every script in this folder)

- Python: `C:/Users/nicho/anaconda3/envs/mlip_uma/python.exe` (matplotlib, numpy, ASE 3.29). Do not use the base anaconda python (broken numpy/scipy).
- Output: `reports/poster_figures/<number>_<name>.png` (300 dpi) and `.svg`. Use the shared helpers:

  ```python
  import sys; from pathlib import Path
  sys.path.insert(0, str(Path(__file__).resolve().parent))
  from make_figures import plt, np, save, INK, INK2, GRID, SURF   # also applies the rcParams
  ```

  `save(fig, "9_name")` writes both files. Importing `make_figures` does not render its figures.
- Look: white background, DejaVu Sans, poster-size type (rcParams set by make_figures: 15 pt body, 18 pt bold left titles), top/right spines off, light grey grid behind data, text in INK `#191919` / secondary INK2 `#666666` (never coloured text).
- Colour by job, fixed order, never cycled:
  - models: UMA-omc `#257de0` (blue), UMA-omol `#00b894` (aqua), MACE-OMOL `#f47230` (orange); experiment = black open circles / black marks.
  - species: anthracene `#257de0` (blue), maleic anhydride `#f47230` (orange).
  - teacher/student: UMA `#257de0`, student `#f47230`.
  - Never more than 3 hues in one panel; use line style, marker shape, or facets beyond that.
- Marks: 2-2.5 pt lines, markers >= 8 pt with a white edge, thin bars with a 2 px white gap. Label series directly on the plot (with a legend only if >4 series). One y-axis per panel, never dual axes.
- Structures: draw with `ase.visualize.plot.plot_atoms(atoms, ax, rotation=..., radii=0.35..0.5, show_unit_cell=...)` in their own axes (axis off) beside or inset in the data panel; jmol element colours are fine. Pick a rotation that shows the feature (the molecular plane, the surface, the forming bonds).
- Every figure gets a one-line grey footnote (INK2, 12 pt) with the method/model and any caveat that matters (single run, preliminary, derived number, no experimental reference).
- After rendering, open every PNG with the Read tool and fix label collisions, clipped text, and overlapping structures before you finish.
