"""Poster workflow figure for the MLIP benchmarks: crystals relaxed with three MLIPs, UMA production MD, a student
distilled from UMA, checked against UMA and timed.

    python reports/builders/mlip_gpu_poster/poster_benchmark_workflow.py

Writes reports/poster_figures/25_benchmark_workflow.png (300 dpi) and .svg.
Data (read, never typed in):
  reports/uma_elastic_results.html (<script id="data">)   crystal cells, per-model volume change vs the CIF
  reports/builders/uma_distillation_summary/data/          scaling.json (speed), acc.json (student vs UMA), cpd_pdb.json (MD box)
Parameter counts (UMA 6.4 M active / 291.5 M stored, student 0.73 M) are quoted from the text of
reports/builders/uma_distillation_summary/template.html; the System 1 box edge (23.095 A) from build.py there.
The box helpers (_box, _arrow, _inset, keynum) are copied from poster_interface_build.py, whose import loads a large page.
"""
import json
import re
import sys
from io import StringIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import plt, np, save, INK, INK2, GRID, SURF, S, A, NS_DAY   # also applies the rcParams

import ase.io
from ase import Atoms
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle
from structure_draw import draw_structure

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parents[1]
DIST = HERE.parent / "uma_distillation_summary"
BOX_FC = "#f6f6f6"
MODELS = [("uma_omc", "UMA-omc", "#257de0"), ("uma_omol", "UMA-omol", "#00b894"), ("mace_omol", "MACE-OMOL", "#f47230")]
UMA, STU = "#257de0", "#f47230"
NAME = {"ANTCEN": "anthracene", "MLEICA": "maleic anhydride"}


def load_elastic():
    h = (REPORTS / "uma_elastic_results.html").read_text(encoding="utf-8")
    tag = '<script type="application/json" id="data">'
    i = h.index(tag) + len(tag)
    return json.loads(h[i:h.index("</script>", i)])


def template_params():
    """UMA active / stored and student parameter counts, from the distillation page text."""
    t = (DIST / "template.html").read_text(encoding="utf-8")
    m = re.search(r"stores ([\d.]+) million parameters but uses about ([\d.]+) million.*?student has ([\d.]+) million", t, re.S)
    return float(m.group(1)), float(m.group(2)), float(m.group(3))


def box_edge():
    m = re.search(r'"key": "cpd", "boxL": ([\d.]+)', (DIST / "build.py").read_text(encoding="utf-8"))
    return float(m.group(1))


# ---------------------------------------------------------------- helpers (copied from poster_interface_build.py)
def _box(ax, x, y, w, h, n, title, desc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.35", fc=BOX_FC, ec="#c8c8c8",
                                lw=1.5, zorder=1))
    ax.add_patch(Circle((x + 0.55, y + h - 0.55), 0.36, fc=INK, ec="none", zorder=3))
    ax.text(x + 0.55, y + h - 0.56, str(n), color=SURF, ha="center", va="center", fontsize=16, fontweight="bold", zorder=4)
    ax.text(x + 1.1, y + h - 0.55, title, ha="left", va="center", fontsize=17, fontweight="bold", color=INK, zorder=4)
    ax.text(x + 0.35, y + h - 1.15, desc, ha="left", va="top", fontsize=13.5, color=INK2, zorder=4, linespacing=1.3)


def _arrow(ax, p, q, rad=0.0, lw=2.5, ms=26):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=INK2, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", zorder=2, shrinkA=0, shrinkB=0))


def _inset(fig, ax, x, y, w, h, off=True):
    """Axes placed in data coordinates of the layout axes `ax`."""
    to_fig = (ax.transData + fig.transFigure.inverted()).transform
    (x0, y0), (x1, y1) = to_fig((x, y)), to_fig((x + w, y + h))
    a = fig.add_axes([x0, y0, x1 - x0, y1 - y0])
    if off:
        a.set_axis_off()
    else:
        a.patch.set_alpha(0)
    return a


def keynum(ax, x, y, w, text, sub=None):
    ax.text(x + w / 2, y + 0.95 if sub else y + 0.55, text, ha="center", va="center", fontsize=19, fontweight="bold",
            color=INK, zorder=4)
    if sub:
        ax.text(x + w / 2, y + 0.35, sub, ha="center", va="center", fontsize=13, color=INK2, zorder=4)


def minus(s):
    return s.replace("-", "−")


# ---------------------------------------------------------------- the figure
def main():
    E = load_elastic()
    print("loaded elastic page data", flush=True)
    # volume error against the CIF cell, computed exactly as in figure 23 (poster_benchmark.crystal_data), so the
    # two figures quote the same numbers
    from poster_benchmark import crystal_data
    cd = crystal_data()["ANTCEN"]["rows"]
    vol = {k: cd[k]["err"]["V"] for k, _, _ in MODELS}
    p_stored, p_active, p_stu = template_params()
    L = box_edge()
    base = S["student"]["sys1"]["base"]
    sps_u1, sps_u8 = S["uma_sys1"]["gpu1"][0], S["uma_sys1"]["gpu8"][0]
    sps_s = S["student"]["sys1"]["minimage"]["sps"][0]
    nsd = {k: v * NS_DAY for k, v in (("u1", sps_u1), ("u8", sps_u8), ("s", sps_s))}
    fmae, pmae = A["force_mae_meV"], A["p_mae"]
    print(f"anthracene volume change vs CIF: {vol}", flush=True)
    print(f"params stored {p_stored} M, active {p_active} M, student {p_stu} M; box {L} A, {base} atoms", flush=True)
    print(f"steps/s UMA 1 GPU {sps_u1}, 8 GPU {sps_u8}, student {sps_s}; ns/day "
          + ", ".join(f"{k} {v:.2f}" for k, v in nsd.items()), flush=True)
    print(f"speed-ups: same GPU {sps_s / sps_u1:.2f}x, vs 8 GPUs {sps_s / sps_u8:.2f}x, UMA 8 vs 1 {sps_u8 / sps_u1:.2f}x", flush=True)
    print(f"force MAE {fmae:.2f} meV/A, pressure MAE {pmae:.1f} bar, frames {A['md_frames']}", flush=True)

    FW, FH = 23.0, 15.0
    fig = plt.figure(figsize=(FW, FH))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, FW); ax.set_ylim(0, FH); ax.set_axis_off()
    W, H, G = 6.8, 5.8, 1.0
    xs = [0.4 + i * (W + G) for i in range(3)]
    y1, y2 = 7.85, 0.85

    _box(ax, xs[0], y1, W, H, 1, "Molecular crystals from the CSD",
         "anthracene and maleic anhydride: CIF cells,\nsymmetry applied, molecules kept whole")
    _box(ax, xs[1], y1, W, H, 2, "Relax with three MLIPs",
         "cell and atoms relaxed with each foundation\nmodel; compare the cell volume with the CIF")
    _box(ax, xs[2], y1, W, H, 3, "Production MD with UMA",
         f"reactive mixture in NPT: cyclopentadiene +\nN-(p-tolyl)maleimide, {base:,} atoms, 300 K, 10 kbar")
    _box(ax, xs[2], y2, W, H, 4, "Distill a small student",
         "PaiNN network trained on UMA energies,\nforces and stress from UMA's own MD")
    _box(ax, xs[1], y2, W, H, 5, "Check it against UMA",
         "held-out UMA MD frames, not used in\ntraining; UMA is the reference")
    _box(ax, xs[0], y2, W, H, 6, "Speed in LAMMPS",
         f"same {base:,}-atom box, NVIDIA H200 GPUs,\n0.5 fs time step")
    for i in range(2):
        _arrow(ax, (xs[i] + W + 0.08, y1 + H / 2), (xs[i + 1] - 0.08, y1 + H / 2))
    _arrow(ax, (xs[2] + W / 2, y1 - 0.08), (xs[2] + W / 2, y2 + H + 0.08))
    for i in (2, 1):
        _arrow(ax, (xs[i] - 0.08, y2 + H / 2), (xs[i - 1] + W + 0.08, y2 + H / 2))

    # 1: both unit cells (UMA-omc relaxed cells, elastic page)
    for code, xo, rot in (("ANTCEN", 0.3, "-90x"), ("MLEICA", 3.55, "-90x,25y,10x")):
        m = E[code]["models"]["uma_omc"]
        at = Atoms(m["els"], positions=np.array(m["pos"]), cell=np.array(m["cell"]), pbc=True)
        a = _inset(fig, ax, xs[0] + xo, y1 + 1.55, 2.95, 2.3)
        draw_structure(a, at, rotation=rot, cell=True, bond_width=1.3)
        ax.text(xs[0] + xo + 1.47, y1 + 1.45, f"{NAME[code]}, Z = {E[code]['Z']}", ha="center", va="top", fontsize=13,
                color=INK)
    keynum(ax, xs[0], y1 - 0.05, W, "ANTCEN and MLEICA", "CSD refcodes, room-temperature cells")

    # 2: anthracene cell-volume change per model
    a = _inset(fig, ax, xs[1] + 2.05, y1 + 1.75, W - 2.6, 2.0, off=False)
    yy = np.arange(len(MODELS))[::-1]
    for (k, lab, col), y in zip(MODELS, yy):
        v = vol[k]
        a.barh(y, v, height=0.62, color=col, edgecolor=SURF, linewidth=2)
        a.text(v - 0.3, y, minus(f"{v:+.1f} %"), ha="right", va="center", fontsize=14, fontweight="bold", color=INK)
    a.set_yticks(yy, [lab for _, lab, _ in MODELS], fontsize=14, color=INK)
    a.tick_params(axis="y", length=0)
    a.set_xlim(-15.5, 0.6); a.set_xticks([-10, -5, 0], ["−10", "−5", "0"])
    a.axvline(0, color=INK2, lw=1.2)
    a.grid(axis="y", visible=False)
    a.spines["left"].set_visible(False)
    a.set_xlabel("anthracene volume vs CIF (%)", fontsize=13, color=INK2, labelpad=4)
    ext = min(vol.values()), max(vol.values())
    keynum(ax, xs[1], y1 - 0.05, W, minus(f"{ext[1]:.1f} % to {ext[0]:.1f} %"), "anthracene cell volume vs the CIF")

    # 3: the System 1 MD box, colored by element
    pdb = json.loads((DIST / "data" / "cpd_pdb.json").read_text())["BOX_PDB"]
    box = ase.io.read(StringIO(pdb), format="proteindatabank")      # molecules already drawn whole on the page
    box.cell = [L, L, L]
    a = _inset(fig, ax, xs[2] + 1.2, y1 + 1.15, W - 2.4, 2.6)
    draw_structure(a, box, rotation="-20x,25y", radius_scale=0.75, bond_width=0.7, cell=True)
    for p in a.patches:
        if isinstance(p, Circle):
            p.set_edgecolor(0.55 * np.array(p.get_facecolor()[:3])); p.set_linewidth(0.3)
    keynum(ax, xs[2], y1 - 0.05, W, f"{nsd['u1']:.1f} → {nsd['u8']:.1f} ns/day",
           f"UMA on 1 → 8 GPUs ({sps_u1:.1f} → {sps_u8:.1f} steps/s)")

    # 4: teacher -> student
    cx, cy = xs[2] + W / 2, y2 + 3.05
    rt, rs = 1.05, 1.05 * np.sqrt(p_stu / p_active)
    tx, sx = cx - 1.8, cx + 1.9
    ax.add_patch(Circle((tx, cy), rt, fc=UMA, ec=SURF, lw=2, zorder=3))
    ax.add_patch(Circle((sx, cy), rs, fc=STU, ec=SURF, lw=2, zorder=3))
    ax.text(tx, cy + 0.12, "UMA", ha="center", va="center", fontsize=17, fontweight="bold", color=SURF, zorder=4)
    ax.text(tx, cy - 0.35, "teacher", ha="center", va="center", fontsize=12.5, color=SURF, zorder=4)
    ax.text(tx, cy - rt - 0.15, f"{p_active:g} M active\n({p_stored:g} M stored)", ha="center", va="top", fontsize=13,
            color=INK, zorder=4)
    ax.text(sx, cy + rs + 0.12, "PaiNN student", ha="center", va="bottom", fontsize=13.5, fontweight="bold", color=INK)
    ax.text(sx, cy - rs - 0.15, f"{p_stu:g} M", ha="center", va="top", fontsize=13, color=INK, zorder=4)
    _arrow(ax, (tx + rt + 0.15, cy), (sx - rs - 0.2, cy), lw=2.2, ms=22)
    ax.text((tx + rt + sx - rs) / 2, cy + 0.2, "E, F, σ", ha="center", va="bottom", fontsize=13, color=INK2)
    keynum(ax, xs[2], y2 - 0.05, W, f"{p_active / p_stu:.1f}× fewer parameters", "active in UMA vs the whole student")

    # 5: force parity, student vs UMA
    f = np.array(A["force"])
    a = _inset(fig, ax, xs[1] + 2.4, y2 + 1.7, 2.1, 2.1, off=False)
    lim = float(np.ceil(np.abs(f).max()))
    a.plot([-lim, lim], [-lim, lim], color=INK2, lw=1.2, zorder=1)
    a.plot(f[:, 0], f[:, 1], "o", ms=3.5, color=STU, mec="none", alpha=0.6, zorder=2)
    a.set_xlim(-lim, lim); a.set_ylim(-lim, lim); a.set_aspect("equal")
    a.set_xticks([-5, 0, 5]); a.set_yticks([-5, 0, 5])
    a.tick_params(labelsize=12)
    a.set_xlabel("UMA force (eV/Å)", fontsize=12.5, color=INK2, labelpad=2)
    a.set_ylabel("student", fontsize=12.5, color=INK2, labelpad=0)
    keynum(ax, xs[1], y2 - 0.05, W, f"{fmae:.1f} meV/Å force error",
           f"pressure error {pmae:.0f} bar; mean absolute errors")

    # 6: speed, ns/day
    a = _inset(fig, ax, xs[0] + 2.85, y2 + 1.75, W - 3.4, 2.05, off=False)
    rows = [("UMA, 1 GPU", nsd["u1"], UMA), ("UMA, 8 GPUs", nsd["u8"], UMA), ("student, 1 GPU", nsd["s"], STU)]
    yy = np.arange(len(rows))[::-1]
    for (lab, v, col), y in zip(rows, yy):
        a.barh(y, v, height=0.62, color=col, edgecolor=SURF, linewidth=2)
        a.text(v + 0.15, y, f"{v:.1f}", ha="left", va="center", fontsize=14, fontweight="bold", color=INK)
    a.set_yticks(yy, [r[0] for r in rows], fontsize=14, color=INK)
    a.tick_params(axis="y", length=0)
    a.set_xlim(0, nsd["s"] * 1.25)
    a.grid(axis="y", visible=False)
    a.set_xlabel("ns per day", fontsize=13, color=INK2, labelpad=4)
    keynum(ax, xs[0], y2 - 0.05, W, f"{sps_s / sps_u1:.1f}× faster on the same GPU",
           f"{sps_s / sps_u8:.1f}× faster than UMA on 8 GPUs")

    ax.text(0.4, 14.75, "Benchmarking machine-learned potentials for organic crystals and MD", fontsize=24,
            fontweight="bold", color=INK, va="top")
    ax.text(0.4, 14.05, "three foundation models on molecular crystals, then a small student distilled from UMA for fast "
            "production MD", fontsize=15, color=INK2, va="top")
    ax.text(0.4, 0.62,
            "Models: UMA-omc, UMA-omol, MACE-OMOL; student: PaiNN (distilled from UMA). Volumes vs the room-temperature CIF "
            "cells (relaxed at 0 K, no thermal expansion). MD and timing in LAMMPS on NVIDIA H200,\n"
            f"0.5 fs steps, {base:,} atoms. Accuracy is the student vs UMA on held-out UMA MD ({A['md_frames']} frames), "
            "not vs quantum chemistry.",
            fontsize=12, color=INK2, va="top", ha="left")
    save(fig, "25_benchmark_workflow")


if __name__ == "__main__":
    main()
