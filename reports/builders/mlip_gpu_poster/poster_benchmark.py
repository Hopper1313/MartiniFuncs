"""Poster figures 23 (crystal structures from three MLIPs) and 24 (MD fidelity of the distilled student vs UMA).

    PYTHONIOENCODING=utf-8 C:/Users/nicho/anaconda3/envs/mlip_uma/python.exe reports/builders/mlip_gpu_poster/poster_benchmark.py

23_crystal_structure_benchmark: relaxed cells (UMA-omc, UMA-omol, MACE-OMOL) from the JSON embedded in
reports/uma_elastic_results.html, against the CIF cells in reports/crystal_builder_showcase.html. Percent errors are
recomputed here from the CIF cell (the elastic page's own vol_change uses a slightly different reference volume).
24_md_fidelity: densities and RDFs from reports/builders/uma_distillation_summary/data/{rdf,antma}.json. The System 1
densities exist only in that page's build.py (density_fig call) and are copied below as CPD_DENSITY.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import plt, np, save, INK, INK2, GRID, SURF   # also applies the rcParams

from ase import Atoms
from matplotlib.colors import to_rgb
from structure_draw import draw_structure

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parents[1]
DIST = HERE.parent / "uma_distillation_summary" / "data"
MODELS = ["uma_omc", "uma_omol", "mace_omol"]
MCOL = {"uma_omc": "#257de0", "uma_omol": "#00b894", "mace_omol": "#f47230"}
SPC = {"ANTCEN": "#257de0", "MLEICA": "#f47230"}        # species colours (carbon atoms in the renders)
UMA, STU = "#257de0", "#f47230"

# System 1 densities (g/cm^3, mean and standard error): only in uma_distillation_summary/build.py, CPD_DENSITY
CPD_DENSITY = {"uma_prod": (1.35716, 0.00044), "uma_teacher_105ps": (1.35849, 0.00064),
               "student_r1": (1.35548, 0.00086), "student_r2": (1.35746, 0.00061)}


def page_json(path, script_id):
    text = path.read_text(encoding="utf8")
    m = re.search(r'<script[^>]*id="%s"[^>]*>(.*?)</script>' % script_id, text, re.S)
    return json.loads(m.group(1))


def foot(fig, text, y):
    fig.text(0.01, y, text, fontsize=12, color=INK2, ha="left", va="top")


def species_colors(at, code):
    col = np.zeros((len(at), 3))
    for i, s in enumerate(at.get_chemical_symbols()):
        col[i] = to_rgb(SPC[code]) if s == "C" else (to_rgb("#e8e8e8") if s == "H" else to_rgb("#e0402a"))
    return col


# ---------------------------------------------------------------- 23. crystal structures from three MLIPs
def crystal_data():
    EL = page_json(REPORTS / "uma_elastic_results.html", "data")
    SC = page_json(REPORTS / "crystal_builder_showcase.html", "data")["crystals"]
    out = {}
    for code in ("ANTCEN", "MLEICA"):
        s = SC[code]["summary"]
        ref = dict(zip("a b c alpha beta gamma".split(), s["cell_lengths"] + s["cell_angles"]))
        ref["V"] = s["volume"]
        mono = abs(ref["beta"] - 90) > 0.5
        params = ["a", "b", "c"] + (["beta"] if mono else []) + ["V"]
        rows = {}
        for k in MODELS:
            m = EL[code]["models"][k]
            got = dict(zip("a b c alpha beta gamma".split(), m["cellpar"]))
            got["V"] = m["V"]
            err = {p: 100 * (got[p] / ref[p] - 1) for p in params}
            implied = m["V"] / (1 + m["vol_change"] / 100)
            rows[k] = dict(label=m["label"], err=err, E=m["lattice_energy"], fmax=m["fmax"],
                           page_dv=m["vol_change"], implied_ref=implied)
            print(f"  {code} {m['label']:10s} " + "  ".join(f"{p} {err[p]:+6.2f}%" for p in params) +
                  f"  | page dV {m['vol_change']:+.2f}% (ref {implied:.2f} A^3 vs CIF {ref['V']:.2f})"
                  f"  | E_latt {m['lattice_energy']}  fmax {m['fmax']}", flush=True)
        out[code] = dict(name=EL[code]["name"], params=params, rows=rows, ref=ref, model=EL[code]["models"]["uma_omc"],
                         sg=s["space_group"])
    return out


def fig_crystal_benchmark():
    D = crystal_data()
    fig = plt.figure(figsize=(19, 11.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[0.95, 2.1, 0.95], wspace=0.40, hspace=0.42)
    PLAB = {"a": "a", "b": "b", "c": "c", "beta": "β", "V": "volume"}
    off = dict(zip(MODELS, (-0.24, 0.0, 0.24)))
    for r, (code, rot) in enumerate((("ANTCEN", "-90x,0y,0z"), ("MLEICA", "0x,0y,0z"))):
        d = D[code]
        # unit cell render (UMA-omc relaxed, molecules whole)
        axs = fig.add_subplot(gs[r, 0])
        m = d["model"]
        at = Atoms(symbols=m["els"], positions=m["pos"], cell=m["cell"], pbc=True)
        draw_structure(axs, at, rotation=rot, cell=True, atom_colors=species_colors(at, code), radius_scale=0.95,
                       bond_width=1.6)
        axs.set_title(d["name"], fontsize=17, loc="center")
        view = "view down b" if code == "ANTCEN" else "view down c"
        axs.text(0.5, -0.04, f"{code}, {d['sg']}\nUMA-omc cell, {view}", transform=axs.transAxes, ha="center", va="top",
                 fontsize=12, color=INK2)

        # % error of cell parameters vs CIF
        ax = fig.add_subplot(gs[r, 1])
        x = np.arange(len(d["params"]))
        for k in MODELS:
            e = [d["rows"][k]["err"][p] for p in d["params"]]
            xx = x + off[k]
            ax.vlines(xx, 0, e, color=MCOL[k], lw=2.5, zorder=2)
            ax.plot(xx, e, "o", ms=11, color=MCOL[k], mec=SURF, mew=1.8, zorder=3, label=d["rows"][k]["label"])
            iv = d["params"].index("V")
            dx, dy, ha, va = {"uma_omc": (0, -9, "center", "top"), "uma_omol": (-9, 0, "right", "center"),
                              "mace_omol": (4, -9, "left", "top")}[k]
            ax.annotate(f"{e[iv]:+.1f}".replace("-", "−"), (xx[iv], e[iv]), xytext=(dx, dy),
                        textcoords="offset points", ha=ha, va=va, fontsize=12, color=INK)
        ax.axhline(0, color=INK, lw=1.2, zorder=1)
        ax.set_xticks(x); ax.set_xticklabels([PLAB[p] for p in d["params"]])
        ax.set_xlim(-0.6, len(x) - 0.4)
        ax.set_ylim(-14.5, 2.5); ax.set_yticks([-12, -9, -6, -3, 0])
        ax.set_ylabel("error vs CIF (%)")
        ax.grid(axis="x", visible=False)
        ax.set_title("Cell parameters against the room-temperature CIF")
        if r == 0:
            ax.legend(loc="lower left", ncol=3, frameon=False, fontsize=14, handletextpad=0.3, columnspacing=1.2,
                      bbox_to_anchor=(0.0, 1.10), borderaxespad=0)

        # lattice energy per model
        axe = fig.add_subplot(gs[r, 2])
        y = np.arange(len(MODELS))[::-1]
        vals = [d["rows"][k]["E"] for k in MODELS]
        emin = min(v for v in vals if v is not None)
        for yi, k, v in zip(y, MODELS, vals):
            if v is None:
                axe.text(0.03 * emin, yi, "not computed", ha="right", va="center", fontsize=13, color=INK2)
            else:
                axe.barh(yi, v, height=0.6, color=MCOL[k], edgecolor=SURF, linewidth=2)
                axe.text(v * 0.97, yi, f"{v:.2f}".replace("-", "−"),ha="left", va="center", fontsize=14, color=SURF,
                         fontweight="bold")
        axe.set_yticks(y); axe.set_yticklabels([d["rows"][k]["label"] for k in MODELS])
        axe.set_xlim(1.25 * emin, 0); axe.set_ylim(-0.6, 2.6)
        axe.set_xlabel("kJ/mol per molecule")
        axe.grid(axis="y", visible=False)
        axe.set_title("Lattice energy")

    fm = {D["ANTCEN"]["rows"][k]["label"]: D["ANTCEN"]["rows"][k]["fmax"] for k in MODELS}
    fm_m = {D["MLEICA"]["rows"][k]["label"]: D["MLEICA"]["rows"][k]["fmax"] for k in MODELS}
    assert fm == fm_m
    vref = ", ".join(f"{c} {D[c]['ref']['V']:.2f} Å³" for c in ("ANTCEN", "MLEICA"))
    foot(fig, "0 K relaxations (cell and positions free) against room-temperature CIF cells, so a few % contraction is "
              "expected from thermal expansion alone.\nRelaxed to fmax " +
              ", ".join(f"{l} {v:g}" for l, v in fm.items()) + " eV/Å. Errors use the CIF cells of the crystal-builder "
              f"page\n(V = {vref}); the elastic-results page's own ΔV implies " +
              ", ".join(f"{np.mean([D[c]['rows'][k]['implied_ref'] for k in MODELS]):.1f} Å³" for c in ("ANTCEN", "MLEICA")) +
              ".\nLattice energies: UMA-omc only (not computed for the other two models); "
              "no experimental lattice energies on this figure.", y=0.035)
    save(fig, "23_crystal_structure_benchmark")


# ---------------------------------------------------------------- 24. MD fidelity: student vs teacher UMA
def fig_md_fidelity():
    R1 = json.loads((DIST / "rdf.json").read_text())
    A2 = json.loads((DIST / "antma.json").read_text())
    systems = [
        dict(title="System 1: cyclopentadiene + N-(p-tolyl)maleimide · 1,360 atoms, 300 K, 10 kbar",
             dens=CPD_DENSITY, rdf=R1),
        dict(title="System 2: anthracene + maleic anhydride · 1,320 atoms, 400 K, 25 kbar",
             dens={k: tuple(v) for k, v in A2["density"].items()}, rdf=A2["rdf"]),
    ]
    PAIRS = [("C-C", "C–C"), ("O-H", "O–H"), ("O-O", "O–O")]
    fig = plt.figure(figsize=(19, 11.4))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.25, 1, 1, 1], wspace=0.30, hspace=0.62)
    for r, s in enumerate(systems):
        dn = s["dens"]
        ax = fig.add_subplot(gs[r, 0])
        rows = [("UMA\n1 ns", "uma_prod", UMA, "o", UMA), ("UMA\n105 ps", "uma_teacher_105ps", UMA, "o", SURF),
                ("student\nrun 1", "student_r1", STU, "s", STU), ("student\nrun 2", "student_r2", STU, "s", STU)]
        for i, (lab, key, c, mk, fc) in enumerate(rows):
            v, e = dn[key]
            ax.errorbar(i, v, yerr=e, fmt=mk, ms=11, color=c, mfc=fc, mec=c if fc == SURF else SURF,
                        mew=2, elinewidth=2.2, capsize=5, zorder=3)
        u = dn["uma_prod"][0]
        smean = (dn["student_r1"][0] + dn["student_r2"][0]) / 2
        pct = 100 * (smean / u - 1)
        print(f"  {s['title'][:8]}: " + "  ".join(f"{k} {v[0]:.5f}±{v[1]:.5f}" for k, v in dn.items()) +
              f"  student mean {smean:.5f}  vs UMA 1 ns {pct:+.3f}%", flush=True)
        ax.axhline(u, color=UMA, lw=1.2, ls=":", zorder=1)
        ax.plot([1.75, 3.25], [smean, smean], color=STU, lw=1.6, ls="--", zorder=2)
        ax.set_xticks(range(4)); ax.set_xticklabels([t[0] for t in rows], fontsize=13)
        ax.set_xlim(-0.5, 3.5)
        vals = [dn[k][0] + sg * dn[k][1] for k in dn for sg in (-1, 1)]
        lo, hi = min(vals), max(vals)
        span = hi - lo
        ax.set_ylim(lo - 0.3 * span, hi + 1.05 * span)
        ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
        ax.set_ylabel("density (g/cm³)")
        ax.grid(axis="x", visible=False)
        ax.text(0.5, 0.98, f"student mean vs UMA 1 ns\n{pct:+.2f} %".replace("-", "−"), transform=ax.transAxes,
                ha="center", va="top", fontsize=14, fontweight="bold", linespacing=1.3)
        ax.set_title("Density (NPT)", pad=10)
        fig.text(0.01, ax.get_position().y1 + (0.075 if r == 0 else 0.07), s["title"], fontsize=18,
                 fontweight="bold", ha="left", va="bottom")

        rd = s["rdf"]
        rr = np.array(rd["r"])
        for j, (pk, pl) in enumerate(PAIRS):
            a = fig.add_subplot(gs[r, j + 1])
            gu, gs_ = np.array(rd["uma"][pk]), np.array(rd["student"][pk])
            a.plot(rr, gu, color=UMA, lw=2.5, zorder=2)
            a.plot(rr, gs_, color=STU, lw=2.3, ls=(0, (4, 2.5)), zorder=3)
            a.set_xlim(1, 8)
            a.set_ylim(0, max(gu.max(), gs_.max()) * 1.12)
            a.set_xlabel("r (Å)")
            if j == 0:
                a.set_ylabel("g(r)")
            a.set_title(pl, pad=10)
            if r == 0 and j == 0:
                a.text(0.72, 0.80, "student", transform=a.transAxes, ha="left", va="center", fontsize=14, fontweight="bold")
                a.plot([0.60, 0.70], [0.80, 0.80], transform=a.transAxes, color=STU, lw=2.3, ls=(0, (4, 2.5)))
                a.plot([0.60, 0.70], [0.90, 0.90], transform=a.transAxes, color=UMA, lw=2.5)
                a.text(0.72, 0.90, "UMA", transform=a.transAxes, ha="left", va="center", fontsize=14,
                       fontweight="bold")

    foot(fig, "NPT MD in LAMMPS; points are run averages ± one standard error. Student runs 1 and 2: same model and start, "
              "different random velocities (averaged 100–1000 ps); System 2 UMA: 100–1000 ps (105 ps run: 20–105 ps).\n"
              f"RDFs: UMA 500–1000 ps ({R1['n_uma']} / {A2['rdf']['n_uma']} snapshots for System 1 / 2), student 100–1000 ps "
              f"of both runs ({R1['n_student']} / {A2['rdf']['n_student']} snapshots). The 105 ps UMA run supplied training data "
              "and shows UMA's own run-to-run spread.\nThe student is compared with its teacher UMA, not with experiment "
              "or QM. System 1 densities copied from the distillation-summary build script.", y=0.035)
    save(fig, "24_md_fidelity")


if __name__ == "__main__":
    print("23_crystal_structure_benchmark", flush=True)
    fig_crystal_benchmark()
    print("24_md_fidelity", flush=True)
    fig_md_fidelity()
