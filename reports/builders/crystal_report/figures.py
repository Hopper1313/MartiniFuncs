"""Figures for the anthracene / maleic anhydride crystal-methods report (reports/crystal_report/).

    C:/Users/nicho/anaconda3/envs/mlip_uma/python.exe reports/builders/crystal_report/figures.py

Data: the JSON embedded in reports/crystal_builder_showcase.html (structures, surfaces, removal, interface
screen, strained-slab pull-off panel), reports/uma_elastic_results.html (elastic constants, three models) and
reports/amorphous_pull_off.html (amorphous pull-off). The loaders and structure drawing come from the poster
builder (reports/builders/mlip_gpu_poster); this script only restyles at journal size (7.0 in double column).
Writes fig1..fig4 as PDF (vector) and PNG (300 dpi) plus numbers.json with every value quoted in the text.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
POSTER = HERE.parent / "mlip_gpu_poster"
sys.path.insert(0, str(POSTER))

import poster_interface_build as pib          # noqa: E402  (loads the showcase data, applies poster rcParams)
import poster_crystal as pc                   # noqa: E402
import poster_elastic as pe                   # noqa: E402
import poster_amorphous as pa                 # noqa: E402
from make_figures import plt, np              # noqa: E402
from structure_draw import draw_structure     # noqa: E402
from matplotlib.colors import to_rgb          # noqa: E402
from matplotlib.lines import Line2D           # noqa: E402

OUT = HERE.parents[1] / "crystal_report"
OUT.mkdir(exist_ok=True)
D = pib.D
INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
ANT, MAL = "#257de0", "#f47230"
SPC = {"ANTCEN": ANT, "MLEICA": MAL}
MCOL = {"uma_omc": "#257de0", "uma_omol": "#00b894", "mace_omol": "#f47230"}
MLAB = {"uma_omc": "UMA-omc", "uma_omol": "UMA-omol", "mace_omol": "MACE-OMOL"}
# Unit-cell volumes (A^3). vol_vs_cif is computed from these, not from volume_change_pct in the result files: that one is
# measured from the cell the relaxation started at (the loose UMA cell, 474.99 / 425.12), not from the CIF.
V_CIF = {"ANTCEN": 475.350, "MLEICA": 434.642}
V_RELAXED = {"ANTCEN": {"uma_omc": 456.568, "uma_omol": 422.498, "mace_omol": 428.138},
             "MLEICA": {"uma_omc": 420.078, "uma_omol": 384.396, "mace_omol": 385.410}}
W2 = 7.0                                      # double-column width (in)

plt.rcParams.update({
    "font.family": "Arial", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.titleweight": "normal",
    "axes.titlelocation": "left", "axes.titlepad": 4, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "grid.linewidth": 0.5,
    "grid.color": GRID, "axes.edgecolor": INK2, "lines.linewidth": 1.2, "pdf.fonttype": 42, "svg.fonttype": "none",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
})
NUM = {}


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02, facecolor=SURF)
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf", flush=True)


def tag(ax, s, x=-0.02, y=1.02, threed=False):
    (ax.text2D if threed else ax.text)(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom",
                                       ha="right" if x < 0.5 else "left")


def miller(hkl, term=None):
    s = "(" + " ".join(str(v) if v >= 0 else r"$\bar{%d}$" % -v for v in hkl) + ")"
    return s if term is None else f"{s} T{term}"


def soften(ax, lw=0.15):
    pib.soften_edges(ax, lw=lw)


# ---------------------------------------------------------------- figure 1: structures, shapes, interface
def wulff(ax, code, src="fit"):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    wd = D["crystals"][code]["wulff"][src]
    fams = [",".join(map(str, f)) for f in wd["families"]]
    view = np.array([np.cos(np.radians(pc.ELEV)) * np.cos(np.radians(pc.AZIM)),
                     np.cos(np.radians(pc.ELEV)) * np.sin(np.radians(pc.AZIM)), np.sin(np.radians(pc.ELEV))])
    light = np.array([0.3, -0.5, 0.8]); light /= np.linalg.norm(light)
    polys, cols, allp, grey = [], [], [], {}
    for f, n, pts in pc._faces(wd):
        allp.append(pts)
        if np.dot(n, view) <= 1e-6:
            continue
        base = pc.FAMCOL[code].get(fams[f]) or pc.GREYS[grey.setdefault(fams[f], len(grey)) % len(pc.GREYS)]
        shade = 0.72 + 0.28 * max(0.0, float(np.dot(n, light)))
        polys.append(pts); cols.append(np.clip(np.array(to_rgb(base)) * shade + (1 - shade) * 0.15, 0, 1))
    ax.add_collection3d(Poly3DCollection(polys, facecolors=cols, edgecolors=INK, linewidths=0.35))
    P = np.vstack(allp); c = (P.max(0) + P.min(0)) / 2; r = np.linalg.norm(P - c, axis=1).max() * 0.8
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1), zoom=1.3); ax.view_init(elev=pc.ELEV, azim=pc.AZIM); ax.set_axis_off()
    ax.set_proj_type("ortho"); ax.patch.set_alpha(0)
    fr = wd["fractions"]
    return [(k, fr.get(k, 0.0), c) for k, c in pc.FAMCOL[code].items()]


def fig1():
    fig = plt.figure(figsize=(W2, 2.3))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.0, 1.0, 0.72, 2.55], height_ratios=[1, 1], wspace=0.08, hspace=0.25)
    for col, code in ((0, "ANTCEN"), (1, "MLEICA")):
        ax = fig.add_subplot(gs[:, col])
        at = pib.whole_cell(code)
        draw_structure(ax, at, rotation="-90x", cell=True, bond_width=0.6)
        soften(ax, 0.2)
        s = D["crystals"][code]["summary"]
        sg = {"ANTCEN": r"$P2_1/a$", "MLEICA": r"$P2_12_12_1$"}[code]
        ax.text(0.5, 1.0, f"{D['crystals'][code]['name']}\n{sg}, $Z$ = {s['Z']}", transform=ax.transAxes, fontsize=7.5,
                ha="center", va="bottom", color=INK)
        tag(ax, "ab"[col], x=0.0, y=1.0)
        ax.text(0.5, -0.02, "view along $b$", transform=ax.transAxes, ha="center", va="top", fontsize=6.5, color=INK2)
    for row, code in ((0, "ANTCEN"), (1, "MLEICA")):
        ax = fig.add_subplot(gs[row, 2], projection="3d")
        top = wulff(ax, code)
        NUM.setdefault("wulff_top", {})[code] = [(k, round(100 * f, 1)) for k, f, _ in top]
        for i, (k, f, c) in enumerate(top):
            yy = 0.68 - 0.17 * i
            ax.text2D(0.98, yy, "■", transform=ax.transAxes, fontsize=6.5, va="center", ha="left", color=c or "#c6c6c6")
            ax.text2D(1.08, yy, f"{miller(tuple(int(v) for v in k.split(',')))} {100 * f:.0f}%", transform=ax.transAxes,
                      fontsize=5.8, va="center", ha="left", color=INK)
        ax.text2D(0.5, 0.02, D["crystals"][code]["name"].lower(), transform=ax.transAxes, fontsize=6, ha="center",
                  va="top", color=INK2)
        if row == 0:
            tag(ax, "c", x=0.0, y=1.05, threed=True)
            ax.text2D(0.08, 1.05, "Wulff shapes", transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5)
    ax = fig.add_subplot(gs[:, 3])
    key = "1,1,0|1,0,0T2|aligned"
    at, slab, mol, it, v = pib.interface(key, "0.5")
    rot = pib.side_rotation(at)
    draw_structure(ax, at, rotation=rot, cell=True, atom_colors=pib.species_colors(slab), radius_scale=0.75,
                   bonds=False)
    soften(ax, 0.1)
    NUM["interface"] = dict(key=key, n_atoms=int(it["n_atoms"]), area=round(it["area"], 0),
                            strain_pct=round(100 * it["strain"], 2), rotation=round(it["rotation_deg"], 1))
    ax.set_title(f"anthracene {miller((1, 1, 0))} | maleic anhydride {miller((1, 0, 0), 2)}", fontsize=7.5)
    tag(ax, "d", x=-0.03, y=1.0)
    ax.text(0.5, -0.02, f"{it['n_atoms']:,} atoms, {it['area']:,.0f} Å$^2$, max. strain {100 * it['strain']:.2f}% "
                        f"(shared), B rotated {it['rotation_deg']:.0f}°", transform=ax.transAxes, ha="center", va="top",
            fontsize=6.5, color=INK2)
    h = [Line2D([], [], marker="o", ls="none", ms=4, color=c) for c in (ANT, MAL)]
    ax.legend(h, ["anthracene", "maleic anhydride"], loc="center left", frameon=False, fontsize=6.5,
              handletextpad=0.2, borderaxespad=0.0, bbox_to_anchor=(1.0, 0.5))
    save(fig, "fig1_structures")


# ---------------------------------------------------------------- figure 2: surfaces and removal
def lowest_rows(code):
    best = {}
    for r in D["fracture"][code]["rows"]:
        k = tuple(r["hkl"])
        if k not in best or r["gamma_relaxed"] < best[k]["gamma_relaxed"]:
            best[k] = r
    return best


def fig2():
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.1), gridspec_kw=dict(width_ratios=[1.15, 1.0, 1.25], wspace=0.55))
    # (a) relaxed gamma (linear fit) per face, cleaved gamma as open marker
    ax = axs[0]
    y, labels, cols = 0, [], []
    NUM["gamma"] = {}
    for code in ("ANTCEN", "MLEICA"):
        fit = D["crystals"][code]["wulff"]["fit"]["energies"]
        frac = D["crystals"][code]["wulff"]["fit"]["fractions"]
        rows = lowest_rows(code)
        faces = sorted(fit, key=lambda k: fit[k])
        for k in faces:
            hkl = tuple(int(v) for v in k.split(","))
            g = 1000 * fit[k]; r = rows.get(hkl)
            ax.barh(y, g, 0.68, color=SPC[code], alpha=1.0 if frac[k] > 0.02 else 0.45, edgecolor=SURF, lw=0.4, zorder=2)
            if r:
                ax.plot(r["gamma_cleaved"], y, "o", ms=2.8, mfc=SURF, mec=INK, mew=0.6, zorder=3)
            ax.text(196, y, f"{100 * frac[k]:.0f}", va="center", ha="right", fontsize=5.6, color=INK2)
            term = r["termination"] if (r and code == "MLEICA") else None
            labels.append(miller(hkl, term)); y += 1
            NUM["gamma"].setdefault(code, []).append((k, round(g, 1), round(100 * frac[k], 1),
                                                      round(r["gamma_cleaved"], 1) if r else None))
        y += 0.6
    ys = [i if i < 6 else i + 0.6 for i in range(len(labels))]
    ax.set_yticks(ys); ax.set_yticklabels(labels, fontsize=6); ax.invert_yaxis()
    ax.tick_params(axis="y", length=0); ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 200); ax.set_xticks([0, 50, 100, 150]); ax.set_xlabel(r"surface energy $\gamma$ (mJ m$^{-2}$)")
    ax.text(196, -0.9, "area %", ha="right", va="bottom", fontsize=5.6, color=INK2)
    ax.text(-0.02, 0.73, "anthracene", rotation=90, transform=ax.transAxes, ha="right", va="center", fontsize=6.5,
            color=ANT, fontweight="bold") if False else None
    tag(ax, "a", x=-0.36)
    # (b) thickness convergence for the faces used in interfaces
    ax = axs[1]
    for code, k, mk in (("ANTCEN", "0,0,1|0", "o"), ("ANTCEN", "1,1,0|0", "s"), ("ANTCEN", "2,0,-1|0", "^"),
                        ("MLEICA", "1,0,0|2", "o"), ("MLEICA", "1,0,1|0", "s"), ("MLEICA", "1,1,0|0", "^")):
        ts = D["thick_series"][code][k]
        P = sorted(ts["points"], key=lambda p: p["thickness"])
        x = [p["thickness"] for p in P]; g = [p["gamma"] for p in P]
        ax.plot(x, g, "-", marker=mk, ms=3, color=SPC[code], mec=SURF, mew=0.4, lw=0.9)
        hkl, t = k.split("|")
        lab = miller(tuple(int(v) for v in hkl.split(",")), int(t) if code == "MLEICA" else None)
        ax.text(x[-1] + 1.2, g[-1], lab, fontsize=5.6, va="center", color=INK)
    ax.set_xlim(12, 66); ax.set_xlabel("slab thickness (Å)"); ax.set_ylabel(r"relaxed $\gamma$ (mJ m$^{-2}$)")
    tag(ax, "b", x=-0.2)
    # (c) single-molecule removal energies per face
    ax = axs[2]
    NUM["removal"] = {}
    x = 0
    ticks, tl = [], []
    for code in ("ANTCEN", "MLEICA"):
        latt = abs(D["fracture"][code]["lattice_energy_kJ_mol"])
        x0 = x
        for f in D["removal_sites"][code]:
            ad = [s["adiabatic_kJ_mol"] for s in f["sites"]]; ve = [s["vertical_kJ_mol"] for s in f["sites"]]
            jit = np.linspace(-0.12, 0.12, len(ad)) if len(ad) > 1 else [0]
            ax.scatter(x + np.asarray(jit), ve, s=7, marker="D", facecolor=SURF, edgecolor=SPC[code], lw=0.5, zorder=3)
            ax.scatter(x + np.asarray(jit), ad, s=9, color=SPC[code], edgecolor=SURF, lw=0.3, zorder=4)
            ticks.append(x); tl.append(miller(tuple(f["hkl"]), f["termination"] if code == "MLEICA" else None))
            NUM["removal"].setdefault(code, []).append((f["hkl"], f["termination"], [round(a, 1) for a in ad]))
            x += 1
        for k, ls in ((1, (0, (3, 2))), (2, (0, (1, 1.5)))):
            ax.plot([x0 - 0.4, x - 0.6], [k * latt] * 2, color=SPC[code], lw=0.8, ls=ls, zorder=2)
        ax.text(x - 0.55, latt, rf"$|E_\mathrm{{latt}}|$", fontsize=5.6, va="bottom", ha="right", color=INK2)
        ax.text(x - 0.55, 2 * latt, rf"$2|E_\mathrm{{latt}}|$", fontsize=5.6, va="bottom", ha="right", color=INK2)
        NUM["removal"][code + "_latt"] = round(latt, 1)
        x += 0.6
    ax.set_xticks(ticks); ax.set_xticklabels(tl, rotation=60, ha="right", fontsize=5.6, rotation_mode="anchor")
    ax.tick_params(axis="x", length=0, pad=1); ax.grid(axis="x", visible=False)
    ax.set_ylim(50, 230); ax.set_ylabel(r"removal energy (kJ mol$^{-1}$)")
    h = [Line2D([], [], marker="o", ls="none", ms=3, color=INK2), Line2D([], [], marker="D", ls="none", ms=2.6,
                                                                           mfc=SURF, mec=INK2)]
    ax.legend(h, ["adiabatic", "vertical"], loc="upper right", frameon=False, fontsize=6, handletextpad=0.1)
    tag(ax, "c", x=-0.2)
    save(fig, "fig2_surfaces")


# ---------------------------------------------------------------- figure 3: elastic constants
def elastic_page():
    t = (HERE.parents[1] / "uma_elastic_results.html").read_text(encoding="utf-8")
    m = re.search(r'<script[^>]*id="data"[^>]*>(.*?)</script>', t, re.S)
    return json.loads(m.group(1).replace("<\\/", "</"))


def fig3():
    E = elastic_page()
    models = ["uma_omc", "uma_omol", "mace_omol"]
    fig, axs = plt.subplots(1, 3, figsize=(W2, 1.95), gridspec_kw=dict(width_ratios=[1.45, 0.95, 1.25], wspace=0.38))
    cmp = {c: {r["key"]: r for r in E[c]["compare"]["models"]} for c in E}
    exp = E["ANTCEN"]["compare"]["experiment"]
    off = {"uma_omc": -0.25, "uma_omol": 0.0, "mace_omol": 0.25}
    for ax, comps, ylim, t in ((axs[0], ["C11", "C22", "C33", "C12", "C13", "C23"], (0, 62), "a"),
                               (axs[1], ["C44", "C55", "C66"], (0, 10.5), "b")):
        x = np.arange(len(comps))
        for k in models:
            ax.bar(x + off[k], [cmp["ANTCEN"][k][c] for c in comps], 0.25, color=MCOL[k], edgecolor=SURF, lw=0.4,
                   zorder=2, label=MLAB[k])
        ex = [(i, exp[c]) for i, c in enumerate(comps) if c in exp]
        ax.plot(*zip(*ex), "o", ms=3.6, mfc="none", mec="black", mew=0.9, ls="none", zorder=4, label="experiment (RT)")
        ax.set_xticks(x); ax.set_xticklabels([f"$C_{{{c[1:]}}}$" for c in comps])
        ax.tick_params(axis="x", length=0); ax.grid(axis="x", visible=False); ax.set_ylim(*ylim)
        ax.set_ylabel("GPa"); tag(ax, t, x=-0.16 if t == "a" else -0.22)
    axs[0].set_title("anthracene, normal and off-diagonal", fontsize=7.5)
    axs[1].set_title("anthracene, shear", fontsize=7.5)
    hh, ll = axs[0].get_legend_handles_labels()
    fig.legend(hh, ll, loc="lower left", ncol=4, frameon=False, fontsize=6.5, handlelength=1.0, columnspacing=1.2,
               handletextpad=0.3, bbox_to_anchor=(0.06, 0.97))
    # (c) local bulk modulus on compression vs expansion
    ax = axs[2]
    y = 0; yt, yl = [], []
    for code in ("ANTCEN", "MLEICA"):
        for k in models:
            r = cmp[code][k]
            ax.plot([r["B_e"], r["B_c"]], [y, y], color=MCOL[k], lw=1.0, zorder=2)
            ax.plot(r["B_e"], y, "o", ms=3.6, mfc=SURF, mec=MCOL[k], mew=0.9, zorder=3)
            ax.plot(r["B_c"], y, "o", ms=3.6, color=MCOL[k], mec=SURF, mew=0.3, zorder=3)
            yt.append(y); yl.append(MLAB[k]); y += 1
        y += 0.7
    ax.set_xscale("log"); ax.set_xlim(3, 200); ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=6)
    ax.tick_params(axis="y", length=0); ax.grid(axis="y", visible=False)
    ax.set_xlabel("local bulk modulus (GPa)")
    ax.text(3.3, -0.75, "anthracene", ha="left", fontsize=6.5, color=INK, va="center", fontweight="bold")
    ax.text(3.3, 2.95, "maleic anhydride", ha="left", fontsize=6.5, color=INK, va="center", fontweight="bold")
    ax.set_ylim(6.0, -1.3)
    h = [Line2D([], [], marker="o", ls="none", ms=3.4, mfc=SURF, mec=INK2), Line2D([], [], marker="o", ls="none", ms=3.4,
                                                                                 color=INK2)]
    ax.legend(h, ["expansion", "compression"], loc="center right", frameon=False, fontsize=6, handletextpad=0.1,
              bbox_to_anchor=(1.02, 0.66))
    ax.set_xticks([5, 10, 20, 50, 100]); ax.set_xticklabels(["5", "10", "20", "50", "100"])
    ax.minorticks_off()
    tag(ax, "c", x=-0.3)
    NUM["elastic"] = {c: {k: {q: cmp[c][k][q] for q in ("C11", "C22", "C33", "C44", "C55", "C66", "K", "G", "E", "nu",
                                                        "B_c", "B_e", "tc_ratio")}
                          | {"vol_vs_cif": round(100 * (V_RELAXED[c][k] / V_CIF[c] - 1), 2)} for k in models}
                      for c in cmp}
    NUM["elastic_exp"] = exp
    NUM["latt_tight"] = {c: E[c]["models"]["uma_omc"].get("lattice_energy") for c in E}
    save(fig, "fig3_elastic")


# ---------------------------------------------------------------- figure 4: interfaces and pull-off
def strained_rows():
    t = (HERE.parents[1] / "crystal_builder_showcase.html").read_text(encoding="utf-8")
    m = re.search(r'id="sp-data">(.*?)</script>', t, re.S)
    return json.loads(m.group(1).replace("<\\/", "</"))


def fig4():
    fig = plt.figure(figsize=(W2, 2.05))
    axs = [fig.add_axes([0.06, 0.17, 0.19, 0.76]), fig.add_axes([0.445, 0.17, 0.165, 0.76]),
           fig.add_axes([0.675, 0.17, 0.325, 0.76])]
    # (a) face-pair screen: strain vs fraction of anthracene sites lined up with a C=C
    ax = axs[0]
    NUM["pairs"] = {}
    for key, p in D["pairs9"].items():
        a, b = key.split("|")
        for kind, mk in (("least", "o"), ("aligned", "s")):
            q = p["picks"].get(kind)
            if not q or not q["n_sites"]:
                continue
            fr = q["lined_up_best"] / q["n_sites"]
            rec = key == pib.REC
            ax.plot(100 * q["strain"], fr, mk, ms=4.2 if rec else 3.2, mfc=INK if rec else SURF, mec=INK, mew=0.7,
                    zorder=4 if rec else 3)
            NUM["pairs"].setdefault(key, {})[kind] = dict(area=round(q["area"]), strain=round(100 * q["strain"], 2),
                                                          lined=f"{q['lined_up_best']}/{q['n_sites']}")
        if key == pib.REC:
            q = p["picks"]["aligned"]
            ax.annotate("recommended\n" + r"(1 1 0) | (1 0 0) T2", (100 * q["strain"], q["lined_up_best"] / q["n_sites"]),
                        xytext=(1.45, 0.545), fontsize=5.8, ha="left", arrowprops=dict(arrowstyle="-", lw=0.5, color=INK2))
    ax.set_xlabel("max. interface strain (%)"); ax.set_ylabel("anthracene sites lined up")
    ax.set_xlim(0, 3.1); ax.set_ylim(-0.03, 0.75)
    h = [Line2D([], [], marker="o", ls="none", ms=3.2, mfc=SURF, mec=INK), Line2D([], [], marker="s", ls="none", ms=3.2,
                                                                                mfc=SURF, mec=INK)]
    ax.legend(h, ["least-strained cell", "Diels–Alder pick"], loc="upper left", frameon=False, fontsize=5.8,
              handletextpad=0.1, borderaxespad=0.1)
    tag(ax, "a", x=-0.24)
    # (b) strain effect on single-molecule pull-off (strained slabs)
    ax = axs[1]
    sp = strained_rows()
    order = {"Recommended pair, shared": 0, "Recommended pair, all on this side": 1, "High-strain pair, shared": 2,
             "High-strain pair, all on this side": 3, "+2 % biaxial": 4, "−2 % biaxial": 5}
    rows = sorted(sp["rows"], key=lambda r: (r["code"] != "ANTCEN", r["face"], order.get(r["state"], 9)))
    short = {"Recommended pair, shared": "rec., shared", "Recommended pair, all on this side": "rec., full",
             "High-strain pair, shared": "high, shared", "High-strain pair, all on this side": "high, full",
             "+2 % biaxial": "+2% biaxial", "−2 % biaxial": "−2% biaxial"}
    ax.axvspan(-1.5, 1.5, color="#f0f0f0", lw=0, zorder=0)
    ax.axvline(0, color=INK, lw=0.6, zorder=1)
    yl = []
    for i, r in enumerate(rows):
        c = SPC[r["code"]]
        ax.scatter(r["dad"], [i] * len(r["dad"]), s=9, color=c, edgecolor=SURF, lw=0.3, zorder=3)
        ax.scatter(r["dvert"], [i] * len(r["dvert"]), s=7, marker="D", facecolor=SURF, edgecolor=c, lw=0.5, zorder=2)
        face = r["face"].replace("(2 0 −1)", r"(2 0 $\bar{1}$)")
        yl.append(f"{'ANT' if r['code'] == 'ANTCEN' else 'MA'} {face}, {short.get(r['state'], r['state'])}")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(yl, fontsize=5.4); ax.invert_yaxis()
    ax.tick_params(axis="y", length=0); ax.grid(axis="y", visible=False)
    ax.set_xlim(-13.5, 7.5); ax.set_xlabel(r"pull-off shift, strained $-$ unstrained (kJ mol$^{-1}$)")
    h = [Line2D([], [], marker="o", ls="none", ms=3, color=INK2), Line2D([], [], marker="D", ls="none", ms=2.6, mfc=SURF,
                                                                           mec=INK2)]
    ax.legend(h, ["adiabatic", "vertical"], loc="lower left", frameon=False, fontsize=5.6, handletextpad=0.05,
              borderaxespad=0.1)
    NUM["strained"] = [(r["code"], r["face"], r["state"], r["principal"], r["dad"], r["dvert"]) for r in rows]
    tag(ax, "b", x=-1.0, y=1.0)
    # (c) amorphous vs crystal-face pull-off
    ax = axs[2]
    groups = [("blob", "anthracene", "blob", False), ("mixed\nblob", "anthracene", "blob", True),
              ("slab", "anthracene", "slab", False), ("mixed\nslab", "anthracene", "slab", True),
              ("blob", "maleic_anhydride", "blob", False), ("mixed\nblob", "maleic_anhydride", "blob", True),
              ("slab", "maleic_anhydride", "slab", False), ("mixed\nslab", "maleic_anhydride", "slab", True)]
    xs = [0, 1.1, 2.2, 3.3, 6.2, 7.3, 8.4, 9.5]; xc = {"anthracene": 4.6, "maleic_anhydride": 10.8}
    col = {"anthracene": ANT, "maleic_anhydride": MAL}
    rng = np.random.default_rng(3)
    NUM["amorphous"] = {}
    for (lab, sp_, g, mx), x in zip(groups, xs):
        v = np.array([r["adiabatic_reinserted_kJ_mol"] for r in pa.sel(sp_, g, mx, "corrected")])
        ax.scatter(x + rng.uniform(-0.17, 0.17, len(v)), v, s=4, color=col[sp_], edgecolor="none", alpha=0.75, zorder=3,
                   marker="D" if mx else "o")
        ax.plot([x - 0.3, x + 0.3], [v.mean()] * 2, color=INK, lw=1.1, zorder=4, solid_capstyle="butt")
        NUM["amorphous"][f"{sp_} {lab.replace(chr(10), ' ')}"] = dict(n=int(len(v)), mean=round(float(v.mean()), 1),
                                                                      sd=round(float(v.std(ddof=1)), 1))
    for sp_, (x0, x1) in {"anthracene": (-0.5, 5.1), "maleic_anhydride": (5.7, 11.3)}.items():
        ax.plot([x0, x1], [pa.LATT[sp_]] * 2, ls=(0, (3, 2)), color=col[sp_], lw=0.8, zorder=2)
        for e in sorted({round(s[2], 1) for s in pa.FACES[sp_]}):
            ax.plot([xc[sp_] - 0.2, xc[sp_] + 0.2], [e, e], color=INK, lw=0.8, zorder=3, solid_capstyle="butt")
    ax.set_xticks(xs + [xc["anthracene"], xc["maleic_anhydride"]])
    ax.set_xticklabels([g[0] for g in groups] + ["crystal\nfaces"] * 2, fontsize=5.3)
    ax.tick_params(axis="x", length=0, pad=1); ax.grid(axis="x", visible=False)
    ax.text(2.2, 192, "anthracene", ha="center", fontsize=6.5, color=ANT, fontweight="bold")
    ax.text(8.5, 192, "maleic anhydride", ha="center", fontsize=6.5, color=MAL, fontweight="bold")
    ax.set_ylim(0, 200); ax.set_xlim(-0.6, 11.4); ax.set_ylabel(r"relaxed pull-off energy (kJ mol$^{-1}$)")
    tag(ax, "c", x=-0.16)
    save(fig, "fig4_interfaces")


if __name__ == "__main__":
    which = sys.argv[1:] or ["1", "2", "3", "4"]
    for w in which:
        {"1": fig1, "2": fig2, "3": fig3, "4": fig4}[w]()
    p = OUT / "numbers.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old.update(NUM)
    p.write_text(json.dumps(old, indent=1, default=str))
    print("numbers ->", p)
