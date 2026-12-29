"""Poster figures for the anthracene elastic constants (UMA-omc, UMA-omol, MACE-OMOL), from the JSON embedded in
reports/uma_elastic_results.html and, for the loosely relaxed UMA-omc cell, reports/crystal_builder_showcase.html.

    C:/Users/nicho/anaconda3/envs/mlip_uma/python.exe reports/builders/mlip_gpu_poster/poster_elastic.py

Writes 6_elastic_vs_experiment, 7_anthracene_softness, 8_two_anthracene_cells (PNG 300 dpi + SVG) to
reports/poster_figures/. Every number is read from the pages' data; nothing is typed in by hand.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import plt, np, save, INK, INK2, GRID, SURF   # also applies the rcParams

from ase import Atoms
from structure_draw import draw_structure          # ball-and-stick with bonds (shared helper)

REPORTS = Path(__file__).resolve().parents[1].parent
MODELS = ["uma_omc", "uma_omol", "mace_omol"]
MCOL = {"uma_omc": "#257de0", "uma_omol": "#00b894", "mace_omol": "#f47230"}
EV_KJ = 96.485                     # kJ/mol per eV (the showcase page's own conversion)


def page_json(path, script_id):
    """The JSON in <script id=script_id type=application/json> of an HTML report (attribute order either way)."""
    text = path.read_text(encoding="utf8")
    m = re.search(r'<script[^>]*id="%s"[^>]*>(.*?)</script>' % script_id, text, re.S)
    return json.loads(m.group(1))


EL = page_json(REPORTS / "uma_elastic_results.html", "data")["ANTCEN"]
CMP = {r["key"]: r for r in EL["compare"]["models"]}
EXP = EL["compare"]["experiment"]
LAB = {k: CMP[k]["label"] for k in MODELS}


def foot(fig, text, y=-0.04):
    fig.text(0.01, y, text, fontsize=12, color=INK2, ha="left", va="top")


def unit_cell(ax, key="uma_omc", rotation="-90x,0y,0z"):
    """The relaxed cell of one model, molecules drawn whole (atoms may sit outside the box)."""
    m = EL["models"][key]
    atoms = Atoms(symbols=m["els"], positions=m["pos"], cell=m["cell"], pbc=True)
    draw_structure(ax, atoms, rotation=rotation, cell=True)
    return atoms


# ---------------------------------------------------------------- 6. elastic constants against experiment
def fig_elastic_vs_experiment():
    normal, shear = ["C11", "C22", "C33"], ["C44", "C55", "C66"]
    fig = plt.figure(figsize=(17.5, 6.4))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.05, 1.35, 1.35, 1.0], wspace=0.42)
    axs = fig.add_subplot(gs[0]); ax_n = fig.add_subplot(gs[1]); ax_s = fig.add_subplot(gs[2])
    ax_v = fig.add_subplot(gs[3])

    unit_cell(axs, rotation="-90x,0y,0z")
    axs.set_title("UMA-omc cell", fontsize=16)
    axs.text(0.5, -0.04, "viewed down b; molecules drawn whole", transform=axs.transAxes, ha="center", va="top", fontsize=13, color=INK2)

    off = {"uma_omc": -0.22, "uma_omol": 0.0, "mace_omol": 0.22}
    for ax, comps, title, ylim in ((ax_n, normal, "Normal stiffness", (0, 65)), (ax_s, shear, "Shear stiffness", (0, 11))):
        x = np.arange(len(comps))
        for k in MODELS:
            v = [CMP[k][c] for c in comps]
            ax.bar(x + off[k], v, 0.22, color=MCOL[k], edgecolor=SURF, linewidth=2, zorder=2)
        ex = [(i, EXP[c]) for i, c in enumerate(comps) if c in EXP]
        if ex:
            ax.plot(*zip(*ex), "o", ms=13, mfc="none", mec="black", mew=2.4, zorder=4, ls="none")
        ax.set_xticks(x); ax.set_xticklabels([f"C$_{{{c[1:]}}}$" for c in comps], fontsize=16, color=INK)
        ax.tick_params(axis="x", length=0); ax.grid(axis="x", visible=False)
        ax.set_ylim(*ylim); ax.set_ylabel("GPa"); ax.set_title(title)
    # headline number on the C11 group
    c11 = CMP["uma_omc"]["C11"]
    ax_n.annotate(f"{c11:.1f}", (off["uma_omc"], c11), xytext=(0, 5), textcoords="offset points", ha="center",
                  fontsize=14, fontweight="bold")
    ax_n.annotate(f"{EXP['C11']:g}", (0, EXP["C11"]), xytext=(17, -5), textcoords="offset points", ha="left",
                  fontsize=14, color=INK)
    # one row of series labels under the title (shared by both stiffness panels)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="s", ls="none", ms=13, color=MCOL[k], mec=SURF) for k in MODELS]
    h.append(Line2D([], [], marker="o", ls="none", ms=13, mfc="none", mec="black", mew=2.2))
    leg = fig.legend(h, [LAB[k] for k in MODELS] + ["experiment (room T)"], loc="lower left", ncol=4, frameon=False,
                     bbox_to_anchor=(0.30, 0.93), fontsize=15, handletextpad=0.3, columnspacing=1.6)
    for t in leg.get_texts():
        t.set_fontweight("bold")

    # companion: cell volume against the CIF
    y = np.arange(len(MODELS))[::-1]
    vols = [CMP[k]["vol_vs_cif"] for k in MODELS]
    ax_v.barh(y, vols, 0.6, color=[MCOL[k] for k in MODELS], edgecolor=SURF, linewidth=2, zorder=2)
    for yy, v, k in zip(y, vols, MODELS):
        ax_v.text(v - 0.3, yy, f"{v:.2f} %", ha="right", va="center", fontsize=14, color=INK)
        ax_v.text(-16.8, yy + 0.36, LAB[k], ha="left", va="bottom", fontsize=14, color=INK, fontweight="bold")
    ax_v.axvline(0, color=INK2, lw=1.2)
    ax_v.set_yticks([]); ax_v.set_ylim(-0.5, 2.85)
    ax_v.tick_params(axis="y", length=0); ax_v.grid(axis="y", visible=False)
    ax_v.spines["left"].set_visible(False)
    ax_v.set_xlim(-17, 0.8); ax_v.set_xticks([-15, -10, -5, 0])
    ax_v.set_xlabel("cell volume vs CIF (%)"); ax_v.set_title("Cell volume")

    r = c11 / EXP["C11"]
    fig.suptitle(f"UMA-omc gets the volume closest, yet anthracene comes out {r:.0f}× too stiff (C$_{{11}}$)",
                 x=0.01, ha="left", fontsize=19, fontweight="bold", y=1.09)
    foot(fig, "Static 0 K relaxed-ion constants (±0.5 % strain) against one room-temperature "
              "ultrasonic set (C11–C55; no C66 measured).\nExperimental axes may not match this frame (x ∥ a, y ∥ b, "
              "z ∥ c*). Volume relative to the room-temperature CIF cell; 0 K cells are expected to be a few % smaller.",
         y=0.0)
    save(fig, "6_elastic_vs_experiment")


# ---------------------------------------------------------------- 7. UMA-omc makes anthracene rubber-like
def fig_softness():
    fig, (ax, ax_b) = plt.subplots(1, 2, figsize=(14.5, 6.2), gridspec_kw={"wspace": 0.3, "width_ratios": [1.25, 1]})
    style = {"uma_omc": ("-o", None), "uma_omol": ("-s", None), "mace_omol": ("--D", None)}
    for k in MODELS:
        e = CMP[k]["eos"]
        ax.plot([p["dv"] for p in e], [p["de"] for p in e], style[k][0], color=MCOL[k], lw=2.5, ms=9, mec=SURF,
                mew=2, zorder=3 if k == "uma_omc" else 2)
    lab = dict(fontsize=15, fontweight="bold", textcoords="offset points")
    e = CMP["uma_omc"]["eos"]
    ax.annotate(LAB["uma_omc"], (e[0]["dv"], e[0]["de"]), xytext=(14, -4), ha="left", va="center", **lab)
    eo, em = CMP["uma_omol"]["eos"], CMP["mace_omol"]["eos"]
    ax.annotate(f"{LAB['uma_omol']}, {LAB['mace_omol']}", (eo[1]["dv"], eo[1]["de"]), xytext=(-1.95, -2.6),
                textcoords="data", ha="left", va="center", fontsize=15, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=1.2))
    ax.annotate("steep on compression,\nnearly flat on expansion", (e[-1]["dv"], e[-1]["de"]), xytext=(-10, 110),
                textcoords="offset points", ha="right", va="bottom", fontsize=14, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=1.2))
    ax.set_xlabel("volume change from each model's minimum (%)")
    ax.set_ylabel("E − E$_0$ (meV / molecule)")
    ax.set_xticks([-2, -1, 0, 1, 2]); ax.set_ylim(-4.2, 29)
    ax.set_title("Energy against volume")

    # paired bars: local bulk modulus on compression vs expansion
    x = np.arange(len(MODELS)); w = 0.36
    bc = [CMP[k]["B_c"] for k in MODELS]; be = [CMP[k]["B_e"] for k in MODELS]
    ax_b.bar(x - w / 2 - 0.01, bc, w, color=[MCOL[k] for k in MODELS], edgecolor=SURF, linewidth=2, zorder=2)
    ax_b.bar(x + w / 2 + 0.01, be, w, color=SURF, edgecolor=[MCOL[k] for k in MODELS], linewidth=2.5, hatch="///",
             zorder=2)
    for xx, c, ee in zip(x, bc, be):
        ax_b.text(xx - w / 2, c + 2, f"{c:.0f}", ha="center", fontsize=14, fontweight="bold")
        ax_b.text(xx + w / 2, ee + 2, f"{ee:.1f}", ha="center", fontsize=14)
    ax_b.text(x[0] - w / 2, bc[0] + 13, "compress", ha="center", fontsize=13, color=INK2)
    ax_b.text(x[0] + w / 2 + 0.06, be[0] + 13, "expand", ha="center", fontsize=13, color=INK2)
    # Poisson ratio and K/G under each group
    for xx, k in zip(x, MODELS):
        r = CMP[k]
        ax_b.text(xx, -0.11, f"ν = {r['nu']:.2f}\nK/G = {r['K'] / r['G']:.1f}", transform=ax_b.get_xaxis_transform(),
                  ha="center", va="top", fontsize=14, color=INK, fontweight="bold" if k == "uma_omc" else "normal")
    ax_b.set_xticks(x); ax_b.set_xticklabels([LAB[k] for k in MODELS], fontsize=14, color=INK, fontweight="bold")
    ax_b.tick_params(axis="x", length=0); ax_b.grid(axis="x", visible=False)
    ax_b.set_ylim(0, 135); ax_b.set_ylabel("local bulk modulus (GPa)")
    ax_b.set_title("Bulk modulus, ±2 % volume")

    o = CMP["uma_omc"]
    fig.suptitle(f"UMA-omc makes anthracene nearly rubber-like: ν = {o['nu']:.2f}, K/G = {o['K'] / o['G']:.0f}",
                 x=0.01, ha="left", fontsize=19, fontweight="bold", y=1.04)
    c = EL["models"]["uma_omc"]["checks"]
    foot(fig, f"Static 0 K, anthracene. ν and K/G are Hill averages of each relaxed C. UMA-omc numerical checks pass: "
              f"stress = −dE/dε to {1000 * c['A']:.1f} MPa, 2×2×2 supercell,\nrattled re-relaxation, all strained cells "
              f"converged (supercell and rattle tests run for UMA-omc only). The softness is the model's physics, "
              f"not a numerical artifact.", y=-0.1)
    save(fig, "7_anthracene_softness")


# ---------------------------------------------------------------- 8. two relaxations of the same UMA-omc cell
def fig_two_cells():
    sc = page_json(REPORTS / "crystal_builder_showcase.html", "data")["crystals"]["ANTCEN"]
    bulk, le_loose = sc["uma"]["bulk"], sc["uma"]["lattice_energy"]["lattice_energy_kJ_mol"]
    tight = EL["models"]["uma_omc"]
    v_cif = sc["summary"]["volume"]
    # loose cell relative to the tight minimum; energy from the lattice-energy difference (same UMA-omc gas molecule)
    dv_loose = 100 * (bulk["volume"] / tight["V"] - 1)
    de_loose = 1000 * (le_loose - tight["lattice_energy"]) / EV_KJ          # meV / molecule
    dv_cif = 100 * (v_cif / tight["V"] - 1)

    fig, ax = plt.subplots(figsize=(10, 6))
    e = CMP["uma_omc"]["eos"]
    ax.plot([p["dv"] for p in e], [p["de"] for p in e], "-o", color=MCOL["uma_omc"], lw=2.5, ms=9, mec=SURF, mew=2,
            zorder=3)
    ax.axvline(dv_cif, color=INK2, lw=1.2, ls="--", zorder=1)
    ax.text(dv_cif - 0.08, -0.9, "CIF volume", ha="right", va="bottom", fontsize=13, color=INK2)
    ax.plot([0], [0], "o", ms=16, mfc=SURF, mec="black", mew=2.5, zorder=4)
    ax.plot([dv_loose], [de_loose], "D", ms=13, color=MCOL["uma_omc"], mec="black", mew=2, zorder=4)
    ax.annotate(f"tight: fmax {tight['fmax']} eV/Å\nΔV {tight['vol_change']:+.2f} % vs CIF\n"
                f"E$_{{latt}}$ {tight['lattice_energy']:.2f} kJ/mol", (0, 0), xytext=(30, 90),
                textcoords="offset points", ha="left", va="bottom", fontsize=14,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=1.2))
    ax.annotate(f"loose: {bulk['steps']} steps\nΔV {bulk['volume_change_pct']:+.2f} % vs CIF\n"
                f"E$_{{latt}}$ {le_loose:.2f} kJ/mol", (dv_loose, de_loose), xytext=(-20, 70),
                textcoords="offset points", ha="right", va="bottom", fontsize=14,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=1.2))
    ax.text(0.20, 0.97, f"{dv_loose:.1f} % more volume\ncosts only {de_loose:.1f} meV/molecule",
            transform=ax.transAxes, ha="left", va="top", fontsize=15, fontweight="bold")
    ax.set_xlim(-2.4, 5.2); ax.set_ylim(-1.5, 28)
    ax.set_xlabel("volume change from the tight UMA-omc minimum (%)")
    ax.set_ylabel("E − E$_0$ (meV / molecule)")
    ax.set_title("Two UMA-omc relaxations of anthracene, 4 % apart in volume")
    foot(fig, "Curve: isotropic ±2 % scan about the tight minimum. Loose cell: separate relaxation (shape also free); "
              "its energy is the lattice-energy\ndifference, assuming the same gas-molecule reference. "
              "CIF volume from the crystal-builder page.", y=-0.03)
    save(fig, "8_two_anthracene_cells")


if __name__ == "__main__":
    fig_elastic_vs_experiment(); fig_softness(); fig_two_cells()
