"""Poster figures for single molecules pulled off amorphous (UMA-omc melt-quenched) blobs and slabs.

    C:/Users/nicho/anaconda3/envs/mlip_uma/python.exe reports/builders/mlip_gpu_poster/poster_amorphous.py

Data: the JSON embedded in reports/amorphous_pull_off.html (built by reports/builders/amorphous_pull_off/assemble.py)
and the crystal-face removal sites embedded in reports/crystal_builder_showcase.html. Production runs only (pilot 2's
slab is porous). Status rules follow the amorphous page: corrected = reinsert_ok and adiabatic_reinserted present
(that value is the relaxed energy); collapsed = reinsertion present but not ok (no relaxed value; vertical is valid).
Statistics: mean and population sd (as on the page).
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import plt, np, save, INK, INK2, GRID, SURF   # also applies the rcParams

from ase import Atoms
from structure_draw import draw_structure

REPORTS = Path(__file__).resolve().parents[2]
ANT, MAL = "#257de0", "#f47230"
SPC = {"anthracene": ANT, "maleic_anhydride": MAL}
SPN = {"anthracene": "anthracene", "maleic_anhydride": "maleic anhydride"}
KJ_PER_EV = 96.485332


# ---------------------------------------------------------------- data
def load_amorphous():
    t = (REPORTS / "amorphous_pull_off.html").read_text(encoding="utf-8")
    blob = re.search(r'<script type="application/json" id="data">(.*?)</script>', t, re.S).group(1)
    D = json.loads(blob.replace("<\\/", "</"))
    latt = {k: float(v) for k, v in re.findall(r"(\w+): ([\d.]+)", re.search(r"const LATT = \{([^}]*)\}", t).group(1))}
    return D, latt


def load_crystal_faces():
    """Single-molecule removal sites on crystal faces: {species: [(hkl, termination, adiabatic kJ/mol), ...]}.
    The 10 MB page is read as text and only the removal_sites object is decoded."""
    t = (REPORTS / "crystal_builder_showcase.html").read_text(encoding="utf-8")
    i = t.index('removal_sites":') + len('removal_sites":')
    obj, _ = json.JSONDecoder().raw_decode(t, i)
    name = {"ANTCEN": "anthracene", "MLEICA": "maleic_anhydride"}
    out, latt_eV = {}, {}
    for code, faces in obj.items():
        for f in faces:
            for s in f["sites"]:
                out.setdefault(name[code], []).append((tuple(f["hkl"]), f["termination"], s["adiabatic_kJ_mol"]))
                latt_eV[name[code]] = s["lattice_energy_eV"]
    return out, latt_eV


D, LATT = load_amorphous()
FACES, FACE_LATT_EV = load_crystal_faces()


def production_rows():
    rows = []
    for tag, r in D.items():
        if r["series"] != "production":
            continue
        for p in r.get("pull_off", []):
            has = "reinsert_ok" in p
            ok = has and p["reinsert_ok"] and p.get("adiabatic_reinserted_kJ_mol") is not None
            status = ("corrected" if ok else "collapsed") if has else "none"
            rows.append(dict(p, tag=tag, geometry=r["geometry"], mixed=bool(r["ant"] and r["mal"]), status=status))
    return rows


ROWS = production_rows()
PROD = {t: r for t, r in D.items() if r["series"] == "production"}
GROUPS = [   # (label, species, geometry, mixed); figure 9 adds the species name under each block
    ("blob", "anthracene", "blob", False), ("mixed\nblob", "anthracene", "blob", True),
    ("slab", "anthracene", "slab", False), ("mixed\nslab", "anthracene", "slab", True),
    ("blob", "maleic_anhydride", "blob", False), ("mixed\nblob", "maleic_anhydride", "blob", True),
    ("slab", "maleic_anhydride", "slab", False), ("mixed\nslab", "maleic_anhydride", "slab", True),
]


def sel(sp, geom, mixed, status=None):
    return [r for r in ROWS if r["species"] == sp and r["geometry"] == geom and r["mixed"] == mixed
            and (status is None or r["status"] == status)]


def to_atoms(stage, pbc=None):
    a = Atoms(stage["els"], positions=stage["pos"])
    if stage.get("cell"):
        a.cell = stage["cell"]
        a.pbc = stage["pbc"] if pbc is None else pbc
    a.arrays["mol_id"] = np.array(stage["mol"])
    return make_whole(a)


def make_whole(a):
    """Bonds are drawn from plain distances, so each molecule must be whole: in periodic directions, put every
    atom at its minimum image relative to the first atom of its molecule (no-op for the non-periodic blobs)."""
    if not a.pbc.any():
        return a
    cell, inv = a.cell.array, np.linalg.inv(a.cell.array)
    mol = a.arrays["mol_id"]
    for m in np.unique(mol):
        ix = np.where(mol == m)[0]
        f = (a.positions[ix] - a.positions[ix[0]]) @ inv
        a.positions[ix] -= (np.round(f) * a.pbc) @ cell
    return a


def report_stats():
    print(f"production sites: {len(ROWS)}  corrected {sum(r['status'] == 'corrected' for r in ROWS)}  "
          f"collapsed {sum(r['status'] == 'collapsed' for r in ROWS)}  detached (already removed) "
          f"{sum(len(r.get('detached', [])) for r in PROD.values())}")
    for lab, sp, g, mx in GROUPS:
        v = np.array([r["adiabatic_reinserted_kJ_mol"] for r in sel(sp, g, mx, "corrected")])
        runs = len({r["tag"] for r in sel(sp, g, mx)})
        print(f"  {sp + ' ' + lab.replace(chr(10), ' '):32s} runs {runs}  n {len(v):3d}  mean {v.mean():6.1f}  sd {v.std():5.1f} "
              f"(sample sd {v.std(ddof=1):5.1f})  range {v.min():.1f}-{v.max():.1f}  collapsed {len(sel(sp, g, mx, 'collapsed'))}")
    b = np.array([r["basin_shift_kJ_mol"] for r in ROWS if r["status"] == "corrected"])
    print(f"basin shift: n {len(b)}, below -0.5: {(b < -0.5).sum()}, most negative {b.min():.1f}, max {b.max():.1f}")
    for sp, v in FACES.items():
        a = [x[2] for x in v]
        print(f"crystal faces {sp}: {len(a)} sites, adiabatic {min(a):.1f}-{max(a):.1f}; "
              f"page |E_latt| {LATT[sp]:.2f}, showcase lattice_energy {-FACE_LATT_EV[sp] * KJ_PER_EV:.2f} kJ/mol")


# ---------------------------------------------------------------- 9. glass vs crystal
def fig_glass_vs_crystal():
    fig = plt.figure(figsize=(21, 7.8))
    gs = fig.add_gridspec(2, 2, width_ratios=[3.7, 1], height_ratios=[1, 1], wspace=0.05, hspace=0.24)
    ax = fig.add_subplot(gs[:, 0])

    # x positions: anthracene groups, crystal ticks, gap, maleic anhydride groups, crystal ticks
    xs = [0, 1, 2, 3, 5.4, 6.4, 7.4, 8.4]
    xc = {"anthracene": 3.95, "maleic_anhydride": 9.35}
    rng = np.random.default_rng(3)
    for (lab, sp, g, mx), x in zip(GROUPS, xs):
        v = np.array([r["adiabatic_reinserted_kJ_mol"] for r in sel(sp, g, mx, "corrected")])
        vp = ax.violinplot(v, [x], widths=0.78, showextrema=False, bw_method=0.35) if len(v) >= 10 else {"bodies": []}
        for b in vp["bodies"]:                                # no outline for a handful of points
            b.set_facecolor(SPC[sp]); b.set_edgecolor("none"); b.set_alpha(0.22 if mx else 0.32)
        ax.scatter(x + rng.uniform(-0.16, 0.16, len(v)), v, s=46, color=SPC[sp], edgecolors=SURF, linewidths=0.9,
                   zorder=3, marker="D" if mx else "o")
        ax.plot([x - 0.27, x + 0.27], [v.mean()] * 2, color=INK, lw=2.5, zorder=4, solid_capstyle="butt")
        ax.text(x, 203, f"n = {len(v)}\n{v.mean():.0f} ± {v.std():.0f}", ha="center", va="top", fontsize=13, color=INK,
                linespacing=1.25)
    # crystal references: dashed |E_latt| across the species' block, ticks for each crystal-face removal site
    for sp, (x0, x1) in {"anthracene": (-0.5, 4.35), "maleic_anhydride": (4.5, 9.75)}.items():
        ax.plot([x0, x1], [LATT[sp]] * 2, ls=(0, (5, 4)), color=SPC[sp], lw=2, zorder=2)
        for e in sorted({round(s[2], 1) for s in FACES[sp]}):
            ax.plot([xc[sp] - 0.2, xc[sp] + 0.2], [e, e], color=INK, lw=2, zorder=3, solid_capstyle="butt")
        a = [s[2] for s in FACES[sp]]
        ax.text(xc[sp], 203, f"{len(a)} sites\n{min(a):.0f}–{max(a):.0f}", ha="center", va="top", fontsize=13,
                color=INK2, linespacing=1.25)
    ax.text(-0.45, LATT["anthracene"] + 2.5, f"|E$_{{latt}}$| {LATT['anthracene']:.0f}", fontsize=13, color=INK, va="bottom")
    ax.text(4.72, LATT["maleic_anhydride"] + 2.5, f"|E$_{{latt}}$|\n{LATT['maleic_anhydride']:.0f}", fontsize=13, color=INK,
            va="bottom", ha="center", linespacing=1.1)
    ax.set_xticks(xs + [xc["anthracene"], xc["maleic_anhydride"]])
    ax.set_xticklabels([g[0] for g in GROUPS] + ["crystal\nfaces", "crystal\nfaces"], fontsize=13.5, color=INK)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.set_xlim(-0.55, 9.8); ax.set_ylim(0, 205)
    for sp, x in {"anthracene": 1.975, "maleic_anhydride": 7.375}.items():
        ax.text(x, -0.11, SPN[sp], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=15,
                fontweight="bold", color=INK)
    ax.set_ylabel("relaxed pull-off energy (kJ/mol)")
    ax.set_title("A glass holds a molecule more weakly than a crystal face")

    # structures: one production mixed blob, one maleic anhydride slab (side view with the periodic cell)
    axb = fig.add_subplot(gs[0, 1]); axs = fig.add_subplot(gs[1, 1])
    blob = to_atoms(PROD["production: blob_ant12_mal24_s1"]["stages"]["quenched"])
    blob.positions -= blob.get_center_of_mass()
    draw_structure(axb, blob, rotation="15x,20y,0z")
    axb.set_axis_off()
    axb.set_title("mixed blob, 12 + 24 molecules", fontsize=14, fontweight="normal", loc="center", pad=4)
    slab = to_atoms(PROD["production: slab_mal48_s0"]["stages"]["slab"])
    draw_structure(axs, slab, rotation="-90x", cell=True)
    axs.set_axis_off()
    axs.set_title("maleic anhydride slab, 48\nmolecules (side view)", fontsize=14, fontweight="normal", loc="center", pad=4)

    ncol = sum(r["status"] == "collapsed" for r in ROWS)
    nblob = {len({t for t, r in PROD.items() if r["geometry"] == "blob" and (r["ant"], r["mal"]) == c})
             for c in {(r["ant"], r["mal"]) for r in PROD.values() if r["geometry"] == "blob"}}
    nslab = {len({t for t, r in PROD.items() if r["geometry"] == "slab" and (r["ant"], r["mal"]) == c})
             for c in {(r["ant"], r["mal"]) for r in PROD.values() if r["geometry"] == "slab"}}
    fig.text(0.125, -0.05,
             f"UMA-omc. Production runs: {max(nblob)} seeds per blob composition, {max(nslab)} per slab composition; mixed = "
             f"1 anthracene : 2 maleic anhydride (diamonds). {ncol} collapsed sites excluded (no relaxed value).\n"
             f"Dashed: crystal |E$_{{latt}}$|. Black ticks: adiabatic single-molecule removal from crystal faces. Bar: mean; "
             f"numbers: mean ± sd (kJ/mol).",
             fontsize=12, color=INK2, va="top")
    save(fig, "9_glass_vs_crystal_pull_off")


# ---------------------------------------------------------------- 10. the glass rearranges
def fig_glass_rearranges():
    fig = plt.figure(figsize=(18, 6.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 0.8], wspace=0.3)
    ax = fig.add_subplot(gs[0])
    for sp in SPC:
        ok = [r for r in ROWS if r["species"] == sp and r["status"] == "corrected"]
        bad = [r for r in ROWS if r["species"] == sp and r["status"] == "collapsed"]
        ax.scatter([100 * r["exposure"] for r in ok], [r["vertical_kJ_mol"] for r in ok], s=60, color=SPC[sp],
                   edgecolors=SURF, linewidths=1, zorder=3, alpha=0.85)
        ax.scatter([100 * r["exposure"] for r in bad], [r["vertical_kJ_mol"] for r in bad], s=80, color=SPC[sp],
                   marker="x", linewidths=2.4, zorder=4)
    dot = plt.Line2D([], [], ls="none", marker="o", ms=8, color=INK2)
    cross = plt.Line2D([], [], ls="none", marker="x", ms=9, mew=2.4, color=INK2)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in SPC.values()] + [dot, cross],
              ["anthracene", "maleic anhydride", "relaxed value corrected", "hole collapsed"], loc="upper right",
              frameon=False, fontsize=13, handlelength=1.0, borderaxespad=0.1)
    ax.set_xlabel("exposure (% of isolated molecule's surface)")
    ax.set_ylabel("vertical pull-off energy (kJ/mol)")
    ax.set_xlim(0, None); ax.set_ylim(0, 195)
    ax.set_title("Buried sites collapse")

    ax = fig.add_subplot(gs[1])
    corr = [r for r in ROWS if r["status"] == "corrected"]
    b = np.array([r["basin_shift_kJ_mol"] for r in corr])
    edges = np.arange(-105.5, 9.5, 5.0)
    data = [[r["basin_shift_kJ_mol"] for r in corr if r["species"] == sp] for sp in SPC]
    ax.hist(data, bins=edges, stacked=True, color=list(SPC.values()), edgecolor=SURF, linewidth=1.2)
    ax.axvline(-0.5, color=INK, ls=(0, (5, 4)), lw=1.6)
    nlow = int((b < -0.5).sum())
    ax.text(-8, ax.get_ylim()[1] * 0.66, f"{nlow} of {len(b)} sites\nbelow −0.5 kJ/mol", ha="right", va="top",
            fontsize=14, color=INK)
    ax.annotate(f"most negative\n−{abs(b.min()):.0f} kJ/mol", (b.min(), 1.2), xytext=(b.min() + 4, 12), fontsize=13, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=1.2))
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in SPC.values()], ["anthracene", "maleic anhydride"],
              loc="upper left", frameon=False, fontsize=14, handlelength=1.0, borderaxespad=0.2)
    ax.set_xlim(-108, 8)
    ax.set_xlabel("basin shift: reinserted − original (kJ/mol)")
    ax.set_ylabel("sites")
    ax.grid(axis="x", visible=False)
    ax.set_title("Removal lets the glass relax")

    # render: intact blob with one collapsed-hole molecule highlighted (the data hold only the intact structure)
    axr = fig.add_subplot(gs[2])
    tag, mol = "production: blob_ant20_s1", 6
    row = next(r for r in ROWS if r["tag"] == tag and r["molecule"] == mol)
    a = to_atoms(PROD[tag]["stages"]["quenched"])
    a.positions -= a.get_center_of_mass()
    idx = a.arrays["mol_id"] == mol
    d = a[idx].get_center_of_mass(); d /= np.linalg.norm(d)
    a.rotate(d, (1.0, 0.0, 0.0))              # pulled molecule on the right-hand edge of the blob
    # cross-section: whole molecules whose centre lies within 6 A of the pulled molecule's depth
    z0, mol_ids = a[idx].get_center_of_mass()[2], a.arrays["mol_id"]
    keep = [m for m in np.unique(mol_ids) if abs(a[mol_ids == m].get_center_of_mass()[2] - z0) < 6.0]
    a = a[np.isin(mol_ids, keep)]
    idx = a.arrays["mol_id"] == mol
    draw_structure(axr, a, highlight=np.where(idx)[0])
    axr.set_axis_off()
    axr.set_title("a collapsed site (12 Å slice, intact)", fontsize=15, fontweight="bold", loc="center", pad=6)
    axr.text(0.5, -0.04, f"anthracene, exposure {100 * row['exposure']:.0f} %\nneighbours moved up to "
             f"{row['max_displacement_A']:.1f} Å into the hole", transform=axr.transAxes, ha="center", va="top",
             fontsize=13, color=INK)

    ncol = sum(r["status"] == "collapsed" for r in ROWS)
    fig.text(0.125, -0.06,
             f"UMA-omc, production blobs and slabs, {len(ROWS)} sites ({ncol} collapsed). Basin shift: intact energy after\n"
             f"putting the molecule back into the relaxed hole, minus the original; negative = the glass found a lower packing.",
             fontsize=12, color=INK2, va="top")
    save(fig, "10_glass_rearranges")


if __name__ == "__main__":
    report_stats()
    fig_glass_vs_crystal()
    fig_glass_rearranges()
