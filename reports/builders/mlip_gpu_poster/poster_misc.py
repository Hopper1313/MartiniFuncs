"""Poster figures 14-15: the gas-phase UMA Diels-Alder profile and the student's shear stress / model size.

    C:/Users/nicho/anaconda3/envs/mlip_uma/python.exe reports/builders/mlip_gpu_poster/poster_misc.py

14: UMA reference structures embedded in reports/anthracene_ma_pair_builder.html (JSON `builder-data`, `references`).
15: reports/builders/uma_distillation_summary/data/{acc,antma}.json (`shear`); parameter counts from the
    distillation page text (template.html), not from a data file.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import plt, np, save, INK, INK2, GRID, SURF, UMA, STU, DATA   # also applies the rcParams

from ase import Atoms
from ase.visualize.plot import plot_atoms

REPORTS = Path(__file__).resolve().parents[2]
EV_KCAL = 23.0605


# ---------------------------------------------------------------- 14. Diels-Alder energy profile
def builder_data():
    html = (REPORTS / "anthracene_ma_pair_builder.html").read_text(encoding="utf8")
    m = re.search(r'<script[^>]*id="builder-data"[^>]*>(.*?)</script>', html, re.S)
    return json.loads(m.group(1))


def frame(pos, axis_idx, up_from, up_to):
    """Rotate so x = axis_idx[0]->axis_idx[1] direction, y = up_from centroid -> up_to centroid (orthogonalised)."""
    pos = np.asarray(pos, float)
    x = pos[axis_idx[1]] - pos[axis_idx[0]]; x /= np.linalg.norm(x)
    y = pos[up_to].mean(0) - pos[up_from].mean(0); y -= y.dot(x) * x; y /= np.linalg.norm(y)
    z = np.cross(x, y)
    return (pos - pos[up_from].mean(0)) @ np.array([x, y, z]).T


def tilt(pos, rx=28.0, ry=-22.0):
    """Small tilt so the stacked rings read in 3-D: rotate about y then x (degrees)."""
    a, b = np.radians(ry), np.radians(rx)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return pos @ Ry.T @ Rx.T


def draw(ax, symbols, pos, bonds=(), span=(12.0, 9.5)):
    """plot_atoms with no extra rotation (pos already oriented); dashed forming bonds drawn on top."""
    from structure_draw import draw_structure
    atoms = Atoms(symbols, positions=pos)
    # forming bonds drawn dashed only while they are not yet bonds (the product's are ordinary sticks)
    long = [(i, j) for i, j in bonds if np.linalg.norm(pos[i] - pos[j]) > 1.7]
    draw_structure(ax, atoms, rotation="", extra_bonds=long, extra_style=dict(color=INK, lw=2.4, zorder=50))
    ax.set_xlim(-span[0] / 2, span[0] / 2); ax.set_ylim(-span[1] / 2, span[1] / 2)


def fig_diels_alder():
    D = builder_data()
    refs = {r["key"]: r for r in D["references"]}
    symbols = D["anthracene"]["symbols"] + D["anhydride"]["symbols"]
    nA = len(D["anthracene"]["symbols"])
    term, alk = D["termini"], D["alkene"]                 # anthracene C9/C10, maleic anhydride C=C (combined indices)
    anth, anh = list(range(nA)), list(range(nA, len(symbols)))

    E0 = refs["separated"]["energy"]
    order = ["separated", "reactant_complex", "transition_state", "product"]
    names = ["separated\nreactants", "reactant\ncomplex", "transition\nstate", "product"]
    E = {k: (refs[k]["energy"] - E0) * EV_KCAL for k in order}
    ec = refs["reactant_complex"]["energy"]
    print("energies vs separated (kcal/mol):", {k: round(v, 2) for k, v in E.items()})
    print(f"TS - complex: {refs['transition_state']['energy'] - ec:+.4f} eV = {(refs['transition_state']['energy'] - ec) * EV_KCAL:+.2f} kcal/mol")
    print(f"product - complex: {refs['product']['energy'] - ec:+.4f} eV = {(refs['product']['energy'] - ec) * EV_KCAL:+.2f} kcal/mol")
    print(f"product - TS: {(refs['product']['energy'] - refs['transition_state']['energy']) * EV_KCAL:+.2f} kcal/mol")

    # forming C...C: the two shortest anthracene-terminus / alkene-carbon distances (one per terminus)
    dist, pairs = {}, {}
    for k in order[1:]:
        P = np.array(refs[k]["positions"])
        dm = {(i, j): np.linalg.norm(P[i] - P[j]) for i in term for j in alk}
        a = (term[0], alk[0]), (term[1], alk[1]); b = (term[0], alk[1]), (term[1], alk[0])
        best = a if sum(dm[p] for p in a) < sum(dm[p] for p in b) else b
        pairs[k] = best; dist[k] = sorted(dm[p] for p in best)
        print(f"{k}: forming C...C = {dist[k][0]:.3f}, {dist[k][1]:.3f} A (page max_forming_distance {refs[k]['max_forming_distance']:.3f})")

    fig = plt.figure(figsize=(14, 9.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.55], hspace=0.02, wspace=0.0, left=0.08, right=0.98, top=0.93, bottom=0.14)
    ax = fig.add_subplot(gs[1, :])
    xs = np.arange(4); w = 0.30
    for x, k in zip(xs, order):
        ax.plot([x - w, x + w], [E[k], E[k]], color=INK, lw=4, solid_capstyle="butt", zorder=3)
    for (x1, k1), (x2, k2) in zip(zip(xs, order), zip(xs[1:], order[1:])):
        ax.plot([x1 + w, x2 - w], [E[k1], E[k2]], color=INK2, lw=1.6, ls="--", zorder=2)
    # energy labels just above each level
    for x, k in zip(xs, order):
        ax.text(x, E[k] + 1.6, "0.0" if k == "separated" else f"{E[k]:+.1f}", ha="center", va="bottom",
                fontsize=17, fontweight="bold", color=INK)
    # forming distances just below each level
    for x, k in zip(xs[1:], order[1:]):
        ax.text(x, E[k] - 2.2, f"C···C {dist[k][0]:.2f} Å", ha="center", va="top", fontsize=14, color=INK2)
    # barrier from the complex
    xb = 1.2
    ax.annotate("", xy=(xb, E["transition_state"]), xytext=(xb, E["reactant_complex"]),
                arrowprops=dict(arrowstyle="<->", color=INK2, lw=1.6, shrinkA=0, shrinkB=0))
    ax.plot([xb - 0.06, 2 - w], [E["transition_state"]] * 2, color=INK2, lw=1, ls=":")
    ax.text(xb - 0.05, 4.5,
            f"barrier from complex\n{E['transition_state'] - E['reactant_complex']:.1f} kcal/mol",
            ha="right", va="center", fontsize=14, color=INK)
    ax.set_xticks(xs); ax.set_xticklabels(names, fontsize=15, color=INK)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, 3.5); ax.set_ylim(-44, 18)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("energy vs separated reactants (kcal/mol)")

    # structures above each level
    ax0 = fig.add_subplot(gs[0, 0])
    pA = tilt(_orient_monomer(np.array(D["anthracene"]["xyz"]), [term[0], term[1]]))
    pB = tilt(_orient_monomer(np.array(D["anhydride"]["xyz"]), [alk[0] - nA, alk[1] - nA]))
    pB = pB - pB.mean(0) + np.array([0, 4.6, 0])
    draw(ax0, symbols, np.vstack([pA, pB]), span=(12.0, 11.0))
    for i, k in enumerate(order[1:], start=1):
        axi = fig.add_subplot(gs[0, i])
        P = tilt(frame(refs[k]["positions"], term, anth, anh))
        draw(axi, symbols, P, bonds=pairs[k])
    fig.suptitle("Anthracene + maleic anhydride Diels-Alder, UMA in the gas phase", x=0.01, ha="left",
                 fontsize=19, fontweight="bold", y=0.995)
    fig.text(0.01, 0.025, "UMA single structures (head/task not recorded on the builder page), gas phase; no DFT or "
             "experimental reference: verify before quoting.\nSeparated reactants drawn from the isolated monomer "
             "geometries; dashed lines are the two forming C–C bonds.", fontsize=12, color=INK2, va="bottom")
    save(fig, "14_diels_alder_profile")


def _orient_monomer(pos, axis_idx):
    """Isolated monomer: x along the reacting C...C axis, y along the ring normal (the approach direction)."""
    c = pos.mean(0); q = pos - c
    x = pos[axis_idx[1]] - pos[axis_idx[0]]; x /= np.linalg.norm(x)
    n = np.linalg.svd(q)[2][2]                            # plane normal
    n -= n.dot(x) * x; n /= np.linalg.norm(n)
    return q @ np.array([x, n, np.cross(x, n)]).T


# ---------------------------------------------------------------- 15. student shear stress and model size
PARAMS_M = {"UMA stored": 291.5, "UMA active\nper system": 6.4, "student": 0.73}   # from template.html prose


def fig_student_shear():
    A = json.loads((DATA / "acc.json").read_text())["shear"]
    B = json.loads((DATA / "antma.json").read_text())["shear"]
    u = np.array(A["uma"]) / 1000; s = np.array(A["student"]) / 1000; t = np.arange(len(u)) * 0.1
    um, sm = A["uma_mean"] / 1000, A["student_mean"] / 1000
    d1 = 100 * abs(1 - A["student_mean"] / A["uma_mean"]); d2 = 100 * abs(1 - B["student_mean"] / B["uma_mean"])
    print(f"System 1: UMA {um:.3f}, student {sm:.3f} kbar, {d1:.2f} % under, corr {A['corr']:.4f}")
    print(f"System 2: UMA {B['uma_mean']/1000:.3f}, student {B['student_mean']/1000:.3f} kbar, {d2:.2f} % under, corr {B['corr']:.4f}")

    fig, axs = plt.subplots(1, 2, figsize=(15, 5.8), gridspec_kw={"width_ratios": [2.3, 1], "wspace": 0.28})
    ax = axs[0]
    ax.plot(t, u, color=UMA, lw=2.2, zorder=3)
    ax.plot(t, s, color=STU, lw=2.0, zorder=4)
    ax.axhline(um, color=UMA, lw=1.8, ls="--", zorder=2)
    ax.axhline(sm, color=STU, lw=1.8, ls="--", zorder=2)
    ax.set_xlim(0, 10.6); ax.set_ylim(-11.8, 6.5)
    ax.set_yticks(range(-10, 7, 2)); ax.set_xlabel("time in the held-out window (ps)"); ax.set_ylabel("shear stress Pxy (kbar)")
    ax.set_title("Student tracks UMA's shear stress")
    lab = dict(fontsize=15, fontweight="bold", color=INK)
    ax.plot([0.2, 0.7], [5.6, 5.6], color=UMA, lw=3); ax.text(0.85, 5.6, "UMA", va="center", **lab)
    ax.plot([2.3, 2.8], [5.6, 5.6], color=STU, lw=3); ax.text(2.95, 5.6, "student", va="center", **lab)
    ax.text(10.55, -9.75, f"means (dashed): UMA {um:.2f}, student {sm:.2f} kbar\n"
            f"student {d1:.1f}% low (System 2: {d2:.1f}% low)\n"
            f"per-snapshot correlation {A['corr']:.3f}", ha="right", va="center", fontsize=13.5, color=INK,
            bbox=dict(boxstyle="round,pad=0.35", fc=SURF, ec=GRID))

    ax = axs[1]
    labs = list(PARAMS_M); vals = list(PARAMS_M.values())
    y = np.arange(3)[::-1]
    ax.barh(y, vals, 0.62, color=[UMA, UMA, STU], edgecolor=SURF, linewidth=2)
    ax.barh(y[0], vals[0], 0.62, color=SURF, edgecolor=UMA, linewidth=2.2, hatch="//")   # stored, not all used
    for yy, v in zip(y, vals):
        ax.text(v * 1.25, yy, f"{v:g} M", va="center", fontsize=15, fontweight="bold", color=INK)
    ax.set_xscale("log"); ax.set_xlim(0.1, 4000); ax.minorticks_off()
    ax.set_xticks([0.1, 1, 10, 100, 1000]); ax.set_xticklabels(["0.1", "1", "10", "100", "1000"])
    ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=15, color=INK)
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False); ax.grid(axis="y", visible=False)
    ax.set_xlabel("parameters (millions)")
    ax.set_title("Model size")
    fig.text(0.01, -0.07, "System 1, last 10 ps of a 70 ps UMA shear run (not in training), snapshots 0.1 ps apart. "
             "The student's values are computed on UMA's sheared structures;\nthe student has not run shear MD itself. "
             "Virial stress. Parameter counts: UMA-S-1.2.1 checkpoint, as stated on the distillation summary page.",
             fontsize=12, color=INK2)
    save(fig, "15_student_shear_and_size")


if __name__ == "__main__":
    fig_diels_alder(); fig_student_shear()
