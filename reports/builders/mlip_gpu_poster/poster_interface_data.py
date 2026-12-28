"""Poster data figures on choosing faces for large crystal-crystal interfaces (anthracene | maleic anhydride,
Diels-Alder across the seam), from the data embedded in reports/crystal_builder_showcase.html
(<script id="data"> and <script id="sp-data"> JSON). Model: UMA-omc throughout.

    python reports/builders/mlip_gpu_poster/poster_interface_data.py

Writes PNG (300 dpi) and SVG to reports/poster_figures/:
  19_reacting_group_exposure       tilt vs depth of the reacting group on every face / termination
  20_face_pair_matrix              the 9 pairings of each crystal's three easiest cleavage planes
  21_interface_size_tradeoff       atoms vs strain for the recommended pair, and gamma vs slab thickness
  22_interface_strain_on_pull_off  shift in single-molecule pull-off energy when a slab carries the interface strain
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import plt, np, save, INK, INK2, GRID, SURF   # also applies the rcParams

from ase import Atoms
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Rectangle
from structure_draw import draw_structure

PAGE = Path(__file__).resolve().parents[2] / "crystal_builder_showcase.html"
ANT, MAL = "#257de0", "#f47230"                     # species colours (STYLE.md)
NAME = {"ANTCEN": "Anthracene", "MLEICA": "Maleic anhydride"}
SPC = {"ANTCEN": ANT, "MLEICA": MAL}
REC = "1,1,0|1,0,0T2"                               # recommended pair (page section 5/6)


def load():
    h = PAGE.read_text(encoding="utf-8")
    out = []
    for sid in ("data", "sp-data"):
        m = re.search(r'<script[^>]*id="%s"[^>]*>(.*?)</script>' % sid, h, re.S)
        out.append(json.loads(m.group(1)))
    print("loaded page data", flush=True)
    return out


D, SP = load()


def miller(hkl, term=None):
    s = "(" + " ".join(str(x) if x >= 0 else f"−{abs(x)}" for x in hkl) + ")"
    return s if term is None else f"{s} T{term}"


def footnote(fig, text, y=-0.02):
    fig.text(0.01, y, text, fontsize=12, color=INK2, ha="left", va="top")


def tint(c, t):
    """Mix colour c towards white by fraction t (0 = full colour)."""
    r = np.array(to_rgb(c))
    return tuple(r + (1 - r) * t)


# ---------------------------------------------------------------- 19. reacting-group exposure
def slab_atoms(row, nrep=(2, 1, 1)):
    s = row["slab"]
    at = Atoms(s["el"], positions=np.array(s["xyz"]).reshape(-1, 3), cell=np.array(s["cell"]).reshape(3, 3),
               pbc=[True, True, False])
    mol = np.array(s.get("mol_id", s.get("mol")))
    # wrap whole molecules into the in-plane cell (the stored slab is unwrapped, layers drift sideways)
    cell2 = at.cell.array[:2, :2]
    pos = at.positions.copy()
    for m in set(mol.tolist()):
        sel = mol == m
        f = np.linalg.solve(cell2.T, pos[sel, :2].mean(0))
        pos[sel, :2] -= np.floor(f) @ cell2
    at.positions = pos
    hot = np.zeros(len(at), bool); hot[s["hot"]] = True
    z = at.positions[:, 2]
    # depth of the topmost reacting group below the outermost atom (as in the page table)
    centres = {m: z[(mol == m) & hot].mean() for m in set(mol[hot].tolist())}
    mtop = max(centres, key=centres.get)
    depth = z.max() - centres[mtop]
    top = np.array([centres[m] > centres[mtop] - 1.0 for m in mol]) & hot   # reacting atoms of the top layer
    n = len(at)
    k = int(np.prod(nrep))
    at = at.repeat(nrep)
    return at, np.tile(top, k), np.tile(mol, k), depth, centres[mtop], z.max(), n


def species_colors(at, code):
    col = np.zeros((len(at), 3))
    for i, sym in enumerate(at.get_chemical_symbols()):
        col[i] = to_rgb(SPC[code]) if sym == "C" else (to_rgb("#e8e8e8") if sym == "H" else to_rgb("#e0402a"))
    return col


def fig_exposure():
    pts = []
    for code in ("ANTCEN", "MLEICA"):
        for r in D["face_choice"][code]:
            pts.append(dict(code=code, hkl=r["hkl"], term=r["term"], g=r["gamma"], tilt=r["top"]["tilt_deg"],
                            depth=r["top"]["depth_A"], row=r))
            print(f"  {code} {miller(r['hkl'], r['term']):14s} gamma {r['gamma']:6.1f}  tilt {r['top']['tilt_deg']:5.1f}  "
                  f"depth {r['top']['depth_A']:4.2f}", flush=True)
    gmin, gmax = 75.0, 175.0

    def shade(p):
        return tint(SPC[p["code"]], 0.8 * (p["g"] - gmin) / (gmax - gmin))

    fig = plt.figure(figsize=(18, 8.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 0.62, 0.62], wspace=0.08)
    ax = fig.add_subplot(gs[0])
    for p in sorted(pts, key=lambda p: -p["g"]):              # stable faces drawn on top
        ax.scatter(p["tilt"], p["depth"], s=170, color=shade(p), edgecolors=SPC[p["code"]], linewidths=1.4, zorder=3)
    ax.set_xlim(0, 92); ax.set_ylim(4.9, 0)                   # deeper = lower on the plot
    ax.set_xlabel("tilt of the reacting ring / C=C (0° = lying flat)")
    ax.set_ylabel("depth below the outermost atom (Å)")
    ax.set_title("Which faces expose the Diels–Alder groups?")

    def find(code, hkl, term):
        return next(p for p in pts if p["code"] == code and p["hkl"] == hkl and p["term"] == term)

    lab = dict(fontsize=14, color=INK, textcoords="data",
               arrowprops=dict(arrowstyle="-", color=INK2, lw=1.2, shrinkA=4, shrinkB=7))
    a110 = find("ANTCEN", [1, 1, 0], 0); m100 = find("MLEICA", [1, 0, 0], 2); a001 = find("ANTCEN", [0, 0, 1], 0)
    a201 = find("ANTCEN", [2, 0, -1], 0)
    ax.annotate(f"anthracene (1 1 0), chosen\nrings {a110['depth']:.1f} Å down, γ {a110['g']:.1f}",
                (a110["tilt"], a110["depth"]), xytext=(2, 3.6), ha="left", va="center", fontweight="bold", **lab)
    ax.annotate(f"maleic anhydride\n(1 0 0) T2, chosen\nC=C {m100['depth']:.1f} Å down, γ {m100['g']:.1f}",
                (m100["tilt"], m100["depth"]), xytext=(2, 0.95), ha="left", va="center", fontweight="bold",
                **dict(lab, fontsize=13))
    ax.annotate(f"anthracene (0 0 1), plate face\nlowest γ {a001['g']:.1f}, rings {a001['depth']:.1f} Å down",
                (a001["tilt"], a001["depth"]), xytext=(60, 4.4), ha="right", va="center", **lab)
    ax.annotate("anthracene (2 0 −1)\nmost exposed rings", (a201["tilt"], a201["depth"]),
                xytext=(2, 2.35), ha="left", va="center", **lab)
    ax.text(0.015, 0.985, "← flatter, nearer the top: better exposed", transform=ax.transAxes, fontsize=12,
            color=INK2, ha="left", va="top")
    # lightness key (top right)
    xs = [0.70, 0.765, 0.83]
    for k, code in enumerate(("ANTCEN", "MLEICA")):
        y = 0.925 - 0.06 * k
        ax.text(0.86, y, "anthracene" if code == "ANTCEN" else "maleic anh.", transform=ax.transAxes,
                fontsize=12, color=INK, ha="left", va="center")
        for x, g in zip(xs, (80, 120, 160)):
            ax.scatter(x, y, s=150, transform=ax.transAxes, clip_on=False, zorder=5,
                       color=tint(SPC[code], 0.8 * (g - gmin) / (gmax - gmin)), edgecolors=SPC[code], linewidths=1.4)
    for x, g in zip(xs, (80, 120, 160)):
        ax.text(x, 0.98, str(g), transform=ax.transAxes, fontsize=12, color=INK2, ha="center", va="center")
    ax.text(0.67, 0.98, "γ (mJ/m²)", transform=ax.transAxes, fontsize=12, color=INK2, ha="right", va="center")

    # slab renders: chosen (1 1 0) vs plate face (0 0 1), side view, drawn at the same scale
    rend = []
    for k, (p, title) in enumerate([(a110, "Anthracene (1 1 0)\nchosen face"), (a001, "Anthracene (0 0 1)\nplate face")]):
        axs = fig.add_subplot(gs[k + 1])
        at, top, mol, depth, zc, zmax, n = slab_atoms(p["row"], (3, 1, 1))
        print(f"  render {title}: computed depth {depth:.2f} A (table {p['depth']:.2f})", flush=True)
        xy = draw_structure(axs, at, rotation="-90x", highlight=np.where(top)[0], cell=True, bond_width=1.4,
                            atom_colors=species_colors(at, "ANTCEN"), radius_scale=0.95)
        ytop = xy[:, 1].max()
        yhot = ytop - depth
        x0, x1 = axs.get_xlim()
        axs.plot([x0 + 0.5, x1 - 0.5], [ytop, ytop], color=INK, lw=1.4, ls=(0, (4, 3)), zorder=6)
        axs.plot([x0 + 0.5, x1 - 0.5], [yhot, yhot], color=INK, lw=1.2, ls=(0, (1.5, 2.5)), zorder=6)
        axs.set_title(title, loc="left", fontsize=15)
        rend.append((axs, xy, ytop, depth, (x0 + x1) / 2))
    W = 21.0                                                  # same scale in both panels; the 3-cell repeat is cropped
    H = max(yt - xy[:, 1].min() for _, xy, yt, *_ in rend) + 10
    for axs, xy, ytop, depth, xc in rend:
        axs.set_xlim(xc - W / 2, xc + W / 2)
        axs.set_ylim(ytop + 8.5 - H, ytop + 8.5)
        axs.text(xc, ytop + 2.0, f"rings {depth:.1f} Å below\nthe top atom", ha="center", va="bottom", fontsize=13,
                 color=INK)
    fig.text(0.632, 0.075, "side view; top-layer central rings in colour\n"
             "dashed: outermost atom · dotted: ring centre", fontsize=12, color=INK2, ha="left", va="top")
    footnote(fig, "UMA-omc relaxed slabs, top face of each face/termination (maleic anhydride is not centrosymmetric; top shown). "
             "Depth: C9/C10 midpoint (anthracene) or C=C midpoint (maleic anhydride)\nbelow the outermost atom; "
             "γ from the relaxed thin slab. No experimental reference.", y=0.0)
    save(fig, "19_reacting_group_exposure")


# ---------------------------------------------------------------- 20. face-pair matrix
def lined(p):
    b = p["built"].get("aligned") or p["built"]["least"]      # pairs whose least-strained cell is already the pick
    return b["lined_up"], b["n_sites"]


def fig_pair_matrix():
    P = D["pairs9"]
    A = sorted({(tuple(p["a"]), p["wcl_a"]) for p in P.values()}, key=lambda t: t[1])
    B = sorted({(tuple(p["b"]), p["tb"], p["wcl_b"]) for p in P.values()}, key=lambda t: t[2])
    M = np.zeros((3, 3)); cells = {}
    for i, (ha, wa) in enumerate(A):
        for j, (hb, tb, wb) in enumerate(B):
            key = f"{','.join(map(str, ha))}|{','.join(map(str, hb))}T{tb}"
            p = P[key]
            lu, ns = lined(p)
            M[i, j] = lu / ns
            cells[(i, j)] = (key, p, lu, ns)
            print(f"  {key:18s} least {100 * p['picks']['least']['strain']:.2f} %  DA pick {100 * p['picks']['aligned']['strain']:.2f} %"
                  f"  lined up (built) {lu}/{ns} = {lu / ns:.2f}", flush=True)
    cmap = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#7eb2ec"])     # light single-hue ramp, INK stays readable
    fig, ax = plt.subplots(figsize=(13, 10))
    ax.imshow(M, cmap=cmap, vmin=0, vmax=0.5, aspect="auto")
    ax.grid(False)
    for (i, j), (key, p, lu, ns) in cells.items():
        ls, ds = 100 * p["picks"]["least"]["strain"], 100 * p["picks"]["aligned"]["strain"]
        ax.text(j, i - 0.2, f"{lu} / {ns} lined up", ha="center", va="center", fontsize=16, fontweight="bold", color=INK)
        ax.text(j, i + 0.07, f"least strain {ls:.2f} %", ha="center", va="center", fontsize=14, color=INK)
        same = abs(ls - ds) < 1e-6
        ax.text(j, i + 0.28, "same cell is the D–A pick" if same else f"D–A pick {ds:.2f} %", ha="center", va="center",
                fontsize=14, color=INK)
        if key == REC:
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=4, zorder=5))
            ax.text(j + 0.47, i - 0.45, "recommended", ha="right", va="top", fontsize=13, fontweight="bold", color=INK)
    for k in range(4):
        ax.axhline(k - 0.5, color=SURF, lw=3); ax.axvline(k - 0.5, color=SURF, lw=3)
    ax.set_yticks(range(3))
    ax.set_yticklabels([f"{miller(h)}\nW_cl {w:.0f}" for h, w in A], fontsize=15, color=INK)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{miller(h, t)}\nW_cl {w:.0f}" for h, t, w in B], fontsize=15, color=INK)
    ax.xaxis.tick_top(); ax.xaxis.set_label_position("top")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_ylabel("anthracene face (W_cl in mJ/m²)", fontsize=16)
    ax.set_xlabel("maleic anhydride face (W_cl in mJ/m²)", fontsize=16, labelpad=12)
    ax.set_title("Nine face pairs: the three easiest cleavage planes of each crystal", pad=20)
    # colour key
    cax = fig.add_axes([0.62, 0.035, 0.26, 0.022])
    cax.imshow(np.linspace(0, 0.5, 100)[None, :], cmap=cmap, vmin=0, vmax=0.5, aspect="auto", extent=(0, 0.5, 0, 1))
    cax.set_yticks([]); cax.set_xticks([0, 0.25, 0.5]); cax.set_xticklabels(["0", "0.25", "0.5"], fontsize=12)
    cax.grid(False)
    for s in cax.spines.values():
        s.set_visible(False)
    cax.set_title("fill: lined-up fraction of contact sites", fontsize=12, color=INK2, loc="left", pad=6,
                  fontweight="normal")
    footnote(fig, "UMA-omc relaxed cells; coincident cells ≤ 1500 Å², ≤ 3 % strain. D–A pick: least-strained cell in which every "
             "anthracene contact site has a C=C within 30°.\nLined up: also within 1.5 Å in plane at the best registry, counted "
             "in the built D–A interface (18 Å slabs, shared strain). W_cl = 2γ (relaxed).", y=0.0)
    save(fig, "20_face_pair_matrix")


# ---------------------------------------------------------------- 21. interface size trade-off
def fig_size():
    s = D["pairs9"][REC]["sizes"]
    T = s["table"]
    built = D["interfaces"][REC + "|aligned"]
    print(f"  built: {built['n_atoms']} atoms, {built['area']:.0f} A2, strain {100 * built['strain']:.2f} %, "
          f"layers {built['layers_a']}|{built['layers_b']} ({built['thick_a']:.1f} | {built['thick_b']:.1f} A)", flush=True)
    fam_area = {round(c["area"]): ("aligned" if c["aligned"] else "least") for c in s["cells"]}
    rho = built["n_atoms"] / built["area"]                   # atoms per A^2 at the built 4|3 layers
    fig = plt.figure(figsize=(18, 7.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.25)
    ax = fig.add_subplot(gs[0])
    # other coincident cells, atoms estimated at the built thickness
    others = [c for c in D["pairs9"][REC]["registry"]["cells"] if not (c["least_strain"] or c["aligned"])]
    ax.scatter([rho * c["area"] for c in others], [100 * c["strain"] for c in others], s=55, color="#c4c4c4",
               edgecolors=SURF, linewidths=1, zorder=2)
    mk = {(1, 1): "o", (2, 1): "s", (1, 2): "s", (2, 2): "D"}
    for r in T:
        fam = fam_area[round(r["area"] / (r["repeat"][0] * r["repeat"][1]))]
        x, y = r["n_atoms"], 100 * r["max_strain"]
        if fam == "aligned":
            ax.scatter(x, y, s=130, marker=mk[tuple(r["repeat"])], color=ANT, edgecolors=SURF, linewidths=2, zorder=4)
        else:
            ax.scatter(x, y, s=130, marker=mk[tuple(r["repeat"])], facecolor=SURF, edgecolors=INK2, linewidths=2, zorder=4)
    ax.scatter(built["n_atoms"], 100 * built["strain"], s=520, facecolor="none", edgecolors=INK, linewidths=2.2, zorder=5)
    ax.set_xscale("log")
    ax.set_xticks([3000, 5000, 10000, 20000, 40000]); ax.set_xticklabels(["3k", "5k", "10k", "20k", "40k"])
    ax.minorticks_off()
    ax.set_xlim(2600, 42000); ax.set_ylim(0, 3.2)
    ax.set_xlabel("atoms in the interface cell")
    ax.set_ylabel("max in-plane strain (%)")
    ax.set_title("Recommended pair: size options")
    sc = next(c for c in s["cells"] if c["aligned"])["scores"]
    sl = next(c for c in s["cells"] if c["least_strain"])["scores"]
    ax.text(36000, 1.17 - 0.12, f"Diels–Alder pick, 1452 Å² cell: {sc['orientation_compatible']}/{sc['n_sites']} sites can line up",
            ha="right", va="top", fontsize=13, color=INK, fontweight="bold")
    ax.text(36000, 0.62 - 0.1, f"least-strained, 1245 Å² cell: {sl['orientation_compatible']}/{sl['n_sites']} sites can line up",
            ha="right", va="top", fontsize=13, color=INK)
    ax.annotate(f"built: {built['n_atoms']:,} atoms\n{built['layers_a']} | {built['layers_b']} layers "
                f"({built['thick_a']:.1f} | {built['thick_b']:.1f} Å)",
                (built["n_atoms"], 100 * built["strain"]), xytext=(-10, 70), textcoords="offset points", ha="center",
                fontsize=13, color=INK, arrowprops=dict(arrowstyle="-", color=INK, lw=1.2, shrinkB=12))
    big = next(r for r in T if r["repeat"] == [2, 2] and r["layers_a"] == built["layers_a"]
               and r["layers_b"] == built["layers_b"] and abs(r["area"] - 4 * built["area"]) < 1)
    ax.annotate(f"2 × 2 repeat: {big['n_atoms']:,} atoms\n({big['n_atoms'] / built['n_atoms']:.0f}× the cost, same strain)",
                (big["n_atoms"], 100 * big["max_strain"]), xytext=(0, 62), textcoords="offset points", ha="center",
                fontsize=13, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=1.2, shrinkB=8))
    ax.text(0.98, 0.875, "grey: other coincident cells of this pair\n(atoms estimated at 4 | 3 layers from area)",
            transform=ax.transAxes, fontsize=12, color=INK2, ha="right", va="top")
    # marker key
    for k, (m, t) in enumerate([("o", "1 × 1"), ("s", "2 × 1"), ("D", "2 × 2")]):
        ax.scatter(0.62 + 0.12 * k, 0.94, marker=m, s=90, facecolor=INK2, edgecolors=SURF, transform=ax.transAxes,
                   clip_on=False)
        ax.text(0.62 + 0.12 * k + 0.02, 0.94, t, transform=ax.transAxes, fontsize=12, color=INK2, va="center")
    ax.text(0.62 - 0.02, 0.94, "repeat:", transform=ax.transAxes, fontsize=12, color=INK2, va="center", ha="right")

    # gamma vs slab thickness for the two chosen faces
    ax2 = fig.add_subplot(gs[1])
    for code, key, bt, nm in (("ANTCEN", "1,1,0|0", built["thick_a"], "anthracene (1 1 0)"),
                              ("MLEICA", "1,0,0|2", built["thick_b"], "maleic anhydride (1 0 0) T2")):
        pts = D["size_study"][code][key]["thickness"]
        t = np.array([p["thickness"] for p in pts]); g = np.array([p["gamma"] for p in pts])
        ref = g[np.argmax(t)]
        dg = g - ref
        print(f"  {nm}: " + ", ".join(f"{a:.1f} A {b:+.2f}" for a, b in zip(t, dg)) + f"  (ref {ref:.2f} at {t.max():.1f} A)",
              flush=True)
        ax2.plot(t, dg, "-o", color=SPC[code], lw=2.5, ms=9, mec=SURF, mew=2, zorder=3)
        ib = np.argmin(abs(t - bt))
        ax2.scatter(t[ib], dg[ib], s=380, facecolor="none", edgecolors=INK, linewidths=2.2, zorder=4)
        off = (8, 16) if code == "ANTCEN" else (26, -58)
        sdg = f"{dg[ib]:+.1f}".replace("-", "−")
        ax2.annotate(f"{nm}\nbuilt: {t[ib]:.1f} Å, {sdg} mJ/m²", (t[ib], dg[ib]), xytext=off,
                     textcoords="offset points", fontsize=13, color=INK, ha="left")
    ax2.axhline(0, color=INK2, lw=1.2, zorder=1)
    ax2.set_xlim(10, 60); ax2.set_ylim(-1.5, 4.0)
    ax2.set_xlabel("slab thickness (Å)")
    ax2.set_ylabel("γ − γ(thickest slab) (mJ/m²)")
    ax2.set_title("Is the slab thick enough?")
    footnote(fig, "UMA-omc. Left: every size option of the two coincident cells (in-plane repeat × whole layers per slab); "
             "strain is set by the cell, not by repeats or layers.\nRight: relaxed γ of a 1 × 1 slab vs thickness "
             "(size study); ring = thickness used in the built interface. No experimental reference.", y=0.0)
    save(fig, "21_interface_size_tradeoff")


# ---------------------------------------------------------------- 22. interface strain on pull-off
def fig_strain_pull():
    rows = [r for r in SP["rows"] if "pair" in r["state"]]
    order = {"Recommended pair, shared": 0, "Recommended pair, all on this side": 1,
             "High-strain pair, shared": 2, "High-strain pair, all on this side": 3}
    rows.sort(key=lambda r: (r["code"] != "ANTCEN", order[r["state"]]))
    for r in rows:
        print(f"  {r['code']} {r['face']:12s} {r['state']:36s} principal {r['principal']}  d_ad {r['dad']}  d_vert {r['dvert']}",
              flush=True)
    n = len(rows)
    assert max(abs(d) for r in rows for d in r["dad"] + r["dvert"]) <= 1.5   # the band label says so
    y = np.arange(n)[::-1].astype(float)
    y[:4] += 0.6                                              # gap between the species blocks
    fig, ax = plt.subplots(figsize=(16, 8.6))
    fig.subplots_adjust(left=0.36, right=0.98)
    ax.axvspan(-1.5, 1.5, color="#efefef", zorder=0, lw=0)
    ax.axvline(0, color=INK, lw=1.5, zorder=1)
    for yy, r in zip(y, rows):
        c = SPC[r["code"]]
        ax.scatter(r["dad"], [yy + 0.13] * 2, s=140, color=c, edgecolors=SURF, linewidths=2, zorder=4)
        ax.scatter(r["dvert"], [yy - 0.13] * 2, s=120, marker="D", facecolor=SURF, edgecolors=c, linewidths=2, zorder=4)
    lbl = []
    for r in rows:
        pair, side = r["state"].split(", ")
        side = "shared" if side == "shared" else "all on this side"
        lbl.append(f"{NAME[r['code']].lower()} {r['face']}\n{pair.lower()}, {side} "
                   + f"({r['principal'][0]:+.2f} / {r['principal'][1]:+.2f} %)".replace("-", "−"))
    ax.set_yticks(y); ax.set_yticklabels(lbl, fontsize=13, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-5, 3); ax.set_ylim(-0.7, y.max() + 1.2)
    ax.set_xlabel("pull-off energy shift, strained − unstrained (kJ/mol)")
    ax.set_title("Does the interface strain change a pull-off energy?")
    ax.text(1.6, y.max() + 0.8, "every shift is\nwithin ±1.5 kJ/mol", ha="left", va="center", fontsize=12, color=INK2)
    # key
    ax.scatter(0.035, 0.07, s=140, color=INK2, edgecolors=SURF, transform=ax.transAxes, clip_on=False)
    ax.text(0.06, 0.07, "adiabatic", transform=ax.transAxes, va="center", fontsize=13, color=INK)
    ax.scatter(0.035, 0.025, s=110, marker="D", facecolor=SURF, edgecolors=INK2, linewidths=2, transform=ax.transAxes,
               clip_on=False)
    ax.text(0.06, 0.025, "vertical (nothing relaxes)", transform=ax.transAxes, va="center", fontsize=13, color=INK)
    ax.text(0.02, 0.975, "two marks per row: the slab's two exposed sites", transform=ax.transAxes, ha="left",
            va="top", fontsize=12, color=INK2)
    footnote(fig, "UMA-omc, single slab held at the interface's in-plane strain (principal strains in brackets); recommended pair = "
             "anthracene (1 1 0) | maleic anhydride (1 0 0) T2;\nhigh-strain pair = anthracene (2 0 −1) | maleic anhydride "
             "(1 0 0) T2. Unstrained pull-off energies: 142–144 (anthracene) and 99–112 kJ/mol\n(maleic anhydride). Slabs relaxed to 0.0005 eV/Å, removals to 0.005 eV/Å.", y=0.0)
    save(fig, "22_interface_strain_on_pull_off")


if __name__ == "__main__":
    print("19: reacting-group exposure", flush=True); fig_exposure()
    print("20: face-pair matrix", flush=True); fig_pair_matrix()
    print("21: interface size trade-off", flush=True); fig_size()
    print("22: interface strain on pull-off", flush=True); fig_strain_pull()
