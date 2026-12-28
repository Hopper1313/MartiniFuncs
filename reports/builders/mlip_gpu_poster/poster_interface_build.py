"""Poster figures on how the large anthracene | maleic anhydride crystal-crystal interfaces are built, from the
data embedded in reports/crystal_builder_showcase.html (the <script id="data"> JSON). Model: UMA-omc.

    python reports/builders/mlip_gpu_poster/poster_interface_build.py [16] [17] [18]

Writes PNG (300 dpi) and SVG to reports/poster_figures/:
  16_interface_workflow      face selection and interface building, step by step
  17_recommended_interface   anthracene (1 1 0) | maleic anhydride (1 0 0) T2, Diels-Alder pick, as built
  18_interface_gallery       the nine face pairs of the three easiest cleavage planes, built side by side
"""
import base64
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import plt, np, save, INK, INK2, GRID, SURF   # also applies the rcParams

from ase import Atoms
from ase.data.colors import jmol_colors
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle
from structure_draw import draw_structure

PAGE = Path(__file__).resolve().parents[2] / "crystal_builder_showcase.html"
ANT, MAL = "#257de0", "#f47230"                     # species colours (STYLE.md)
NAME = {"ANTCEN": "anthracene", "MLEICA": "maleic anhydride"}
REC = "1,1,0|1,0,0T2"                               # the recommended face pair (page section 4)
AX_DEG, THR = 30.0, 1.5                             # page's lined-up rule: C=C within 30 deg and 1.5 A in plane
BOX_FC = "#f6f6f6"


def load():
    h = PAGE.read_text(encoding="utf-8")
    tag = '<script id="data" type="application/json">'
    i = h.index(tag) + len(tag)
    print("loaded page data", flush=True)
    return json.loads(h[i:h.index("</script>", i)])


D = load()


def miller(hkl, term=None):
    s = "(" + " ".join(str(x) if x >= 0 else f"−{abs(x)}" for x in hkl) + ")"
    return s if term is None else f"{s} T{term}"


def footnote(fig, text, y=-0.02):
    fig.text(0.01, y, text, fontsize=12, color=INK2, ha="left", va="top")


def d16(b64):
    """Page coordinate encoding: little-endian int16 in units of 0.01 A, base64."""
    return np.frombuffer(base64.b64decode(b64), dtype="<i2").astype(float) / 100


# ---------------------------------------------------------------- structures from the page data
def interface(key, variant="0.5"):
    """Built interface as ASE Atoms (molecules whole), with slab (0 = anthracene, 1 = maleic anhydride) and
    molecule ids. Variant 0.5 = strain shared between the two crystals, the page's built interface."""
    it = D["interfaces"][key]
    v = it["variants"][variant]
    at = Atoms(it["el"], positions=d16(v["xyz_b16"]).reshape(-1, 3), cell=v["cell"], pbc=(True, True, False))
    return at, np.array(it["slab"]), np.array(it["mol"]), it, v


def species_colors(slab):
    return np.array([to_rgb(ANT) if s == 0 else to_rgb(MAL) for s in slab])


def reacting_atoms(at, slab, mol):
    """Anthracene C9/C10 (the two CH carbons of the central ring = the two CH carbons closest to the molecule's
    centre) and maleic anhydride's alkene carbons (the two C bonded to H), found by geometry. Returns
    {(slab, mol): (i, j)}."""
    Z, P = at.numbers, at.positions
    out = {}
    for s in (0, 1):
        for m in np.unique(mol[slab == s]):
            idx = np.where((slab == s) & (mol == m))[0]
            C = idx[Z[idx] == 6]; H = idx[Z[idx] == 1]
            ch = [c for c in C if (np.linalg.norm(P[H] - P[c], axis=1) < 1.25).any()]
            if s == 0:
                cen = P[C].mean(0)
                ch = sorted(ch, key=lambda c: np.linalg.norm(P[c] - cen))[:2]
            assert len(ch) == 2, (s, m, len(ch))
            out[(s, m)] = tuple(ch)
    return out


def contact_layers(at, slab, mol, layers_a, layers_b):
    """Molecules of anthracene's top layer and maleic anhydride's bottom layer (contact.contact_sites uses the
    builder's layer ids; every layer holds the same number of molecules, so take that many by centre-of-mass
    height)."""
    com = {(s, m): at.positions[(slab == s) & (mol == m)].mean(0) for s in (0, 1) for m in np.unique(mol[slab == s])}
    ka = sorted((k for k in com if k[0] == 0), key=lambda k: -com[k][2])
    kb = sorted((k for k in com if k[0] == 1), key=lambda k: com[k][2])
    return ka[:len(ka) // layers_a], kb[:len(kb) // layers_b], com


def lined_up(at, react, top_a, bot_b, cell2):
    """Page's rule on the built structure: an anthracene site is lined up when some maleic anhydride C=C midpoint
    is within THR in plane (periodic) of its C9...C10 midpoint and the two axes are within AX_DEG."""
    P = at.positions
    cl = np.asarray(cell2)[:, :2]; inv = np.linalg.inv(cl)
    mids_b = np.array([P[list(react[k])].mean(0) for k in bot_b])
    ax_b = np.array([P[react[k][1]] - P[react[k][0]] for k in bot_b])[:, :2]
    pairs = []
    for k in top_a:
        i, j = react[k]
        ma = (P[i] + P[j]) / 2; aa = (P[j] - P[i])[:2]
        d = mids_b[:, :2] - ma[:2]
        f = d @ inv; f -= np.round(f)
        dist = np.linalg.norm(f @ cl, axis=1)
        ang = np.degrees(np.arccos(np.clip(np.abs(ax_b @ aa) / (np.linalg.norm(ax_b, axis=1) * np.linalg.norm(aa)), 0, 1)))
        ok = np.where((dist <= THR) & (ang <= AX_DEG))[0]
        if len(ok):
            b = ok[np.argmin(dist[ok])]
            pairs.append((k, bot_b[b], float(dist[b])))
    return pairs


def subset(at, idx):
    s = at[np.asarray(idx)]
    s.cell = at.cell
    return s


def soften_edges(ax, lw=0.3):
    """Thin, tinted atom outlines (draw_structure's dark outlines swamp the fill colour when atoms are tiny)."""
    for p in ax.patches:
        if isinstance(p, Circle):
            fc = np.array(p.get_facecolor()[:3])
            p.set_edgecolor(0.55 * fc)
            p.set_linewidth(lw)


def side_rotation(at):
    """Rotation string for a side view (seam horizontal) with the longer in-plane cell vector across the page."""
    from ase.utils import rotate
    a, b = at.cell.array[0], at.cell.array[1]
    v = a if np.linalg.norm(a) >= np.linalg.norm(b) else b
    phi = np.degrees(np.arctan2(v[1], v[0]))
    s = min((f"{sg * phi:.3f}z" for sg in (1, -1)), key=lambda r: abs((v @ rotate(r))[1]))
    return s + ",-90x"


# ---------------------------------------------------------------- 16. the workflow
def _box(ax, x, y, w, h, n, title, desc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.35", fc=BOX_FC, ec="#c8c8c8",
                                lw=1.5, zorder=1))
    ax.add_patch(Circle((x + 0.55, y + h - 0.55), 0.36, fc=INK, ec="none", zorder=3))
    ax.text(x + 0.55, y + h - 0.56, str(n), color=SURF, ha="center", va="center", fontsize=16, fontweight="bold", zorder=4)
    ax.text(x + 1.1, y + h - 0.55, title, ha="left", va="center", fontsize=17, fontweight="bold", color=INK, zorder=4)
    ax.text(x + 0.35, y + h - 1.15, desc, ha="left", va="top", fontsize=13.5, color=INK2, zorder=4, linespacing=1.3)


def _arrow(ax, p, q, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=26, color=INK2, lw=2.5,
                                 connectionstyle=f"arc3,rad={rad}", zorder=2, shrinkA=0, shrinkB=0))


def _inset(fig, ax, x, y, w, h):
    """Axes placed in data coordinates of the layout axes `ax`."""
    to_fig = (ax.transData + fig.transFigure.inverted()).transform
    (x0, y0), (x1, y1) = to_fig((x, y)), to_fig((x + w, y + h))
    a = fig.add_axes([x0, y0, x1 - x0, y1 - y0])
    a.set_axis_off()
    return a


def _wulff(fig, ax, x, y, w, h, code, src="fit"):
    """Small shaded Wulff polyhedron (relaxed-gamma fit) in a 3D inset placed in layout-axes coordinates; faces
    coloured as in figure 12 (poster_crystal: three highlighted families, other faces grey)."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    import poster_crystal as pc
    to_fig = (ax.transData + fig.transFigure.inverted()).transform
    (x0, y0), (x1, y1) = to_fig((x, y)), to_fig((x + w, y + h))
    a = fig.add_axes([x0, y0, x1 - x0, y1 - y0], projection="3d")
    wd = D["crystals"][code]["wulff"][src]
    fams = [",".join(map(str, f)) for f in wd["families"]]
    view = np.array([np.cos(np.radians(pc.ELEV)) * np.cos(np.radians(pc.AZIM)),
                     np.cos(np.radians(pc.ELEV)) * np.sin(np.radians(pc.AZIM)), np.sin(np.radians(pc.ELEV))])
    light = np.array([0.3, -0.5, 0.8]); light /= np.linalg.norm(light)
    polys, cols, allp, grey_i = [], [], [], {}
    for f, n, pts in pc._faces(wd):
        allp.append(pts)
        if np.dot(n, view) <= 1e-6:
            continue
        base = pc.FAMCOL[code].get(fams[f]) or pc.GREYS[grey_i.setdefault(fams[f], len(grey_i)) % len(pc.GREYS)]
        rgb = np.array(to_rgb(base)); shade = 0.72 + 0.28 * max(0.0, float(np.dot(n, light)))
        polys.append(pts); cols.append(np.clip(rgb * shade + (1 - shade) * 0.15, 0, 1))
    a.add_collection3d(Poly3DCollection(polys, facecolors=cols, edgecolors=INK, linewidths=0.6))
    P = np.vstack(allp); c = (P.max(0) + P.min(0)) / 2; r = np.linalg.norm(P - c, axis=1).max() * 0.8
    a.set_xlim(c[0] - r, c[0] + r); a.set_ylim(c[1] - r, c[1] + r); a.set_zlim(c[2] - r, c[2] + r)
    a.set_box_aspect((1, 1, 1), zoom=1.25); a.view_init(elev=pc.ELEV, azim=pc.AZIM); a.set_axis_off()
    a.set_proj_type("ortho"); a.patch.set_alpha(0)
    return a


def whole_cell(code):
    C = D["crystals"][code]["whole"]
    return Atoms(C["el"], positions=np.array(C["xyz"]).reshape(-1, 3), cell=D["crystals"][code]["cell"], pbc=True)


def fig_workflow():
    t0 = time.time()
    P = D["pairs9"][REC]
    picks, built = P["picks"], P["built"]
    at, slab, mol, it, v = interface(f"{REC}|aligned")
    # numbers the boxes quote, all from the page data
    rows = {c: D["fracture"][c]["rows"] for c in ("ANTCEN", "MLEICA")}
    n_term = sum(len(r) for r in rows.values())
    n_slab = sum(len(D["crystals"][c]["uma"]["relaxed"]) for c in rows)
    top3 = {c: sorted(rows[c], key=lambda r: r["gamma_relaxed"])[:3] for c in rows}
    n_cells = sum(p["n_cells"] for p in D["pairs9"].values())
    fa = next(f for f in D["face_choice"]["ANTCEN"] if f["hkl"] == [1, 1, 0] and f["term"] == 0)
    fb = next(f for f in D["face_choice"]["MLEICA"] if f["hkl"] == [1, 0, 0] and f["term"] == 2)
    vch = {c: D["crystals"][c]["uma"]["bulk"]["volume_change_pct"] for c in rows}
    L, K = picks["least"], picks["aligned"]
    print(f"terminations {n_term}, relaxed slabs {n_slab}, coincident cells over 9 pairs {n_cells}", flush=True)
    for c in rows:
        print("  ", c, [(miller(r["hkl"], r["termination"]), round(2 * r["gamma_relaxed"], 1)) for r in top3[c]], flush=True)
    print(f"   ANT (110) tilt {fa['top']['tilt_deg']:.1f} depth {fa['top']['depth_A']:.2f}; MA (100)T2 tilt "
          f"{fb['top']['tilt_deg']:.1f} depth {fb['top']['depth_A']:.2f}", flush=True)
    print(f"   least {L['area']:.0f} A2 {100 * L['strain']:.2f} % lined {built['least']['lined_up']}/{built['least']['n_sites']}; "
          f"pick {K['area']:.0f} A2 {100 * K['strain']:.2f} % rot {K['rotation_deg']:.1f} lined "
          f"{built['aligned']['lined_up']}/{built['aligned']['n_sites']}; atoms {it['n_atoms']}", flush=True)

    fig = plt.figure(figsize=(26, 15))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 26); ax.set_ylim(0, 15); ax.set_axis_off()
    W, H, G = 5.6, 5.8, 1.0                      # box width, height, gap
    xs = [0.4 + i * (W + G) for i in range(4)]
    y1, y2 = 7.85, 0.85
    # row 1, left to right
    _box(ax, xs[0], y1, W, H, 1, "Whole molecules, relaxed bulk",
         "CIF symmetry applied, molecules kept\nwhole; UMA-omc relaxes each cell")
    _box(ax, xs[1], y1, W, H, 2, "Cut every face",
         "every plane and termination, cut between\nmolecular layers; slabs ≥ 20 Å, relaxed → γ")
    _box(ax, xs[2], y1, W, H, 3, "Wulff construction",
         "relaxed γ of every face gives each crystal's\nshape; keep the three lowest-γ planes")
    _box(ax, xs[3], y1, W, H, 4, "Reacting groups exposed?",
         "is anthracene's central ring (C9/C10) or\nmaleic anhydride's C=C near the surface?")
    # row 2, right to left (snake): two double-width boxes
    wb = 2 * W + G
    _box(ax, xs[2], y2, wb, H, 5, "Coincident cell and registry",
         "Zur–McGill search on the 9 face pairs (cells ≤ 1500 Å², strain ≤ 3 %); pick the cell where every\n"
         "contact site has a C=C within 30°, then the sideways shift that lines up the most sites")
    _box(ax, xs[0], y2, wb, H, 6, "Choose the size and build",
         "whole layers on each side, 3 Å gap, vacuum above and below; strain shared")
    for i in range(3):
        _arrow(ax, (xs[i] + W + 0.08, y1 + H / 2), (xs[i + 1] - 0.08, y1 + H / 2))
    _arrow(ax, (xs[3] + W / 2, y1 - 0.08), (xs[3] + W / 2, y2 + H + 0.08))
    _arrow(ax, (xs[2] - 0.08, y2 + H / 2), (xs[0] + wb + 0.08, y2 + H / 2))

    def keynum(x, y, w, text, sub=None):
        ax.text(x + w / 2, y + 0.95 if sub else y + 0.55, text, ha="center", va="center", fontsize=19, fontweight="bold",
                color=INK, zorder=4)
        if sub:
            ax.text(x + w / 2, y + 0.35, sub, ha="center", va="center", fontsize=13, color=INK2, zorder=4)

    # 1: both unit cells
    for k, (code, xo) in enumerate((("ANTCEN", 0.25), ("MLEICA", 2.95))):
        a = _inset(fig, ax, xs[0] + xo, y1 + 1.45, 2.45, 2.85)
        draw_structure(a, whole_cell(code), rotation="-90x" if code == "ANTCEN" else "-90x,25y,10x",
                       cell=True, bond_width=1.3)
        ax.text(xs[0] + xo + 1.22, y1 + 1.3, NAME[code], ha="center", va="top", fontsize=13, color=INK)
    keynum(xs[0], y1 - 0.05, W, f"Z = 2 and Z = 4", f"UMA volume change {vch['ANTCEN']:+.2f} % / {vch['MLEICA']:+.1f} %".replace("-", "−"))

    # 2: maleic anhydride (1 0 0) T2 slab with its periodic cell (side view)
    s = fb["slab"]
    sa = Atoms(s["el"], positions=np.array(s["xyz"]).reshape(-1, 3), cell=np.array(s["cell"]).reshape(3, 3))
    a = _inset(fig, ax, xs[1] + 0.6, y1 + 1.4, W - 1.2, 2.55)
    draw_structure(a, sa.repeat((2, 1, 1)), rotation="-90x", bond_width=1.0, radius_scale=0.9, cell=True)
    ax.text(xs[1] + W / 2, y1 + 1.35, "maleic anhydride (1 0 0) T2 slab and cell", ha="center", va="top",
            fontsize=13, color=INK)
    keynum(xs[1], y1 - 0.05, W, f"{n_term} terminations", f"{n_slab} relaxed slabs, UMA-omc")

    # 3: Wulff shapes of both crystals from the relaxed surface energies
    for k, code in enumerate(("ANTCEN", "MLEICA")):
        _wulff(fig, ax, xs[2] + 0.35 + 2.55 * k, y1 + 1.55, 2.35, 2.35, code)
        ax.text(xs[2] + 0.35 + 2.55 * k + 1.17, y1 + 1.45, NAME[code], ha="center", va="top", fontsize=13, color=INK)
    keynum(xs[2], y1 - 0.05, W, "3 + 3 planes → 9 pairs", "relaxed γ, UMA-omc")

    # 4: two anthracene faces: (2 0 -1) exposes the central rings, the (0 0 1) plate face buries them
    for k, (hkl, rot, rep) in enumerate((([2, 0, -1], "90z,-90x", (2, 1, 1)), ([0, 0, 1], "-90x", (1, 1, 1)))):
        f = next(f for f in D["face_choice"]["ANTCEN"] if f["hkl"] == hkl and f["term"] == 0)
        s = f["slab"]
        sa = Atoms(s["el"], positions=np.array(s["xyz"]).reshape(-1, 3), cell=np.array(s["cell"]).reshape(3, 3))
        n0 = len(sa); hot = [i + r * n0 for r in range(int(np.prod(rep))) for i in s["hot"]]
        a = _inset(fig, ax, xs[3] + 0.25 + 2.65 * k, y1 + 1.5, 2.45, 2.45)
        draw_structure(a, sa.repeat(rep), rotation=rot, bond_width=0.9, radius_scale=0.85, highlight=hot)
        ax.text(xs[3] + 0.25 + 2.65 * k + 1.22, y1 + 1.45, f"anthracene {miller(hkl)}", ha="center", va="top",
                fontsize=13.5, color=INK, fontweight="bold")
    keynum(xs[3], y1 - 0.05, W, "exposed vs buried rings", "C9/C10 in full colour")

    # 5: the two surface lattices and their coincident cell
    R = P["registry"]; c = next(c for c in R["cells"] if c["aligned"])
    va, vb = np.array(R["va"]), np.array(R["vb"])
    ca, cb, c2 = np.array(c["ca"]), np.array(c["cb"]), np.array(c["cell2"])
    Ta = np.linalg.solve(ca, c2).T                     # maps A-frame vectors into the cell2 frame (rows: x' = T x)
    Tb = np.linalg.solve(cb, c2).T                     # B lattice, rotated and strained onto the same cell
    a = _inset(fig, ax, xs[2] + 0.35, y2 + 0.45, W - 0.9, 3.2)
    inv = np.linalg.inv(c2)
    for v_, T, col, ms, mk in ((va, Ta, ANT, 12, "o"), (vb, Tb, MAL, 6.5, "o")):
        g = np.array([i * v_[0] + j * v_[1] for i in range(-12, 13) for j in range(-12, 13)]) @ T.T
        f = g @ inv
        keep = (f > -0.02).all(1) & (f < 1.02).all(1)
        a.plot(g[keep, 0], g[keep, 1], mk, color=col, ms=ms, mec=SURF, mew=1, zorder=3 if col == MAL else 2)
    cc = np.array([[0, 0], c2[0], c2[0] + c2[1], c2[1], [0, 0]])
    a.plot(cc[:, 0], cc[:, 1], color=INK, lw=1.8, zorder=1)
    a.set_aspect("equal"); a.set_axis_off()
    ax.text(xs[2] + W / 2 + 0.25, y2 + 0.4, f"{n_cells} candidate cells; dots: anthracene / maleic anhydride lattice points",
            ha="center", va="top", fontsize=12, color=INK2)

    # 6: least strained vs Diels-Alder pick
    xc = xs[3] + 0.2
    for r_i, (lab, p, b, col) in enumerate((("least strained", L, built["least"], INK2),
                                            ("Diels–Alder pick", K, built["aligned"], INK))):
        yy = y2 + H - 2.3 - 1.35 * r_i
        sub = f"{p['area']:.0f} Å², {100 * p['strain']:.2f} %" + (f", rotated {p['rotation_deg']:.0f}°" if r_i else "")
        ax.text(xc, yy, lab, fontsize=15, fontweight="bold", color=col, va="top")
        ax.text(xc, yy - 0.5, sub, fontsize=14, color=col, va="top")
        ax.text(xs[3] + W - 0.4, yy + 0.02, f"{b['lined_up']} / {b['n_sites']}", fontsize=21, fontweight="bold", color=col,
                va="top", ha="right")
        ax.text(xs[3] + W - 0.4, yy - 0.6, "lined up", fontsize=12.5, color=INK2, ha="right", va="top")
    keynum(xs[3], y2 - 0.05, W, "9 pairs → 1 pick", "least-strained cell lines up nothing")

    # 6: the built interface, side view, coloured by species
    a = _inset(fig, ax, xs[0] + 0.3, y2 + 0.2, 6.1, 3.95)
    draw_structure(a, at, rotation="-90x", atom_colors=species_colors(slab), radius_scale=0.85, bonds=False,
                   cell=True)
    soften_edges(a, 0.25)
    tx = xs[0] + 6.8
    for r_i, (lab, val) in enumerate((("atoms", f"{it['n_atoms']:,}"), ("area", f"{it['area']:.0f} Å²"),
                                      ("strain", f"{100 * it['strain']:.2f} %"),
                                      ("anthracene (1 1 0)", f"{it['layers_a']} layers, {it['thick_a']:.1f} Å"),
                                      ("maleic anh. (1 0 0) T2", f"{it['layers_b']} layers, {it['thick_b']:.1f} Å"))):
        yy = y2 + H - 1.75 - 0.78 * r_i
        ax.text(tx, yy, lab, fontsize=13, color=INK2, va="top")
        ax.text(xs[0] + wb - 0.35, yy, val, fontsize=15, fontweight="bold", color=INK, va="top", ha="right")
    lg = xs[0] + 7.4
    ax.add_patch(plt.Rectangle((lg, y2 + H - 0.72), 0.35, 0.35, color=ANT))
    ax.text(lg + 0.5, y2 + H - 0.55, "anthracene", fontsize=13, va="center")
    ax.add_patch(plt.Rectangle((lg + 2.15, y2 + H - 0.72), 0.35, 0.35, color=MAL))
    ax.text(lg + 2.65, y2 + H - 0.55, "maleic anhydride", fontsize=13, va="center")

    ax.text(0.4, 14.75, "Building a crystal–crystal interface where a Diels–Alder reaction can happen", fontsize=24,
            fontweight="bold", color=INK, va="top")
    ax.text(0.4, 14.05, "anthracene (ANTCEN, P2₁/a) and maleic anhydride (MLEICA, P2₁2₁2₁); numbers for the recommended "
            "pair, anthracene (1 1 0) on maleic anhydride (1 0 0) T2", fontsize=15, color=INK2, va="top")
    footnote(fig, "UMA-omc throughout. Slabs and interfaces are rigid and bulk-terminated (no interface relaxation or MD yet). "
             "γ from relaxed slabs (20–50 Å fit). Lined up: C9···C10 and C=C\nmidpoints ≤ 1.5 Å apart in plane and axes "
             "≤ 30°, counted in the built interface (strain shared, best registry). Data: crystal builder showcase page.",
             y=0.035)
    save(fig, "16_interface_workflow")
    print(f"   16 done in {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------- 17. the recommended interface
def fig_recommended():
    t0 = time.time()
    at, slab, mol, it, v = interface(f"{REC}|aligned")
    react = reacting_atoms(at, slab, mol)
    top_a, bot_b, com = contact_layers(at, slab, mol, it["layers_a"], it["layers_b"])
    cell2 = np.array(v["cell"])[:2]
    pairs = lined_up(at, react, top_a, bot_b, cell2)
    za = max(at.positions[slab == 0, 2]); zb = min(at.positions[slab == 1, 2])
    print(f"interface {it['n_atoms']} atoms, contact layers {len(top_a)} anthracene / {len(bot_b)} maleic anhydride, "
          f"gap {zb - za:.2f} A, lined up {len(pairs)} of {len(top_a)} (page variant 0.5: {v['lined_up']}/{v['n_sites']})",
          flush=True)
    dz = [abs(at.positions[list(react[p[1]])].mean(0)[2] - at.positions[list(react[p[0]])].mean(0)[2]) for p in pairs]
    print(f"   C9/C10 to C=C height difference for lined-up pairs: {min(dz):.2f}-{max(dz):.2f} A", flush=True)

    fig = plt.figure(figsize=(22, 12.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[0.85, 1], height_ratios=[1, 1.1], wspace=0.25, hspace=0.18)

    # side view of the whole interface
    ax = fig.add_subplot(gs[:, 0])
    xy = draw_structure(ax, at, rotation="-90x", atom_colors=species_colors(slab), radius_scale=0.6, bond_width=0.6,
                        cell=True)
    soften_edges(ax, 0.35)
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    ya = xy[slab == 0, 1]; yb = xy[slab == 1, 1]
    ys = (ya.max() + yb.min()) / 2
    ax.annotate("", (x1 + 1.5, ya.min()), (x1 + 1.5, ya.max()), arrowprops=dict(arrowstyle="<->", color=INK2, lw=1.6),
                annotation_clip=False)
    ax.annotate("", (x1 + 1.5, yb.min()), (x1 + 1.5, yb.max()), arrowprops=dict(arrowstyle="<->", color=INK2, lw=1.6),
                annotation_clip=False)
    ax.text(x1 + 2.6, ya.mean(), f"anthracene (1 1 0)\n{it['layers_a']} layers, {it['thick_a']:.1f} Å", va="center",
            fontsize=15, color=INK)
    ax.text(x1 + 2.6, yb.mean(), f"maleic anhydride\n(1 0 0) T2\n{it['layers_b']} layers, {it['thick_b']:.1f} Å",
            va="center", fontsize=15, color=INK)
    ax.text(x1 + 2.6, ys, f"seam, {zb - za:.0f} Å gap", va="center", fontsize=13, color=INK2)
    ax.set_title("Side view, periodic cell", loc="left", fontsize=17)
    ax.text(0.0, -0.02, f"{it['n_atoms']:,} atoms   ·   {it['area']:.0f} Å²   ·   {100 * it['strain']:.2f} % strain   ·   "
            f"maleic anhydride rotated {it['rotation_deg']:.1f}°", transform=ax.transAxes, fontsize=15, color=INK,
            va="top", fontweight="bold")

    # zoom on the seam: a thin slice of the two contact layers through lined-up pairs, element colours
    axz = fig.add_subplot(gs[0, 1])
    P = at.positions
    hgt = lambda pr: abs(P[list(react[pr[1]])].mean(0)[2] - P[list(react[pr[0]])].mean(0)[2])
    k0 = min(pairs, key=hgt)[0]
    c0 = com[k0]
    contact = set(top_a) | set(bot_b)
    c2 = cell2[:, :2]; c2i = np.linalg.inv(c2)
    img = {}                                          # in-plane periodic image of each contact molecule nearest c0
    for k in contact:
        f = (com[k][:2] - c0[:2]) @ c2i
        img[k] = np.append(-np.round(f) @ c2, 0.0)
    keep = [k for k in contact if abs(com[k][1] + img[k][1] - c0[1]) < 5.5 and abs(com[k][0] + img[k][0] - c0[0]) < 15]
    idx = np.where([(s_, m) in set(keep) for s_, m in zip(slab, mol)])[0]
    hot = [i for k in keep for i in react[k]]
    sub = at[idx]
    sub.positions += np.array([img[(s_, m)] for s_, m in zip(slab[idx], mol[idx])])
    P = at.positions.copy()
    for k in keep:
        P[(slab == k[0]) & (mol == k[1])] += img[k]
    loc = {g: n for n, g in enumerate(idx)}
    xyz = draw_structure(axz, sub, rotation="-90x", highlight=[loc[i] for i in hot], bond_width=1.6)
    ext = []                                          # C9 / C10 to the two alkene carbons of each lined-up pair
    for ka, kb, _ in pairs:
        if ka in keep and kb in keep:
            ia, ja = react[ka]; ib, jb = react[kb]
            if np.linalg.norm(P[ia] - P[ib]) + np.linalg.norm(P[ja] - P[jb]) > np.linalg.norm(P[ia] - P[jb]) + np.linalg.norm(P[ja] - P[ib]):
                ib, jb = jb, ib
            ext += [(loc[ia], loc[ib]), (loc[ja], loc[jb])]
    for a_, b_ in ext:
        axz.plot(*xyz[[a_, b_]].T, color=INK, lw=1.8, ls=(0, (2, 2)), zorder=5)
    dd = [np.linalg.norm(sub.positions[a_] - sub.positions[b_]) for a_, b_ in ext]
    print(f"   seam slice: {len(keep)} molecules, {len(ext) // 2} lined-up pairs, C···C {min(dd):.1f}-{max(dd):.1f} A", flush=True)
    axz.set_title("The seam, a 11 Å slice of the two contact layers", loc="left", fontsize=17)
    lx = axz.get_xlim(); ly = axz.get_ylim()
    ha = [loc[i] for k in keep if k[0] == 0 for i in react[k]]
    hb = [loc[i] for k in keep if k[0] == 1 for i in react[k]]
    xa = xyz[ha][np.argmax(xyz[ha, 0])]; xb = xyz[hb][np.argmax(xyz[hb, 0])]
    tx = lx[1] + 1.0
    axz.annotate("maleic anhydride\nC=C carbons", xb, xytext=(tx, ly[1] - 0.18 * (ly[1] - ly[0])), ha="left", va="center",
                 fontsize=14, arrowprops=dict(arrowstyle="-", color=INK2, lw=1.2), annotation_clip=False)
    axz.annotate("anthracene\nC9/C10", xa, xytext=(tx, ly[0] + 0.18 * (ly[1] - ly[0])), ha="left", va="center",
                 fontsize=14, arrowprops=dict(arrowstyle="-", color=INK2, lw=1.2), annotation_clip=False)
    axz.text(tx, (ly[0] + ly[1]) / 2, f"dashed: lined-up pairs,\nC···C {min(dd):.0f}–{max(dd):.0f} Å before\nthe crystals collide",
             ha="left", va="center", fontsize=13, color=INK2)

    # top-down view of the two contact layers; anthracene drawn over maleic anhydride (depth offset only)
    axt = fig.add_subplot(gs[1, 1])
    sel = set(top_a) | set(bot_b)
    idx = np.where([(s_, m) in sel for s_, m in zip(slab, mol)])[0]
    sub = subset(at, idx)
    sub.positions[slab[idx] == 0, 2] += 40.0          # paint order: anthracene in front (x, y unchanged)
    col = species_colors(slab[idx])
    col[slab[idx] == 1] = 0.45 * col[slab[idx] == 1] + 0.55
    loc = {g: n for n, g in enumerate(idx)}
    for ka, kb, _ in pairs:
        for i in react[ka]:
            col[loc[i]] = to_rgb(INK)
    xyt = draw_structure(axt, sub, rotation="", atom_colors=col, radius_scale=0.8, bond_width=0.8, cell=True)
    for ka, kb, _ in pairs:
        m = xyt[[loc[i] for i in react[ka]]].mean(0)
        axt.add_patch(Circle(m, 2.2, fill=False, ec=INK, lw=1.8, zorder=6))
    axt.set_title(f"Looking down on the seam: {len(pairs)} of {len(top_a)} sites lined up", loc="left", fontsize=17)
    axt.text(1.02, 0.5, "blue: anthracene\ncontact layer\n(drawn on top)\n\npale orange:\nmaleic anhydride\ncontact layer\n\n"
             "rings: lined-up\nC9/C10 (black)", transform=axt.transAxes, fontsize=13, color=INK2, va="center")

    fig.suptitle("Anthracene (1 1 0) on maleic anhydride (1 0 0) T2: the Diels–Alder pick, as built", x=0.01, ha="left",
                 fontsize=21, fontweight="bold", y=0.99)
    footnote(fig, f"UMA-omc relaxed bulk cells; rigid bulk-terminated slabs, strain shared between the crystals, best registry, "
             f"{zb - za:.0f} Å gap, not yet relaxed. Reacting atoms found by geometry.\nLined up (page rule): C9···C10 and C=C "
             f"midpoints ≤ {THR} Å apart in plane, axes ≤ {AX_DEG:.0f}°. Blue: anthracene, orange: maleic anhydride.", y=0.04)
    save(fig, "17_recommended_interface")
    print(f"   17 done in {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------- 18. gallery of the nine face pairs
def fig_gallery():
    t0 = time.time()
    A = ["0,0,1", "2,0,-1", "1,1,0"]
    B = ["1,0,0T2", "1,0,1T0", "1,1,0T0"]
    fig, axs = plt.subplots(3, 3, figsize=(21, 21), gridspec_kw={"wspace": 0.1, "hspace": 0.32})
    for r, a in enumerate(A):
        for c, b in enumerate(B):
            key = f"{a}|{b}"
            kind = "aligned" if f"{key}|aligned" in D["interfaces"] else "least"
            at, slab, mol, it, v = interface(f"{key}|{kind}")
            ax = axs[r, c]
            draw_structure(ax, at, rotation=side_rotation(at), atom_colors=species_colors(slab), radius_scale=0.8,
                           bonds=False, cell=True)
            soften_edges(ax, 0.25)
            ln = sorted(np.linalg.norm(at.cell.array[:2], axis=1))
            pk = D["pairs9"][key]["picks"]["aligned"]
            is_pick = kind == "aligned" or pk["orientation_compatible"] == pk["n_sites"]
            lab = ("Diels–Alder pick" + (" = least strained" if kind == "least" else "")) if is_pick else "least strained"
            lab += "  (recommended)" if key == REC else ""
            ax.set_title(f"{lab}\n{it['n_atoms']:,} atoms, {it['area']:.0f} Å² ({ln[1]:.0f} × {ln[0]:.0f} Å), "
                         f"{100 * it['strain']:.2f} %\n"
                         f"{v['lined_up']} of {v['n_sites']} sites lined up", loc="left", fontsize=14,
                         fontweight="normal", color=INK, pad=8)
            print(f"   {key} {kind}: {it['n_atoms']} atoms {it['area']:.0f} A2 {100 * it['strain']:.2f} % "
                  f"lined {v['lined_up']}/{v['n_sites']}  ({time.time() - t0:.0f} s)", flush=True)
    for r, a in enumerate(A):
        axs[r, 0].text(-0.06, 0.5, "anthracene " + miller([int(x) for x in a.split(",")]), transform=axs[r, 0].transAxes,
                       rotation=90, ha="right", va="center", fontsize=17, fontweight="bold", color=INK)
    for c, b in enumerate(B):
        h, t = b.split("T")
        axs[0, c].text(0.0, 1.3, "maleic anhydride " + miller([int(x) for x in h.split(",")], int(t)),
                       transform=axs[0, c].transAxes, ha="left", va="bottom", fontsize=17, fontweight="bold", color=INK)
    fig.suptitle("Nine face pairs, built: anthracene below, maleic anhydride above", x=0.01, ha="left", fontsize=22,
                 fontweight="bold", y=0.975)
    footnote(fig, "UMA-omc; the three easiest cleavage planes of each crystal. Side views of the built interfaces (18 Å slabs, "
             "strain shared, best registry, rigid), seen along the shorter in-plane cell vector.\nDiels–Alder pick: the least-strained "
             "coincident cell (≤ 1500 Å², ≤ 3 %) in which every contact site has a C=C within 30°. Lined up: C9···C10 and C=C "
             "midpoints ≤ 1.5 Å apart in plane, axes ≤ 30°.", y=0.085)
    save(fig, "18_interface_gallery")
    print(f"   18 done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    want = set(sys.argv[1:]) or {"16", "17", "18"}
    if "16" in want:
        fig_workflow()
    if "17" in want:
        fig_recommended()
    if "18" in want:
        fig_gallery()
