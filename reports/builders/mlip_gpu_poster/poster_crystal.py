"""Poster figures for the crystal builder work (surfaces, shapes, interfaces), from the data embedded in
reports/crystal_builder_showcase.html (the <script id="data"> JSON). Model: UMA-omc throughout.

    python reports/builders/mlip_gpu_poster/poster_crystal.py

Writes PNG (300 dpi) and SVG to reports/poster_figures/:
  11_surface_energy_vs_removal   relaxed gamma per face next to the single-molecule removal energy
  12_three_crystal_shapes        BFDH / Wulff (relaxed gamma, 20-50 A fit) / attachment-energy growth habits
  13_interface_strain_vs_alignment  candidate cells of anthracene (1 1 0) | maleic anhydride (1 0 0) T2
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import plt, np, save, INK, INK2, GRID, SURF   # also applies the rcParams

from ase import Atoms
from structure_draw import draw_structure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

PAGE = Path(__file__).resolve().parents[2] / "crystal_builder_showcase.html"
ANT, MAL = "#257de0", "#f47230"                     # species colours (STYLE.md)
AQUA = "#00b894"
NAME = {"ANTCEN": "Anthracene", "MLEICA": "Maleic anhydride"}
SPC = {"ANTCEN": ANT, "MLEICA": MAL}
KJ_PER_EV = 96.48533212


def load():
    h = PAGE.read_text(encoding="utf-8")
    tag = '<script id="data" type="application/json">'
    i = h.index(tag) + len(tag)
    print("loaded page data", flush=True)
    return json.loads(h[i:h.index("</script>", i)])


D = load()


def miller(hkl, term=None):
    s = "(" + " ".join(f"{abs(x)}̅" if False else (str(x) if x >= 0 else f"−{abs(x)}") for x in hkl) + ")"
    return s if term is None else f"{s} T{term}"


def footnote(fig, text, y=-0.02):
    fig.text(0.01, y, text, fontsize=12, color=INK2, ha="left", va="top")


# ---------------------------------------------------------------- 11. surface energy vs removal energy
def fig_gamma_vs_removal():
    rows = {}
    for code in ("ANTCEN", "MLEICA"):
        relaxed = {(tuple(r["hkl"]), r["termination"]): r for r in D["crystals"][code]["uma"]["relaxed"]}
        out = []
        for rs in D["removal_sites"][code]:
            key = (tuple(rs["hkl"]), rs["termination"])
            g = relaxed[key]
            ad = [s["adiabatic_kJ_mol"] for s in rs["sites"]]
            ratio = [s["adiabatic_over_lattice"] for s in rs["sites"]]
            elatt = -rs["sites"][0]["lattice_energy_eV"] * KJ_PER_EV
            out.append(dict(hkl=rs["hkl"], term=rs["termination"], g=1000 * g["gamma_J_m2"],
                            g0=1000 * g["gamma_unrelaxed_J_m2"], ad=ad, ratio=ratio, elatt=elatt))
        out.sort(key=lambda r: r["g"])                     # lowest gamma on top
        rows[code] = out
        relax_max = 1000 * max(r["gamma_unrelaxed_J_m2"] - r["gamma_J_m2"] for r in D["crystals"][code]["uma"]["relaxed"])
        print(f"{code}: |E_latt| {out[0]['elatt']:.2f} kJ/mol, max relaxation {relax_max:.2f} mJ/m2", flush=True)
        for r in out:
            print(f"   {miller(r['hkl'], r['term']):16s} gamma {r['g']:6.1f} (unrelaxed {r['g0']:6.1f})  removal "
                  + ", ".join(f"{a:.1f} ({q:.2f})" for a, q in zip(r["ad"], r["ratio"])), flush=True)

    fig = plt.figure(figsize=(17, 10))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.8], height_ratios=[5, 6], wspace=0.12, hspace=0.5)
    XR = {"ANTCEN": (95, 190), "MLEICA": (70, 135)}
    for row, code in enumerate(("ANTCEN", "MLEICA")):
        out, col = rows[code], SPC[code]
        n = len(out)
        y = np.arange(n)[::-1]
        axg = fig.add_subplot(gs[row, 0]); axr = fig.add_subplot(gs[row, 1], sharey=axg)
        g = [r["g"] for r in out]; g0 = [r["g0"] for r in out]
        gmax = 205 if code == "MLEICA" else 150
        axg.barh(y, g, 0.62, color=col, edgecolor=SURF, linewidth=2, zorder=2)
        axg.scatter(g0, y, marker="|", s=420, color=INK, linewidths=2.2, zorder=3)
        for yy, gg, gu in zip(y, g, g0):
            axg.text(gu + 0.02 * gmax, yy, f"{gg:.1f}", va="center", ha="left", fontsize=13, color=INK, zorder=4)
        axg.set_yticks(y)
        axg.set_yticklabels([miller(r["hkl"], r["term"] if code == "MLEICA" else None) for r in out], color=INK)
        axg.tick_params(axis="y", length=0)
        axg.grid(axis="y", visible=False)
        axg.set_xlim(0, gmax)
        axg.set_xlabel("surface energy γ (mJ/m²)")
        axg.set_title(f"{NAME[code]}: relaxed γ", loc="left")
        rmax = max(gu - gg for gu, gg in zip(g0, g))
        axg.text(0.99, 0.015, f"| = unrelaxed (relaxing: up to −{rmax:.0f} mJ/m²)" if code == "MLEICA"
                 else f"| = unrelaxed (changes < {rmax + 0.05:.1f} mJ/m²)", transform=axg.transAxes, ha="right",
                 va="bottom", fontsize=12, color=INK2)

        for yy, r in zip(y, out):
            axr.plot([min(r["ad"]), max(r["ad"])], [yy, yy], color=col, lw=2, alpha=0.5, zorder=2)
            axr.scatter(r["ad"], [yy] * len(r["ad"]), s=110, color=col, edgecolors=SURF, linewidths=2, zorder=3)
        axr.tick_params(axis="y", left=False, labelleft=False)
        axr.grid(axis="y", visible=False)
        axr.set_xlim(*XR[code])
        axr.set_xlabel("adiabatic removal energy (kJ/mol)")
        axr.set_title("removing one surface molecule", loc="left")
        el = out[0]["elatt"]
        axr.axvline(el, color=INK2, lw=1.5, ls="--", zorder=1)
        axr.text(el + 1, y[-1] - 0.6, f"|E_latt| {el:.1f}", fontsize=12, color=INK2, va="center", ha="left")
        axg.set_ylim(-0.85, n - 0.4)
        if code == "ANTCEN":
            top = out[0]
            axr.annotate("lowest γ, costliest removal" + chr(10) + f"{max(top['ad']):.1f} kJ/mol = {max(top['ratio']):.2f} |E_latt|",
                         (max(top["ad"]), y[0]), xytext=(-14, 0), textcoords="offset points", ha="right", va="center",
                         fontsize=13, color=INK, fontweight="bold")
        else:
            axr.text(0.99, 0.02, "dots: distinct surface sites", transform=axr.transAxes, ha="right", va="bottom",
                     fontsize=12, color=INK2)

    # anthracene (0 0 1) slab, side view
    axs = fig.add_subplot(gs[:, 2])
    rs = D["removal_sites"]["ANTCEN"][0]
    assert rs["hkl"] == [0, 0, 1]
    I = rs["intact"]
    at = Atoms(I["el"], positions=np.array(I["xyz"]).reshape(-1, 3))
    mol_site = rs["sites"][0]["molecule"]
    mol = np.array(I["mol_id"]); layer = np.array(I["layer"])
    pos = at.positions
    zc = {m: pos[mol == m, 2].mean() for m in set(mol.tolist())}
    top_layer = max(set(layer.tolist()), key=lambda L: np.mean([zc[m] for m in set(mol[layer == L].tolist())]))
    print("slab: top layer", top_layer, "removed molecule", mol_site, flush=True)
    # deeper layers faded, the exposed layer in full colour; the removed molecule is pointed out
    xy = draw_structure(axs, at, rotation="-90x", highlight=np.where(layer == top_layer)[0], bond_width=1.4)
    sel = mol == mol_site
    tip = xy[sel][np.argmax(xy[sel, 1])]
    axs.annotate("removed\nmolecule", tip, xytext=(tip[0], tip[1] + 6), ha="center", va="bottom", fontsize=13,
                 color=INK, arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.5))
    axs.set_ylim(axs.get_ylim()[0], tip[1] + 11)
    axs.set_title("Anthracene (0 0 1) slab, side view", loc="left", fontsize=16)
    axs.text(0.5, -0.03, "exposed layer in colour, deeper layers faded",
             transform=axs.transAxes, ha="center", va="top", fontsize=12, color=INK2)

    fig.suptitle("Lowest surface energy is not the easiest molecule to remove", x=0.01, ha="left", fontsize=20,
                 fontweight="bold", y=0.995)
    ea, em = rows["ANTCEN"][0]["elatt"], rows["MLEICA"][0]["elatt"]
    footnote(fig, f"UMA-omc. γ from relaxed slabs (bar) vs cleaved (| mark); maleic anhydride faces at the termination used for removal. "
             f"Removal: adiabatic (relaxed slab and relaxed vacancy slab).\n|E_latt| = {ea:.1f} (anthracene), {em:.1f} kJ/mol (maleic anhydride), UMA-omc. "
             f"No experimental reference.", y=0.02)
    save(fig, "11_surface_energy_vs_removal")


# ---------------------------------------------------------------- 12. three crystal shapes
FAMCOL = {"ANTCEN": {"0,0,1": ANT, "1,1,0": AQUA, "1,1,-1": MAL},
          "MLEICA": {"1,1,0": ANT, "1,0,1": AQUA, "0,1,0": MAL}}
GREYS = ["#cfcfcf", "#bdbdbd", "#dddddd", "#c6c6c6", "#e6e6e6", "#b4b4b4"]
METHODS = [("bfdh", "BFDH (geometry only)"), ("fit", "Wulff, relaxed γ"), ("growth", "Attachment-energy growth")]
ELEV, AZIM = 22, -58


def _faces(w):
    """Group triangles into planar facets (same family, normal and plane offset within tolerance) and order
    each facet's vertices around its centre (facets of a Wulff shape are convex)."""
    groups = []
    for t in w["tris"]:
        p = np.array(t["p"]).reshape(3, 3)
        nrm = np.cross(p[1] - p[0], p[2] - p[0])
        if np.linalg.norm(nrm) < 1e-12:
            continue
        nrm /= np.linalg.norm(nrm)
        if np.dot(nrm, p.mean(0)) < 0:
            nrm = -nrm
        d = float(np.dot(nrm, p.mean(0)))
        for g in groups:
            if g["f"] == t["f"] and np.dot(g["n"], nrm) > 0.9 and np.abs(p @ g["n"] - g["d"]).max() < 2e-3:
                g["pts"].extend(p); break
        else:
            groups.append({"f": t["f"], "n": nrm, "d": d, "pts": list(p)})
    out = []
    for g in groups:
        pts = np.array(g["pts"])
        keep = []
        for q in pts:                                    # merge duplicate vertices (3-decimal data)
            if not any(np.linalg.norm(q - k) < 2e-3 for k in keep):
                keep.append(q)
        pts = np.array(keep)
        if len(pts) < 3:
            continue
        c = pts.mean(0); n = g["n"]
        u = pts[0] - c; u -= n * np.dot(u, n); u /= np.linalg.norm(u); v = np.cross(n, u)
        ang = np.arctan2((pts - c) @ v, (pts - c) @ u)
        out.append((g["f"], n, pts[np.argsort(ang)]))
    return out


def fig_shapes():
    view = np.array([np.cos(np.radians(ELEV)) * np.cos(np.radians(AZIM)),
                     np.cos(np.radians(ELEV)) * np.sin(np.radians(AZIM)), np.sin(np.radians(ELEV))])
    light = np.array([0.3, -0.5, 0.8]); light /= np.linalg.norm(light)
    fig = plt.figure(figsize=(15, 11))
    AXW, AXH = 0.30, 0.34
    ROWY = {0: 0.525, 1: 0.10}
    for row, code in enumerate(("ANTCEN", "MLEICA")):
        W = D["crystals"][code]["wulff"]
        fc = FAMCOL[code]
        y0 = ROWY[row]
        for colm, (src, title) in enumerate(METHODS):
            w = W[src]
            fams = [",".join(map(str, f)) for f in w["families"]]
            fr = w["fractions"]
            dom = max(fr, key=fr.get)
            print(f"{code} {src}: " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in sorted(fr.items(), key=lambda kv: -kv[1]) if v > 0.001),
                  flush=True)
            x0 = 0.06 + colm * 0.315
            ax = fig.add_axes([x0, y0, AXW, AXH], projection="3d")
            polys, cols = [], []
            grey_i = {}
            allp = []
            for f, n, pts in _faces(w):
                allp.append(pts)
                if np.dot(n, view) <= 1e-6:                 # back-face culling: convex body, only front facets
                    continue
                key = fams[f]
                base = fc.get(key)
                if base is None:
                    base = GREYS[grey_i.setdefault(key, len(grey_i)) % len(GREYS)]
                rgb = np.array(plt.matplotlib.colors.to_rgb(base))
                shade = 0.72 + 0.28 * max(0.0, float(np.dot(n, light)))
                polys.append(pts); cols.append(np.clip(rgb * shade + (1 - shade) * 0.15, 0, 1))
            pc = Poly3DCollection(polys, facecolors=cols, edgecolors=INK, linewidths=1.0)
            ax.add_collection3d(pc)
            P = np.vstack(allp); c = (P.max(0) + P.min(0)) / 2; r = np.linalg.norm(P - c, axis=1).max() * 0.8
            ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
            ax.set_box_aspect((1, 1, 1), zoom=1.3); ax.view_init(elev=ELEV, azim=AZIM); ax.set_axis_off()
            ax.set_proj_type("ortho")
            if row == 0:
                fig.text(x0 + 0.01, 0.935, title, fontsize=17, fontweight="bold", va="bottom")
            fig.text(x0 + 0.01, y0 + AXH + (0.025 if row else -0.035), f"largest: {miller(list(map(int, dom.split(','))))} {100 * fr[dom]:.1f} %",
                     fontsize=15, color=INK, va="bottom")
        fig.text(0.012, y0 + AXH / 2, NAME[code], fontsize=18, fontweight="bold", rotation=90, va="center", ha="center")
        # family key for the row
        ky = y0 - 0.012
        x = 0.26
        for key, colr in list(fc.items()) + [("other", GREYS[0])]:
            fig.patches.append(plt.Rectangle((x, ky - 0.009), 0.013, 0.018, transform=fig.transFigure, color=colr))
            fig.text(x + 0.018, ky, "other faces" if key == "other" else miller(list(map(int, key.split(",")))),
                     fontsize=14, va="center", color=INK2 if key == "other" else INK)
            x += 0.13
    fig.text(0.01, 1.02, "Maleic anhydride's habit depends on the model; anthracene stays a (0 0 1) plate", ha="left",
             va="top", fontsize=20, fontweight="bold")
    footnote(fig, "UMA-omc. BFDH: 1/d_eff. Wulff: lowest relaxed γ per face from a linear fit over 20–50 Å slabs. "
             "Growth: rate ∝ |E_att| per molecule (slow vapour growth).\nFaces coloured by Miller family; same view for all six. "
             "Anthracene Wulff: (0 0 1) 32.7 % only narrowly ahead of (1 1 0) 30.1 %.", y=0.05)
    save(fig, "12_three_crystal_shapes")


# ---------------------------------------------------------------- 13. interface: strain vs Diels-Alder alignment
AX_DEG, THR = 30.0, 1.5                                # page's rule: C=C within 30 deg, within 1.5 A in plane


def _axang(A, B):
    """Angle (deg) between in-plane axes, for every A x B pair."""
    num = np.abs(A[:, None, 3] * B[None, :, 3] + A[:, None, 4] * B[None, :, 4])
    den = np.hypot(A[:, 3], A[:, 4])[:, None] * np.hypot(B[:, 3], B[:, 4])[None, :]
    return np.degrees(np.arccos(np.clip(num / np.where(den == 0, 1, den), 0, 1)))


def _lined(c, s1, s2):
    """Number of anthracene sites with a parallel-enough C=C within THR in plane (page's regEval), and the mask."""
    cl = np.array(c["cell2"]); inv = np.linalg.inv(cl)
    A = np.array(c["ant"]); B = np.array(c["ma"])
    sh = s1 * cl[0] + s2 * cl[1]
    d = (B[None, :, :2] + sh) - A[:, None, :2]
    f = d @ inv; f -= np.round(f)
    dist = np.linalg.norm(f @ cl, axis=2)
    ok = ((dist <= THR) & (_axang(A, B) <= AX_DEG)).any(1)
    return int(ok.sum()), ok


def fig_interface():
    P = D["pairs9"]["1,1,0|1,0,0T2"]
    cells = P["registry"]["cells"]
    grid = np.arange(0, 1, 0.02)
    pts = []
    for c in cells:
        A = np.array(c["ant"]); B = np.array(c["ma"])
        oc = int((_axang(A, B) <= AX_DEG).any(1).sum())
        best = max((_lined(c, s1, s2)[0] for s1 in grid for s2 in grid), default=0) if oc else 0
        pts.append(dict(area=c["area"], strain=100 * c["strain"], rot=c["rotation_deg"], n=len(c["ant"]), oc=oc,
                        lined=best, least=c["least_strain"], pick=c["aligned"], most_lined=c["most_lined"]))
    for p in pts:
        print(f"   cell {p['area']:7.1f} A2  {p['strain']:.2f} %  rot {p['rot']:7.1f}  aligned {p['oc']:2d}/{p['n']}  "
              f"lined {p['lined']:2d}{'  LEAST' if p['least'] else ''}{'  PICK' if p['pick'] else ''}", flush=True)
    built = P["built"]

    fig = plt.figure(figsize=(16, 7.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.18)
    ax = fig.add_subplot(gs[0])
    others = [p for p in pts if not (p["least"] or p["pick"])]
    ax.scatter([p["strain"] for p in others], [100 * p["lined"] / p["n"] for p in others],
               s=[p["area"] / 6 for p in others], color="#b9b9b9", edgecolors=SURF, linewidths=1.5, zorder=2)
    L = next(p for p in pts if p["least"]); K = next(p for p in pts if p["pick"])
    Lb, Kb = built["least"], built["aligned"]
    ax.scatter([L["strain"]], [100 * Lb["lined_up"] / Lb["n_sites"]], s=L["area"] / 6, color=INK, edgecolors=SURF,
               linewidths=2, zorder=3)
    ax.scatter([K["strain"]], [100 * Kb["lined_up"] / Kb["n_sites"]], s=K["area"] / 6, color=AQUA, edgecolors=SURF,
               linewidths=2, zorder=3)
    ax.annotate(f"least strained\n{L['area']:.0f} Å², {L['strain']:.2f} %\n{Lb['lined_up']} of {Lb['n_sites']} sites lined up",
                (L["strain"], 0), xytext=(18, 46), textcoords="offset points", fontsize=13, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    ax.annotate(f"Diels–Alder pick\n{K['area']:.0f} Å², {K['strain']:.2f} %, MA rotated {K['rot']:.1f}°\n"
                f"{Kb['lined_up']} of {Kb['n_sites']} sites lined up",
                (K["strain"], 100 * Kb["lined_up"] / Kb["n_sites"]), xytext=(20, -6), textcoords="offset points",
                fontsize=13, fontweight="bold", va="top")
    M = next(p for p in pts if p["most_lined"])
    ax.annotate(f"most lined up\n{M['lined']} of {M['n']} at {M['strain']:.2f} %", (M["strain"], 100 * M["lined"] / M["n"]),
                xytext=(0, 14), textcoords="offset points", ha="center", va="bottom", fontsize=12, color=INK2)
    ax.text(2.97, 1.5, "other coincident cells (dot area ∝ cell area)", ha="right", fontsize=12, color=INK2)
    ax.set_xlim(0.4, 3.1); ax.set_ylim(-4, 62)
    ax.set_xlabel("lattice mismatch strain (%)")
    ax.set_ylabel("contact sites lined up (%)")
    ax.set_title("Lowest strain lines up no reacting pairs", loc="left")

    # registry map of the built Diels-Alder pick
    axm = fig.add_subplot(gs[1])
    c = next(c for c in cells if c["aligned"])
    s1, s2 = Kb["shift"]
    nl, ok = _lined(c, s1, s2)
    print(f"registry map: {nl} of {len(c['ant'])} lined up at the built shift {Kb['shift']}", flush=True)
    cl = np.array(c["cell2"]); inv = np.linalg.inv(cl)
    sh = s1 * cl[0] + s2 * cl[1]
    wrap = lambda xy: (lambda f: (f - np.floor(f)) @ cl)(np.asarray(xy) @ inv)
    corners = np.array([[0, 0], cl[0], cl[0] + cl[1], cl[1], [0, 0]])
    axm.plot(corners[:, 0], corners[:, 1], color=INK2, lw=1.5, zorder=1)
    h = 1.5
    for b in c["ma"]:
        x, y = wrap(np.array(b[:2]) + sh); v = np.array(b[3:5]); v = v / (np.linalg.norm(v) or 1)
        axm.plot([x - h * v[0], x + h * v[0]], [y - h * v[1], y + h * v[1]], color=MAL, lw=3, solid_capstyle="round", zorder=2)
    for a, good in zip(c["ant"], ok):
        x, y = wrap(np.array(a[:2])); v = np.array(a[3:5]); v = v / (np.linalg.norm(v) or 1)
        axm.plot([x - h * v[0], x + h * v[0]], [y - h * v[1], y + h * v[1]], color=ANT, lw=4.5, solid_capstyle="round", zorder=3)
        if good:
            axm.add_patch(plt.Circle((x, y), THR, fill=False, ec=INK, lw=1.8, zorder=4))
    axm.set_aspect("equal"); axm.set_axis_off()
    axm.set_title(f"Registry of the pick: {nl} of {len(c['ant'])} lined up", loc="left")
    lx = cl[:, 0].min() if cl[:, 0].min() < 0 else 0
    yb = min(0, cl[1][1], cl[0][1]) - 3.5
    axm.plot([lx, lx + 2.4], [yb, yb], color=ANT, lw=4.5); axm.text(lx + 3.2, yb, "anthracene C9···C10 axis", va="center", fontsize=13)
    axm.plot([lx, lx + 2.4], [yb - 3.2, yb - 3.2], color=MAL, lw=3); axm.text(lx + 3.2, yb - 3.2, "maleic anhydride C=C", va="center", fontsize=13)
    axm.add_patch(plt.Circle((lx + 1.2, yb - 6.4), 1.1, fill=False, ec=INK, lw=1.8))
    axm.text(lx + 3.2, yb - 6.4, "lined up (≤ 1.5 Å apart, ≤ 30°)", va="center", fontsize=13)
    axm.set_ylim(yb - 8, max(cl[:, 1].sum(), cl[:, 1].max()) + 1.5)

    fig.suptitle("Anthracene (1 1 0) on maleic anhydride (1 0 0) T2: trading strain for alignment", x=0.01, ha="left",
                 fontsize=20, fontweight="bold", y=1.02)
    footnote(fig, "Preliminary: rigid, unrelaxed bulk-terminated slabs (no interface relaxation or MD). Coincident cells ≤ 1500 Å², ≤ 3 % strain. "
             "Black/aqua: counts in the built 18 Å interfaces;\ngrey: best registry of each cell from a 0.02 grid search "
             "(page's rule: C=C ≤ 30° and ≤ 1.5 Å in plane from C9···C10). "
             f"Screening of the pick gave {P['picks']['aligned']['lined_up_best']} of 28. MA = maleic anhydride.", y=0.0)
    save(fig, "13_interface_strain_vs_alignment")


if __name__ == "__main__":
    fig_gamma_vs_removal(); fig_shapes(); fig_interface()
