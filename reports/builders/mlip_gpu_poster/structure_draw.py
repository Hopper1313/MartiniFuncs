"""Ball-and-stick structure drawing for poster figures (matplotlib, so it works in PNG and SVG).

    from structure_draw import draw_structure
    draw_structure(ax, atoms, rotation="-80x,10y", scale=1.0, highlight=None, cell=False)

Atoms are projected after an ASE-style rotation string; bonds come from covalent radii (scaled by
`bond_factor`) on the unwrapped coordinates, so molecules must be whole (wrap molecules, not atoms).
Everything is painted back to front, so nearer atoms and bonds cover farther ones.
"""
import numpy as np
from ase.data import covalent_radii
from ase.data.colors import jmol_colors
from ase.utils import rotate
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle

ATOM_R = {1: 0.22, 6: 0.36, 7: 0.36, 8: 0.36}       # drawn radii (A) for poster clarity


def _bonds(pos, Z, factor):
    """Covalent bonds (no periodic images), via a neighbour tree so thousands of atoms stay cheap."""
    from scipy.spatial import cKDTree
    r = covalent_radii[Z]
    pairs = cKDTree(pos).query_pairs(factor * 2 * r.max(), output_type="ndarray")
    if not len(pairs):
        return np.array([], int), np.array([], int)
    i, j = pairs[:, 0], pairs[:, 1]
    d = np.linalg.norm(pos[i] - pos[j], axis=1)
    keep = (d < factor * (r[i] + r[j])) & (d > 0.1)
    return i[keep], j[keep]


def draw_structure(ax, atoms, rotation="", scale=1.0, highlight=None, fade=None, cell=False,
                   bond_factor=1.15, bond_color="#555555", bond_width=2.2, extra_bonds=(), extra_style=None,
                   atom_colors=None, radius_scale=1.0, bonds=True):
    """Draw `atoms` on `ax` (axis turned off, equal aspect).

    highlight: indices drawn at full colour while the rest are faded (or `fade` indices faded).
    extra_bonds: (i, j) pairs drawn dashed (e.g. forming bonds), style dict in extra_style.
    cell: draw the projected unit cell edges.
    atom_colors: optional (N, 3) RGB array overriding element colours (e.g. colour by species).
    radius_scale: multiplies the drawn atom radii (use < 1 for thousands of atoms); bonds=False skips sticks.
    Returns the projected 2D positions (for annotations).
    """
    Z = atoms.numbers
    R = rotate(rotation) if rotation else np.eye(3)
    p0 = atoms.positions - atoms.positions.mean(0)
    pos = p0 @ R
    xy, depth = pos[:, :2] * scale, pos[:, 2]
    faded = np.zeros(len(atoms), bool)
    if highlight is not None:
        faded[:] = True
        faded[list(highlight)] = False
    if fade is not None:
        faded[list(fade)] = True
    col = np.array([jmol_colors[z] for z in Z])
    col[Z == 6] = (0.35, 0.35, 0.35)                     # darker carbon than jmol grey reads better
    if atom_colors is not None:
        col = np.asarray(atom_colors, float)[:, :3].copy()
    col = np.where(faded[:, None], 0.25 * col + 0.75, col)

    i, j = _bonds(atoms.positions, Z, bond_factor) if bonds else (np.array([], int), np.array([], int))
    items = []                                           # (depth, kind, payload)
    for a, b in zip(i, j):
        items.append(((depth[a] + depth[b]) / 2 - 0.01, "bond", (a, b)))
    for a in range(len(atoms)):
        items.append((depth[a], "atom", a))
    for d, kind, pl in sorted(items, key=lambda t: t[0]):
        if kind == "bond":
            a, b = pl
            c = "#cfcfcf" if (faded[a] and faded[b]) else bond_color
            ax.add_collection(LineCollection([xy[[a, b]]], colors=c, linewidths=bond_width * scale ** 0, zorder=2,
                                             capstyle="round"))
        else:
            a = pl
            r = ATOM_R.get(int(Z[a]), 0.5) * scale * radius_scale
            ax.add_patch(Circle(xy[a], r, facecolor=col[a], edgecolor="#222222" if not faded[a] else "#bbbbbb",
                                linewidth=0.8, zorder=3))
    st = dict(color="#191919", lw=2.0, ls=(0, (2, 2)), zorder=4)
    st.update(extra_style or {})
    for a, b in extra_bonds:
        ax.plot(*xy[[a, b]].T, **st)
    if cell:
        c = atoms.cell.array
        o = -atoms.positions.mean(0)
        corners = np.array([o + u * c[0] + v * c[1] + w * c[2] for u in (0, 1) for v in (0, 1) for w in (0, 1)])
        cp = (corners @ R)[:, :2] * scale
        for u in range(8):
            for v in range(u + 1, 8):
                if bin(u ^ v).count("1") == 1:
                    ax.plot(*cp[[u, v]].T, color="#888888", lw=1.0, zorder=1)
    ax.set_aspect("equal")
    ax.axis("off")
    pad = 1.0 * scale
    allxy = xy if not cell else np.vstack([xy, cp])
    ax.set_xlim(allxy[:, 0].min() - pad, allxy[:, 0].max() + pad)
    ax.set_ylim(allxy[:, 1].min() - pad, allxy[:, 1].max() + pad)
    return xy
