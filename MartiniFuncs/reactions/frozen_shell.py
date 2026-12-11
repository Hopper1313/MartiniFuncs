"""Barriers of an MD pair inside its frozen solvation shell.

The pair is cut out of an MD frame together with the whole molecules around it
(pairs.structures.get_pair_shell_clusters / workflows.postprocess.export_pairs
with a generous shell_radius); select_shell keeps the shell molecules that count
as the pair's environment. The shell is then frozen at its MD geometry while the
pair relaxes: reactant, a scan of the two forming distances, and a saddle-point
optimization, so that barrier = E(TS + shell) - E(R + shell).

This module currently holds the shell selection.
"""
import numpy as np
from ase import Atoms

from MartiniFuncs.recompute.fragments import SHELL_LABEL, Fragments

# Bondi van der Waals radii (Angstrom), J. Phys. Chem. 68, 441 (1964)
BONDI_RADII = {"H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47, "S": 1.80, "Cl": 1.75}


def _closest_contacts(cluster, pair_rows, molecule_rows):
    """Pairwise distances (n_molecule x n_pair) between a shell molecule's atoms and the pair's atoms."""
    x = cluster.positions
    return np.linalg.norm(x[molecule_rows][:, None, :] - x[pair_rows][None, :, :], axis=2)


def shell_contact_margins(cluster, *, role_labels=None, scale=1.3, radii=None):
    """For each shell molecule: min over atom pairs of d_ij - (r_i + r_j) with Bondi radii (Angstrom).

    Negative means the molecule's van der Waals surface overlaps the pair's.
    Returns (rows of each shell molecule, margins), in Fragments order.
    """
    radii = BONDI_RADII if radii is None else radii
    fragments = Fragments.from_structure(cluster, role_labels=role_labels, scale=scale)
    symbols = np.asarray(cluster.get_chemical_symbols())
    missing = sorted(set(symbols) - set(radii))
    if missing:
        raise ValueError(f"no van der Waals radius for {missing}")
    r = np.array([radii[s] for s in symbols])
    pair = fragments.pair
    rows, margins = [], []
    for _, molecule in fragments.shell_molecules():
        d = _closest_contacts(cluster, pair, molecule)
        margins.append(float((d - (r[molecule][:, None] + r[pair][None, :])).min()))
        rows.append(molecule)
    return rows, np.array(margins)


def select_shell(cluster, *, mode="contact", margin=0.8, radius=None, role_labels=None, scale=1.3, radii=None):
    """The pair plus the shell molecules that count as its environment, as a new finite cluster.

    mode "contact" (first neighbours): keep a shell molecule if any of its atoms
    is within r_i + r_j + margin of a pair atom (Bondi radii, Angstrom). The
    default margin 0.8 A is the minimum of the distribution of contact margins
    (shell_contact_margins) over the 47 ant20_ma20 pairs at 2.5 GPa / 400 K:
    a first-shell peak of overlapping molecules (-0.8 to 0 A) is separated
    from the second shell (rising from +1.4 A) there, like a first shell taken
    at the first minimum of a radial distribution function.
    mode "cutoff": keep it if any of its atoms is within `radius` (Angstrom) of a
    pair atom. Whole molecules are kept either way. The source cluster must have
    been cut with a shell at least that wide (for "contact", 2 * the largest
    radius + margin). The result has the pair rows first (in their order), then
    the kept shell molecules; per-atom arrays and info are carried over, with
    info shell_mode, shell_margin / shell_radius, n_shell (atoms) and
    n_shell_molecules, and the array source_row (row in the input cluster).
    """
    fragments = Fragments.from_structure(cluster, role_labels=role_labels, scale=scale)
    if mode == "contact":
        rows, margins = shell_contact_margins(cluster, role_labels=role_labels, scale=scale, radii=radii)
        keep = [r for r, m in zip(rows, margins) if m < margin]
    elif mode == "cutoff":
        if radius is None or not np.isfinite(radius) or radius <= 0:
            raise ValueError("mode 'cutoff' needs a positive radius")
        keep = [molecule for _, molecule in fragments.shell_molecules()
                if _closest_contacts(cluster, fragments.pair, molecule).min() < radius]
    else:
        raise ValueError("mode must be 'contact' or 'cutoff'")
    order = np.concatenate([fragments.pair, *keep]) if keep else np.asarray(fragments.pair)
    out = Atoms(np.asarray(cluster.get_chemical_symbols())[order].tolist(), positions=cluster.positions[order])
    for name, values in cluster.arrays.items():
        if name not in ("numbers", "positions"):
            out.new_array(name, np.asarray(values)[order])
    out.new_array("source_row", np.asarray(order, dtype=int))
    out.info.update(cluster.info)
    out.info.update(shell_mode=mode, n_shell=int(len(order) - len(fragments.pair)), n_shell_molecules=len(keep))
    if mode == "contact":
        out.info["shell_margin"] = float(margin)
    else:
        out.info["shell_radius"] = float(radius)
    if "pair_role" in out.arrays:
        roles = np.asarray(out.arrays["pair_role"]).astype(str)
        if not np.all(roles[len(fragments.pair):] == SHELL_LABEL):
            raise ValueError("selected shell rows are not all labelled shell")
    return out
