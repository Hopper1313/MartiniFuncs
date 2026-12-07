"""Map a reference structure (e.g. a transition state) onto the atoms of an exported MD pair.

cmcc-reactions' ForceOptimizer needs the reactant and the transition state in
one atom order. The reference carries a pair_role array (one label per
member, as the pair model's role_labels); each member of the MD pair is
matched to the reference member with the same label by its covalent bond
graph (element-preserving graph isomorphism), and among the
symmetry-equivalent matchings the one whose whole-pair geometry is closest
to the reference after best-fit superposition is used.
"""
from itertools import product

import numpy as np

from MartiniFuncs.structure.alignment import kabsch_rotation

MAX_COMBINATIONS = 100_000


def _bond_graph(symbols, xyz, scale):
    import networkx as nx
    from ase.data import atomic_numbers, covalent_radii
    radii = np.array([covalent_radii[atomic_numbers[s]] for s in symbols])
    graph = nx.Graph()
    graph.add_nodes_from((k, {"element": s}) for k, s in enumerate(symbols))
    distances = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    for a, b in zip(*np.nonzero(np.triu(distances < scale * (radii[:, None] + radii[None]), 1))):
        graph.add_edge(int(a), int(b))
    return graph


def _matchings(reference_graph, graph):
    """Each element-preserving isomorphism, as a list: reference node k -> graph node."""
    from networkx.algorithms import isomorphism
    matcher = isomorphism.GraphMatcher(reference_graph, graph, node_match=lambda a, b: a["element"] == b["element"])
    return [[mapping[k] for k in range(len(reference_graph))] for mapping in matcher.isomorphisms_iter()]


def superposition_rmsd(moving, target):
    """RMSD (Angstrom) of moving onto target after the best rotation and translation."""
    p, q = moving - moving.mean(axis=0), target - target.mean(axis=0)
    return float(np.sqrt(np.mean(np.sum((p @ kabsch_rotation(p, q) - q) ** 2, axis=1))))


def map_reference(pair, reference, *, role_labels, scale=1.3):
    """(order, rmsd): pair row order[k] is the atom matching reference row k.

    pair and reference are ASE Atoms with a pair_role array; role_labels are
    the two member labels. Each member's bond graph is built from its own
    geometry, so a reference whose members are bonded to each other (a
    product) still maps member by member; within a member the bonding must be
    the same in both. rmsd is the whole-pair superposition RMSD of the chosen
    matching (pair onto reference).
    """
    if len(pair) != len(reference):
        raise ValueError(f"The pair has {len(pair)} atoms, the reference {len(reference)}")
    roles = {name: np.asarray(atoms.arrays["pair_role"]).astype(str) for name, atoms in
             (("pair", pair), ("reference", reference)) if "pair_role" in atoms.arrays}
    if len(roles) != 2:
        raise ValueError("Both the pair and the reference need a pair_role array")
    symbols = {"pair": np.asarray(pair.get_chemical_symbols()),
               "reference": np.asarray(reference.get_chemical_symbols())}
    xyz = {"pair": pair.positions, "reference": reference.positions}
    per_member = []
    for label in role_labels:
        rows = {name: np.flatnonzero(roles[name] == label) for name in roles}
        if len(rows["pair"]) != len(rows["reference"]):
            raise ValueError(f"Member {label}: {len(rows['pair'])} atoms in the pair, "
                             f"{len(rows['reference'])} in the reference")
        graphs = {name: _bond_graph(symbols[name][rows[name]], xyz[name][rows[name]], scale) for name in rows}
        found = _matchings(graphs["reference"], graphs["pair"])
        if not found:
            raise ValueError(f"Member {label} of the pair does not match the reference's bonding")
        per_member.append((rows["reference"], [rows["pair"][m] for m in found]))
    if sum(len(rows) for rows, _ in per_member) != len(pair):
        raise ValueError(f"Some atoms are in neither member {role_labels}")
    if np.prod([len(m) for _, m in per_member]) > MAX_COMBINATIONS:
        raise ValueError("Too many symmetry-equivalent matchings to compare")
    best = None
    for choice in product(*(m for _, m in per_member)):
        order = np.empty(len(pair), dtype=int)
        for (reference_rows, _), pair_rows in zip(per_member, choice):
            order[reference_rows] = pair_rows
        rmsd = superposition_rmsd(xyz["pair"][order], xyz["reference"])
        if best is None or rmsd < best[1] - 1e-9:
            best = (order, rmsd)
    return best
