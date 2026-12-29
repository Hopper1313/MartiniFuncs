"""Reactant and transition state of an MD pair under its MD external force, with cmcc-reactions.

The steps, per exported pair (pairs.extxyz, after recompute.ForceDecomposition):

1. F_MD (lammps_forces) is the total force on each atom in the MD frame.
2. F_int (isolated_forces) is the force on the pair evaluated alone.
3. F_ext = F_MD - F_int (environment_forces), on the pair rows: the push of
   the surroundings on the pair.
4. F_ext is cast into generalized forces on internal coordinates of the pair,
   f_q = pinv(B^T) F_ext with B = dq/dx at the MD geometry (InternalForce).
   The coordinates (pair_internal_coordinates) are the bonds, angles and
   dihedrals within each molecule plus intermolecular distances, so f_q
   carries the push of the molecules on each other. B^T f_q is F_ext without
   its net force and torque, which no internal coordinate can represent, and
   it does not depend on how the pair is oriented.
5. The pair is optimized on E(x) - f_q . q(x): at any geometry the applied
   Cartesian force is B(x)^T f_q (cmcc ForceOptimizer.reoptimize_with_force,
   reactant step, with the force as a callable).
6. The reference TS (same atoms, mapped onto the pair) is re-optimized under
   the same f_q, i.e. the force written on the TS's own internal coordinates
   (reoptimize_with_force, TS step). The barrier under force is
   E(TS) - E(R) - W, with W the work of the applied force from R to TS along a
   path on which each molecule moves as a body (body_path).

The same coordinate set is used for every pair of a system (it is built from
the reference), so f_q of different pairs can be compared coordinate by
coordinate. With redundant coordinates f_q is the minimum-norm solution.

cmcc-reactions comes from our fork (git submodule external/cmcc-reactions);
it calls Psience/McUtils for molecules, evaluators and optimizers; B comes
from McUtils (Numputils.internal_coordinate_tensors). Energies in this module
are eV, forces eV/Angstrom, positions Angstrom, angles radians; cmcc and
Psience work in Hartree and Bohr internally.

Psience's ASE evaluator applies a force by patching the calculator it was
given, permanently and once more on every optimization, and builds the
optimizer's Atoms without charge or spin. cmcc_evaluator hands Psience a
fresh proxy calculator each time instead (the UMA calculator itself is never
patched), and the proxy always sets atoms.info charge and spin.

cmcc's own way of carrying a Cartesian force to another geometry (force in
the TS frame, re-embedded at every step, reembed_displacements) is not used:
with Psience 1.4.13 the rotation it builds is not covariant (rotating a
structure does not rotate the applied force with it).
"""
from __future__ import annotations

import functools
import itertools
import json
from dataclasses import dataclass

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from MartiniFuncs.reactions.mapping import _bond_graph, map_reference, superposition_rmsd
from MartiniFuncs.recompute.fragments import Fragments
from MartiniFuncs.structure.alignment import kabsch_rotation

ENVIRONMENT_FORCES = "environment_forces"   # F_ext = F_MD - F_int, written by recompute.ForceDecomposition
N_INTERMOLECULAR = 12                       # intermolecular distances in the coordinate set
IMAGINARY_THRESHOLD = 50.0                  # cm^-1: frequencies below -threshold count as imaginary


def _units():
    from McUtils.Data import UnitsData
    bohr = UnitsData.convert("Angstroms", "BohrRadius")          # Bohr per Angstrom
    hartree = UnitsData.convert("ElectronVolts", "Hartrees")     # Hartree per eV
    return bohr, hartree


class ChargeSpinProxy(Calculator):
    """Energy and forces of an inner ASE calculator, with charge and spin always set in atoms.info.

    A new proxy is made for every Psience optimization, so the patch Psience
    applies to it for the external force dies with it. The forces are the
    model's raw forces: the copy the inner calculator sees carries no
    constraints (the caller's Atoms applies its own, once). They are returned
    as float64 (UMA gives float32): ASE constraints correct forces in place to
    absolute tolerances that float32 cannot reach (FixBondLengths, 1e-13).
    """
    implemented_properties = ["energy", "forces"]

    def __init__(self, inner, *, charge=0, spin=1):
        super().__init__()
        self.inner, self.charge, self.spin = inner, int(charge), int(spin)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        copy = self.atoms.copy()
        copy.set_constraint()
        copy.info.update(charge=self.charge, spin=self.spin)
        copy.calc = self.inner
        self.results = {"energy": float(copy.get_potential_energy()),
                        "forces": np.array(copy.get_forces(), dtype=np.float64)}


def cmcc_evaluator(symbols, calculator, *, charge=0, spin=1):
    """A Psience ASE energy evaluator for calculator that is safe for force-modified optimizations."""
    from Psience.Molecools.Evaluator import ASECalcEnergyEvaluator

    class CmccEvaluator(ASECalcEnergyEvaluator):
        def to_ase(self, gradient_modification_function=None, gradient_modification_mode="shift",
                   convert_modification_distances=True, convert_modification_energies=True,
                   orthogonal_projection_generator=None, **etc):
            proxy = ChargeSpinProxy(self.eval, charge=self.charge, spin=self.multiplicity)
            return self._modify_ase_calc(proxy, gradient_modification_function=gradient_modification_function,
                                         gradient_modification_mode=gradient_modification_mode,
                                         convert_modification_distances=convert_modification_distances,
                                         convert_modification_energies=convert_modification_energies,
                                         orthogonal_projection_generator=orthogonal_projection_generator)

        def prep_ase(self, coords):
            atoms = super().prep_ase(coords)
            atoms.calc = ChargeSpinProxy(self.eval, charge=self.charge, spin=self.multiplicity)
            return atoms

    return CmccEvaluator(list(symbols), calc=calculator, charge=charge, multiplicity=spin)


_UMA_CALCULATORS = {}


def register_uma_evaluator(name="uma-local"):
    """Register a Psience energy evaluator `name` that runs a local UMA checkpoint; returns its class.

    Psience's own "uma" evaluator downloads models by name (no network on the
    compute nodes) and, like every ASECalcEnergyEvaluator, drops charge and
    spin. This one is selected with a serializable spec, as cmcc stores it:

        {"method": "uma-local", "checkpoint": "/path/uma-s-1p2p1.pt", "device": "cuda",
         "task": "omol", "inference_settings": {"tf32": False}, "multiplicity": 1}

    The calculator (recompute.evaluation.uma_calculator) is loaded once per
    (checkpoint, device, task, inference_settings) and shared; every
    evaluation goes through a fresh ChargeSpinProxy, as in cmcc_evaluator.
    """
    from Psience.Molecools.Evaluator import ASECalcEnergyEvaluator, EnergyEvaluator
    existing = EnergyEvaluator.evaluator_registry.get(name)
    if existing is not None:
        return existing

    class LocalUMAEvaluator(ASECalcEnergyEvaluator):
        @classmethod
        def setup_calc(cls, *, checkpoint, device="cuda", task="omol", inference_settings=None, **_):
            from MartiniFuncs.recompute.evaluation import uma_calculator
            key = (str(checkpoint), str(device), str(task), json.dumps(inference_settings, sort_keys=True))
            if key not in _UMA_CALCULATORS:
                _UMA_CALCULATORS[key] = uma_calculator(checkpoint, task=task, device=device,
                                                       inference_settings=inference_settings)
            return _UMA_CALCULATORS[key]

        def to_ase(self, gradient_modification_function=None, gradient_modification_mode="shift",
                   convert_modification_distances=True, convert_modification_energies=True,
                   orthogonal_projection_generator=None, **etc):
            proxy = ChargeSpinProxy(self.eval, charge=self.charge, spin=self.multiplicity)
            return self._modify_ase_calc(proxy, gradient_modification_function=gradient_modification_function,
                                         gradient_modification_mode=gradient_modification_mode,
                                         convert_modification_distances=convert_modification_distances,
                                         convert_modification_energies=convert_modification_energies,
                                         orthogonal_projection_generator=orthogonal_projection_generator)

        def prep_ase(self, coords):
            atoms = super().prep_ase(coords)
            atoms.calc = ChargeSpinProxy(self.eval, charge=self.charge, spin=self.multiplicity)
            return atoms

    LocalUMAEvaluator.__name__ = LocalUMAEvaluator.__qualname__ = "LocalUMAEvaluator"
    EnergyEvaluator.register(name, LocalUMAEvaluator)
    return LocalUMAEvaluator


def psience_molecule(atoms, evaluator, *, charge=0, spin=1):
    """A Psience Molecule (Bohr coordinates) of ASE Atoms (Angstrom)."""
    from Psience.Molecools import Molecule
    bohr, _ = _units()
    return Molecule(atoms.get_chemical_symbols(), atoms.positions * bohr, charge=charge, spin=spin,
                    energy_evaluator=evaluator)


# ---- internal coordinates ---------------------------------------------------------------------------

def pair_internal_coordinates(reference, *, role_labels, scale=1.3, n_intermolecular=N_INTERMOLECULAR):
    """Internal coordinates of a pair, as McUtils specs (atom-index tuples in the reference's order).

    Within each member (rows of its pair_role label): every bond (covalent
    radii x scale, from the reference geometry), every angle between two bonds
    at an atom, every proper dihedral along a bond. Between the members: the
    n_intermolecular shortest heavy-atom distances of the reference (for a TS,
    the forming bonds first). Returns a list of 2-, 3- and 4-tuples.
    """
    symbols = np.asarray(reference.get_chemical_symbols())
    roles = np.asarray(reference.arrays["pair_role"]).astype(str)
    specs = []
    for label in role_labels:
        rows = np.flatnonzero(roles == label)
        graph = _bond_graph(symbols[rows], reference.positions[rows], scale)
        specs += [(rows[a], rows[b]) for a, b in graph.edges]
        specs += [(rows[a], rows[j], rows[b]) for j in graph.nodes
                  for a, b in itertools.combinations(sorted(graph[j]), 2)]
        specs += [(rows[a], rows[j], rows[k], rows[b]) for j, k in graph.edges
                  for a in graph[j] if a != k for b in graph[k] if b not in (j, a)]
    first, second = (np.flatnonzero((roles == label) & (symbols != "H")) for label in role_labels)
    distances = sorted((float(np.linalg.norm(reference.positions[i] - reference.positions[j])), i, j)
                       for i in first for j in second)
    specs += [(i, j) for _, i, j in distances[:n_intermolecular]]
    return [tuple(int(v) for v in spec) for spec in specs]


def forming_bonds(reference, *, role_labels, count=2):
    """The count shortest heavy-atom distances between the two members of the reference (TS: forming bonds)."""
    symbols = np.asarray(reference.get_chemical_symbols())
    roles = np.asarray(reference.arrays["pair_role"]).astype(str)
    first, second = (np.flatnonzero((roles == label) & (symbols != "H")) for label in role_labels)
    distances = sorted((float(np.linalg.norm(reference.positions[i] - reference.positions[j])), int(i), int(j))
                       for i in first for j in second)
    return tuple((i, j) for _, i, j in distances[:count])


@functools.lru_cache(maxsize=None)
def _dihedral_derivative_sign():
    """+1 or -1: the sign that makes McUtils' dihedral derivatives the derivatives of its dihedral values.

    McUtils 1.7.4.5 returns the derivative of minus the dihedral it reports;
    checked once by central differences on a fixed geometry, so a corrected
    McUtils is picked up automatically.
    """
    import McUtils.Numputils as nput
    x = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.0, 1.4, 0.0], [3.4, 1.6, 0.9]])
    spec = [(0, 1, 2, 3)]
    _, analytic = nput.internal_coordinate_tensors(x, spec, order=1)
    analytic = np.asarray(analytic, dtype=float).ravel()
    numeric = np.empty(x.size)
    for k in range(x.size):
        step = np.zeros(x.size)
        step[k] = 1e-6
        plus = nput.internal_coordinate_tensors(x + step.reshape(-1, 3), spec, order=1)[0]
        minus = nput.internal_coordinate_tensors(x - step.reshape(-1, 3), spec, order=1)[0]
        numeric[k] = (float(np.ravel(plus)[0]) - float(np.ravel(minus)[0])) / 2e-6
    for sign in (1.0, -1.0):
        if np.allclose(sign * analytic, numeric, atol=1e-5):
            return sign
    raise RuntimeError("McUtils dihedral derivatives match neither sign of the dihedral values")


def internal_values_and_derivatives(positions, specs):
    """(q, dq/dx): values (n_q; Angstrom, radians) and derivatives (3N, n_q) at positions (Angstrom).

    From McUtils internal_coordinate_tensors, with the dihedral columns made
    the derivatives of the dihedral values (_dihedral_derivative_sign).
    """
    import McUtils.Numputils as nput
    positions = np.asarray(positions, dtype=float)
    values, derivatives = nput.internal_coordinate_tensors(positions, specs, order=1)
    derivatives = np.asarray(derivatives, dtype=float).reshape(3 * len(positions), len(specs))
    dihedral = np.array([len(spec) == 4 for spec in specs])
    if dihedral.any():
        derivatives[:, dihedral] *= _dihedral_derivative_sign()
    return np.asarray(values, dtype=float), derivatives


def batched_values_and_derivatives(positions, specs):
    """internal_values_and_derivatives for many geometries at once: (P x n_q, P x 3N x n_q) from P x N x 3.

    The same quantities as McUtils gives (tested equal), vectorized over
    geometries and coordinates: McUtils loops over the coordinates in Python
    (about 0.4 s per geometry for a 33-atom pair) and cannot stack dihedrals.
    Used where many geometries are needed (the work along a path, averaging
    over frames); the optimizations use McUtils. The derivatives are complex-step
    derivatives, exact to rounding.
    """
    x = np.asarray(positions, dtype=float)
    points, size = len(x), x[0].size
    step = 1e-30
    shifted = np.repeat(x.reshape(points, 1, size), size, axis=1).astype(complex)
    shifted[:, np.arange(size), np.arange(size)] += 1j * step
    shifted = shifted.reshape(points * size, -1, 3)
    values, derivatives = np.empty((points, len(specs))), np.empty((points, size, len(specs)))

    def dot(a, b):
        return (a * b).sum(-1)

    def store(columns, value, derivative):
        values[:, columns] = value.reshape(points, size, -1)[:, 0]
        derivatives[:, :, columns] = derivative.reshape(points, size, -1)

    for n in (2, 3, 4):
        columns = np.array([k for k, spec in enumerate(specs) if len(spec) == n], dtype=int)
        if not len(columns):
            continue
        atoms = [shifted[:, rows] for rows in np.array([specs[k] for k in columns], dtype=int).T]
        if n == 2:
            v = atoms[0] - atoms[1]
            r = np.sqrt(dot(v, v))
            store(columns, r.real, r.imag / step)
        elif n == 3:
            u, w = atoms[0] - atoms[1], atoms[2] - atoms[1]
            c = dot(u, w) / np.sqrt(dot(u, u) * dot(w, w))
            store(columns, np.arccos(c.real), -c.imag / step / np.sqrt(1 - c.real ** 2))
        else:
            b1, b2, b3 = atoms[1] - atoms[0], atoms[2] - atoms[1], atoms[3] - atoms[2]
            n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
            y, z = -np.sqrt(dot(b2, b2)) * dot(b1, n2), dot(n1, n2)        # McUtils' sign of the dihedral
            store(columns, np.arctan2(y.real, z.real),
                  (z.real * y.imag - y.real * z.imag) / step / (y.real ** 2 + z.real ** 2))
    return values, derivatives


def work_coefficients(specs, path, masses, first, second):
    """c with W = c . f_q: the work along path of the re-projected force of any f_q (eV; one value per spec).

    c_k is int P(x) dq_k/dx . dx along the path (P x N x 3 geometries, trapezoid
    rule), i.e. the change of coordinate k with the motions removed that
    fragment_shear_projector removes. c_k f_k is coordinate k's share of the
    work, and for many f_q (frames, pairs) c needs computing only once.
    """
    path = np.asarray(path, dtype=float)
    _, bt = batched_values_and_derivatives(path, specs)
    kept = np.array([fragment_shear_projector(x, masses, first, second) @ b for x, b in zip(path, bt)])
    steps = np.diff(path, axis=0).reshape(len(path) - 1, -1)
    return np.einsum("pi,piq->q", steps, 0.5 * (kept[1:] + kept[:-1]))


@dataclass(frozen=True)
class InternalForce:
    """A constant generalized force f_q (eV per Angstrom or per radian) on internal coordinates specs."""
    specs: tuple
    generalized: np.ndarray

    @classmethod
    def from_cartesian(cls, specs, positions, forces, *, rcond=1e-8):
        """f_q = pinv(B^T) F at positions: B^T f_q is F without its net force and torque."""
        _, bt = internal_values_and_derivatives(positions, specs)
        rank = np.linalg.matrix_rank(bt, tol=1e-6)
        if rank != 3 * len(positions) - 6:
            raise ValueError(f"The internal coordinates span {rank} of the {3 * len(positions) - 6} internal "
                             f"degrees of freedom; add coordinates")
        return cls(tuple(specs), np.linalg.pinv(bt, rcond=rcond) @ np.asarray(forces, dtype=float).ravel())

    def cartesian(self, positions):
        """The Cartesian force B(x)^T f_q (N x 3, eV/Angstrom) at positions (Angstrom)."""
        _, bt = internal_values_and_derivatives(positions, self.specs)
        return (bt @ self.generalized).reshape(-1, 3)

    def work(self, start, end):
        """f_q . (q(end) - q(start)) in eV; dihedral differences wrapped into (-pi, pi]."""
        q0, _ = internal_values_and_derivatives(start, self.specs)
        q1, _ = internal_values_and_derivatives(end, self.specs)
        delta = q1 - q0
        dihedral = np.array([len(s) == 4 for s in self.specs])
        delta[dihedral] = (delta[dihedral] + np.pi) % (2 * np.pi) - np.pi
        return float(self.generalized @ delta)

    def scaled(self, factor):
        return InternalForce(self.specs, self.generalized * float(factor))


def _whole_rigid_displacements(x, m):
    """3N x 6: translations and rotations (about the centre of mass) of all atoms together."""
    centre = (m[:, None] * x).sum(0) / m.sum()
    columns = []
    for k in np.eye(3):
        columns.append(np.tile(k, len(x)))
    for k in np.eye(3):
        columns.append(np.cross(k, x - centre).ravel())
    return np.array(columns).T


def fragment_shear_projector(positions, masses, first, second):
    """Force projector (3N x 3N): of the two fragments' 12 rigid motions, keep only the squeeze.

    The relative rigid motions of fragment `second` against `first` come from
    McUtils orientation_expansion (what cmcc's remove_fragment_transrot
    projects out: 3 relative translations + 3 relative rotations); with the 6
    whole-pair translations/rotations they span all 12 rigid motions of the
    two fragments. The squeeze, the relative translation along the line between
    the fragments' centres of mass, is kept; the other 11 (whole-pair
    translations and rotations, 2 shear, 3 relative rotations) are removed.
    Everything is done in the mass metric (the removed part is m_i times a
    rigid acceleration, as an inertial force would be), so F' = P F has no net
    force or torque, no torque on either fragment about its own centre of mass
    and no relative force across the line of centres, while the generalized
    force on the squeeze and on every vibration within either fragment (those
    are mass-orthogonal to the fragment's rigid motions) is that of F. A
    Euclidean trans/rot projection of F' (InternalForce.from_cartesian)
    changes nothing.
    """
    import McUtils.Numputils as nput
    x = np.asarray(positions, dtype=float)
    m = np.asarray(masses, dtype=float)
    first, second = np.asarray(first, dtype=int), np.asarray(second, dtype=int)
    n = 3 * len(x)
    w = np.repeat(m, 3)                                   # mass metric (diagonal)
    sq = np.sqrt(w)
    relative = np.asarray(nput.orientation_expansion(x, first, second, masses=m)[1], dtype=float).reshape(-1, n).T
    overall = _whole_rigid_displacements(x, m)
    rigid = np.hstack([relative, overall])
    if np.linalg.matrix_rank(sq[:, None] * rigid, tol=1e-8) != 12:
        raise ValueError("the fragments' rigid motions do not span 12 directions")
    m1, m2 = m[first].sum(), m[second].sum()
    c1 = (m[first, None] * x[first]).sum(0) / m1
    c2 = (m[second, None] * x[second]).sum(0) / m2
    axis = (c2 - c1) / np.linalg.norm(c2 - c1)
    squeeze = np.zeros_like(x)
    squeeze[first] = -axis * m2 / (m1 + m2)
    squeeze[second] = axis * m1 / (m1 + m2)
    kept = squeeze.reshape(-1, 1)
    # removed motions: the rigid ones mass-orthogonal to the squeeze
    removed = rigid - kept @ np.linalg.solve(kept.T @ (w[:, None] * kept), kept.T @ (w[:, None] * rigid))
    u, s, _ = np.linalg.svd(sq[:, None] * removed, full_matrices=False)
    u = u[:, s > 1e-8 * s.max()]
    if u.shape[1] != 11:
        raise ValueError(f"expected 11 rigid motions besides the squeeze, got {u.shape[1]}")
    return np.eye(n) - (sq[:, None] * u) @ (u.T / sq[None, :])


def body_path(start, end, masses, first, second, points):
    """points geometries from start to end (N x 3 each), each fragment moving as a body.

    A fragment's centre of mass moves on a straight line, its orientation turns
    at a constant rate about one axis (the best-fit, mass-weighted rotation
    start -> end), and its shape change is blended in linearly in its own
    turning frame. Interpolating every atom on a straight line instead squashes
    a fragment that turns (at 180 degrees it collapses halfway), and the work
    of the applied force on that squashing is an artefact. The end points are
    start and end exactly.
    """
    from scipy.spatial.transform import Rotation
    start, end, m = (np.asarray(a, dtype=float) for a in (start, end, masses))
    fractions = np.linspace(0.0, 1.0, int(points))
    path = np.empty((len(fractions), *start.shape))
    for rows in (np.asarray(first, dtype=int), np.asarray(second, dtype=int)):
        w = m[rows] / m[rows].sum()
        c0, c1 = w @ start[rows], w @ end[rows]
        u, v = start[rows] - c0, end[rows] - c1
        root = np.sqrt(w)[:, None]
        turn = kabsch_rotation(u * root, v * root)                      # row vectors: u @ turn ~ v
        vector = Rotation.from_matrix(turn.T).as_rotvec()
        v_body = v @ turn.T
        for k, t in enumerate(fractions):
            path[k, rows] = c0 + t * (c1 - c0) + Rotation.from_rotvec(t * vector).apply(u + t * (v_body - u))
    return path


def path_work(forces, path):
    """Work (eV) of forces (P x N x 3, eV/Angstrom, at the P path geometries) along path, by the trapezoid rule."""
    forces, path = np.asarray(forces, dtype=float), np.asarray(path, dtype=float)
    return float(np.sum(0.5 * (forces[1:] + forces[:-1]) * np.diff(path, axis=0)))


@dataclass(frozen=True)
class ProjectedInternalForce:
    """An InternalForce whose Cartesian force is re-projected at every geometry.

    cartesian(x) = P(x) B(x)^T f_q with P = fragment_shear_projector at x: the
    pair's net force/torque, the shear and the relative rotations of the two
    fragments are removed wherever the force is evaluated, not only where f_q
    was fitted. The result is not the gradient of a potential, so work is the
    line integral of the applied force along body_path(start, end)
    (path_points trapezoid nodes), not f_q . dq, and depends on that path
    (little: 0.3 kcal/mol RMS over the ant20_ma20 pairs via the MD geometry
    instead of directly). start and end are superposed first, so their overall
    placement does not matter.
    """
    base: InternalForce
    masses: np.ndarray
    first: np.ndarray
    second: np.ndarray
    path_points: int = 41

    @property
    def specs(self):
        return self.base.specs

    @property
    def generalized(self):
        return self.base.generalized

    def cartesian(self, positions):
        positions = np.asarray(positions, dtype=float)
        projector = fragment_shear_projector(positions, self.masses, self.first, self.second)
        return (projector @ self.base.cartesian(positions).ravel()).reshape(-1, 3)

    def work(self, start, end):
        return float(self.work_by_coordinate(start, end).sum())

    def work_by_coordinate(self, start, end):
        """Each internal coordinate's share of work(start, end), eV (one value per spec)."""
        start, masses = np.asarray(start, dtype=float), np.asarray(self.masses, dtype=float)
        end, _ = _aligned(np.asarray(end, dtype=float), start, masses)
        path = body_path(start, end, masses, self.first, self.second, self.path_points)
        return self.generalized * work_coefficients(self.specs, path, masses, self.first, self.second)

    def scaled(self, factor):
        return ProjectedInternalForce(self.base.scaled(factor), self.masses, self.first, self.second,
                                      self.path_points)


# ---- input -------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class PairInput:
    """One pair in the reference's atom order: geometry (Angstrom) and F_ext (eV/Angstrom), MD frame.

    rows[k] is the row of the exported structure that is reference atom k;
    mapping_rmsd the superposition RMSD of the pair onto the reference.
    """
    atoms: Atoms
    external_forces: np.ndarray
    rows: np.ndarray
    mapping_rmsd: float


def pair_input(structure, reference, *, role_labels=None, scale=1.3):
    """The pair of a decomposed structure (environment_forces present), reordered as the reference."""
    if ENVIRONMENT_FORCES not in structure.arrays:
        raise ValueError(f"Structure has no {ENVIRONMENT_FORCES}; run recompute.ForceDecomposition first")
    fragments = Fragments.from_structure(structure, role_labels=role_labels, scale=scale)
    rows = fragments.pair
    pair = Atoms(np.asarray(structure.get_chemical_symbols())[rows].tolist(), positions=structure.positions[rows])
    pair.new_array("pair_role", np.asarray(structure.arrays["pair_role"])[rows])
    order, rmsd = map_reference(pair, reference, role_labels=fragments.role_labels, scale=scale)
    atoms = Atoms(np.asarray(pair.get_chemical_symbols())[order].tolist(), positions=pair.positions[order])
    atoms.new_array("pair_role", np.asarray(pair.arrays["pair_role"])[order])
    forces = np.asarray(structure.arrays[ENVIRONMENT_FORCES], dtype=float)[rows][order]
    if not np.isfinite(forces).all():
        raise ValueError("environment_forces of the pair rows are not finite")
    return PairInput(atoms, forces, rows[order], rmsd)


def ts_hessian_au(hessian_ev_angstrom):
    """A Cartesian Hessian in eV/Angstrom^2 converted to Hartree/Bohr^2 (what cmcc/Psience take)."""
    bohr, hartree = _units()
    return np.asarray(hessian_ev_angstrom, dtype=float) * hartree / bohr ** 2


def _aligned(moving, target, masses):
    """(moving superposed on target with mass weights, the rotation applied): rows are atoms."""
    w = masses / masses.sum()
    mc, tc = w @ moving, w @ target
    rotation = kabsch_rotation((moving - mc) * np.sqrt(w)[:, None], (target - tc) * np.sqrt(w)[:, None])
    return (moving - mc) @ rotation + tc, rotation


# ---- transition-state check --------------------------------------------------------------------------

def applied_force_jacobian(force, positions, *, step=1e-4):
    """d(B^T f_q)/dx (3N x 3N, eV/Angstrom^2) by central differences: sum_k f_k d2q_k/dx2."""
    x = np.asarray(positions, dtype=float)
    jacobian = np.empty((x.size, x.size))
    for k in range(x.size):
        shift = np.zeros(x.size)
        shift[k] = step
        plus, minus = force.cartesian(x + shift.reshape(-1, 3)), force.cartesian(x - shift.reshape(-1, 3))
        jacobian[:, k] = (plus - minus).ravel() / (2 * step)
    return 0.5 * (jacobian + jacobian.T)


def force_modified_hessian(symbols, positions, calculator, force, *, charge=0, spin=1, method="finite_diff",
                           analytic=None, step=0.005):
    """(H, info): the Hessian of E - f_q.q (eV/Angstrom^2) = model Hessian - d(B^T f_q)/dx.

    The model part is MartiniFuncs.optimize.engine.hessian (method
    "finite_diff", "analytic" or "auto" with analytic, as there).
    """
    from MartiniFuncs.optimize.engine import hessian
    model, info = hessian(list(symbols), np.asarray(positions, dtype=float), calculator=calculator, method=method,
                          analytic=analytic, step=step, charge=charge, spin=spin)
    return model - applied_force_jacobian(force, positions), info


@dataclass(frozen=True)
class TransitionStateCheck:
    """Harmonic check of a force-modified TS.

    frequencies: cm^-1 of the force-modified Hessian, imaginary as negative,
    ascending, translations and rotations projected out (E - f_q.q is
    invariant to rigid motions). n_imaginary counts frequencies below
    -threshold. projections: the change of each forming bond along the
    lowest mode (mode scaled so the largest atom moves 1 Angstrom). valid: one
    imaginary mode, along which both forming bonds change with the same sign
    (concerted formation), each by at least min_projection.
    """
    frequencies: np.ndarray
    n_imaginary: int
    forming_bonds: tuple
    projections: tuple
    threshold: float
    valid: bool
    hessian_method: str


def check_transition_state(symbols, positions, calculator, force, forming, *, charge=0, spin=1,
                           threshold=IMAGINARY_THRESHOLD, min_projection=0.05, hessian_method="finite_diff",
                           analytic=None, step=0.005):
    """TransitionStateCheck of a TS geometry (Angstrom) under force (an InternalForce)."""
    from MartiniFuncs.optimize.engine import vibrations
    positions = np.asarray(positions, dtype=float)
    matrix, info = force_modified_hessian(symbols, positions, calculator, force, charge=charge, spin=spin,
                                          method=hessian_method, analytic=analytic, step=step)
    harmonic = vibrations(list(symbols), positions, matrix)
    frequencies = np.asarray(harmonic["frequencies"], dtype=float)
    mode = np.asarray(harmonic["modes"][0], dtype=float)
    projections = []
    for i, j in forming:
        bond = positions[i] - positions[j]
        projections.append(float((mode[i] - mode[j]) @ bond / np.linalg.norm(bond)))
    n_imaginary = int(np.sum(frequencies < -threshold))
    valid = (n_imaginary == 1 and frequencies[0] < -threshold and len(projections) > 0
             and all(abs(p) >= min_projection for p in projections)
             and len({float(np.sign(p)) for p in projections}) == 1)
    return TransitionStateCheck(frequencies, n_imaginary, tuple(forming), tuple(projections), float(threshold),
                                bool(valid), info["method"])


# ---- result ------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ForceModifiedResult:
    """Reactant and TS under the internal-coordinate force. Energies eV, forces eV/Angstrom.

    reactant / transition_state: the force-modified geometries (Angstrom),
    superposed (mass-weighted) on the reference TS, with per-atom arrays
    applied_forces (B^T f_q there) and total_forces (UMA force + applied
    force; zero at a converged stationary point). energy_*: the plain UMA
    energy E. Barriers:

        barrier_plain        E(TS) - E(R) at the force-modified geometries
        barrier_under_force  barrier_plain - work: the barrier including the push of
                             the surroundings. This is the one to compare with the
                             zero-force barrier; the first-order effect of the
                             force is in work, barrier_plain alone has only the
                             (second-order) strain of the two structures.
        barrier_md_geometry  E(reference TS) - E(MD pair geometry): not a barrier,
                             the MD geometry is a thermal snapshot

    fmax_*: the largest per-atom total force (convergence check).
    force: the InternalForce applied; data: cmcc's ForceModifiedReactionData.
    ts_check: TransitionStateCheck of the force-modified TS (None if not run).
    """
    reactant: Atoms
    transition_state: Atoms
    energy_reactant: float
    energy_transition_state: float
    energy_md_geometry: float
    energy_reference_ts: float
    work: float
    force: InternalForce
    data: object
    ts_check: TransitionStateCheck | None = None

    @property
    def barrier_plain(self):
        return self.energy_transition_state - self.energy_reactant

    @property
    def barrier_under_force(self):
        return self.barrier_plain - self.work

    @property
    def barrier_md_geometry(self):
        return self.energy_reference_ts - self.energy_md_geometry

    @property
    def fmax_reactant(self):
        return float(np.linalg.norm(self.reactant.arrays["total_forces"], axis=1).max())

    @property
    def fmax_transition_state(self):
        return float(np.linalg.norm(self.transition_state.arrays["total_forces"], axis=1).max())


def reoptimize_pair(pair, reference_ts, calculator, ts_hessian, *, charge=0, spin=1, scale_force=1.0,
                    specs=None, role_labels=None, tol=0.01, max_iterations=500, optimizer_method="bfgs",
                    profile_generator="ase-dimer", initial_ts_step=1, num_ts_steps=3, ts_opt_settings=None,
                    check_ts=True, ts_check_options=None, remove_fragment_shear=True, generalized_force=None,
                    **options):
    """Steps 4-6 for one PairInput: cmcc ForceOptimizer.reoptimize_with_force under f_q.

    reference_ts: the TS as Atoms in the pair's atom order with pair_role
    (pair_input maps the pair onto it). ts_hessian: its Cartesian Hessian,
    eV/Angstrom^2 (cmcc displaces the TS along its imaginary mode to start the
    TS search). specs: internal coordinates (default
    pair_internal_coordinates of the reference). scale_force multiplies f_q
    (1 = the MD force; 0 = a no-force control). tol is the reactant
    optimizer's force threshold (ASE fmax, eV/Angstrom); ts_opt_settings go to
    cmcc's TS search (profile_generator, default Psience's ASE dimer).

    The force reaches cmcc as a callable (x -> B(x)^T f_q), which cmcc applies
    as given (no normalization or re-embedding). The cmcc options that assume
    its own Diels-Alder setup are off: no forming-bond constraints on atoms
    (0,2)/(1,3) (apply_constraints), no per-fragment projection
    (remove_orientation) and no pre-displacement along the force
    (initial_reactants_step). B^T f_q has no net force or torque, so
    remove_transrot changes nothing and is off. check_ts runs
    check_transition_state on the force-modified TS (a Hessian: 6N model
    force calls by finite differences), with the reference's two shortest
    intermolecular heavy-atom distances as the forming bonds unless
    ts_check_options gives "forming"; other ts_check_options go to
    check_transition_state. remove_fragment_shear (default True) first projects
    the shear and relative rotations of the two pair members, and the pair's
    net force and torque, out of F_ext in the mass metric
    (fragment_shear_projector, at the MD geometry); the squeeze between them
    and the forces within each member are kept. The applied force is then
    re-projected at every geometry (ProjectedInternalForce), so no shear or
    relative rotation reappears as the pair moves; it is no longer
    conservative and the work is the line integral along body_path. Without the
    projection a constant shear slides one molecule across the other in the
    reactant optimization, and the net force is removed by the Euclidean
    projection of from_cartesian, which leaks part of it into the relative
    motion. generalized_force: f_q to apply (one value per spec, e.g. an average
    over MD frames, environment_work.mean_generalized_force) instead of the one
    from pair.external_forces; the pair is then only the starting geometry.
    Further options go to reoptimize_with_force.
    """
    from cmcc_reactions.optimal_directions import ForceOptimizer
    bohr, hartree = _units()
    symbols = pair.atoms.get_chemical_symbols()
    if reference_ts.get_chemical_symbols() != symbols:
        raise ValueError("reference_ts must be in the pair's atom order (see pair_input)")
    labels = role_labels or tuple(dict.fromkeys(np.asarray(reference_ts.arrays["pair_role"]).astype(str)))
    if specs is None:
        specs = pair_internal_coordinates(reference_ts, role_labels=labels)
    if generalized_force is not None:
        roles = np.asarray(reference_ts.arrays["pair_role"]).astype(str)
        force = InternalForce(tuple(specs), np.asarray(generalized_force, dtype=float))
        if force.generalized.shape != (len(specs),):
            raise ValueError("generalized_force needs one value per internal coordinate")
        if remove_fragment_shear:
            force = ProjectedInternalForce(force, pair.atoms.get_masses(),
                                           *(np.flatnonzero(roles == label) for label in labels))
        force = force.scaled(scale_force)
    elif remove_fragment_shear:
        roles = np.asarray(reference_ts.arrays["pair_role"]).astype(str)
        first, second = np.flatnonzero(roles == labels[0]), np.flatnonzero(roles == labels[1])
        masses = pair.atoms.get_masses()
        projector = fragment_shear_projector(pair.atoms.positions, masses, first, second)
        external = (projector @ np.asarray(pair.external_forces, dtype=float).ravel()).reshape(-1, 3)
        force = ProjectedInternalForce(InternalForce.from_cartesian(specs, pair.atoms.positions, external),
                                       masses, first, second).scaled(scale_force)
    else:
        force = InternalForce.from_cartesian(specs, pair.atoms.positions, pair.external_forces).scaled(scale_force)

    def displacements(_reference, coords):
        return force.cartesian(np.asarray(coords, dtype=float).reshape(-1, 3) / bohr).reshape(1, -1)

    evaluator = cmcc_evaluator(symbols, calculator, charge=charge, spin=spin)
    optimizer = ForceOptimizer(psience_molecule(pair.atoms, evaluator, charge=charge, spin=spin),
                               psience_molecule(reference_ts, evaluator, charge=charge, spin=spin),
                               reembed=True, precompute_modes=False,
                               transition_state_hessian=ts_hessian_au(ts_hessian))
    settings = dict(units="ElectronVolts/Angstroms", displacements=displacements, reembed_displacements=False,
                    remove_transrot=False, remove_orientation=False, apply_constraints=False,
                    initial_reactants_step=0, initial_ts_step=initial_ts_step, num_ts_steps=num_ts_steps,
                    optimizer_mode="ase", optimizer_method=optimizer_method, profile_generator=profile_generator,
                    max_iterations=max_iterations, tol=tol, ts_opt_settings=ts_opt_settings)
    reactant, ts, data = optimizer.reoptimize_with_force(0, magnitude=1.0, **(settings | options))

    masses = pair.atoms.get_masses()

    def evaluated(positions):
        atoms = Atoms(symbols, positions=positions)
        atoms.calc = ChargeSpinProxy(calculator, charge=charge, spin=spin)
        return float(atoms.get_potential_energy()), np.array(atoms.get_forces())

    def result_atoms(molecule):
        positions = np.asarray(molecule.coords) / bohr
        energy, f_model = evaluated(positions)
        f_applied = force.cartesian(positions)
        aligned, rotation = _aligned(positions, reference_ts.positions, masses)
        out = Atoms(symbols, positions=aligned)
        out.new_array("applied_forces", f_applied @ rotation)
        out.new_array("total_forces", (f_model + f_applied) @ rotation)
        return out, energy

    (r_atoms, e_r), (ts_atoms, e_ts) = result_atoms(reactant), result_atoms(ts)
    work = force.work(r_atoms.positions, ts_atoms.positions)
    e_md, _ = evaluated(pair.atoms.positions)
    e_ref, _ = evaluated(reference_ts.positions)
    check = None
    if check_ts:
        check_options = dict(ts_check_options or {})
        labels = role_labels or tuple(dict.fromkeys(np.asarray(reference_ts.arrays["pair_role"]).astype(str)))
        forming = check_options.pop("forming", None) or forming_bonds(reference_ts, role_labels=labels)
        check = check_transition_state(symbols, ts_atoms.positions, calculator, force, forming, charge=charge,
                                       spin=spin, **check_options)
    return ForceModifiedResult(r_atoms, ts_atoms, e_r, e_ts, e_md, e_ref, work, force, data, check)


def remapped_pair(pair, reactant, reference, *, role_labels, scale=1.3, improvement=0.1, bound=6.0):
    """The PairInput relabelled to fit its relaxed reactant, or None if its labelling already fits.

    map_reference picks among symmetry-equivalent matchings at the MD geometry;
    after relaxation another one can fit the reference TS better, and the TS
    optimized with the old labels then faces the other way (R -> TS turns one
    molecule by up to 180 degrees). improvement: RMSD gain (Angstrom) needed to
    relabel. A reactant whose forming distances exceed bound (Angstrom) has
    come apart and is left alone.
    """
    if max(np.linalg.norm(reactant.positions[i] - reactant.positions[j])
           for i, j in forming_bonds(reference, role_labels=role_labels)) > bound:
        return None
    current = Atoms(reactant.get_chemical_symbols(), positions=reactant.positions)
    current.new_array("pair_role", np.asarray(reference.arrays["pair_role"]).astype(str))
    order, rmsd = map_reference(current, reference, role_labels=role_labels, scale=scale)
    if superposition_rmsd(reactant.positions, reference.positions) - rmsd < improvement:
        return None
    atoms = Atoms(np.asarray(pair.atoms.get_chemical_symbols())[order].tolist(), positions=pair.atoms.positions[order])
    atoms.new_array("pair_role", np.asarray(pair.atoms.arrays["pair_role"])[order])
    return PairInput(atoms, np.asarray(pair.external_forces)[order], pair.rows[order],
                     superposition_rmsd(atoms.positions, reference.positions))


class ForceModifiedReaction:
    """recompute task: reactant and TS of each exported pair under its MD environment force.

    Input frames are ForceDecomposition output (environment_forces = F_MD -
    F_int). reference: the TS as Atoms with a pair_role array (e.g.
    chemistry.anthracene_ma.build.reference_structure("transition_state"));
    reference_hessian: its Cartesian Hessian (eV/Angstrom^2), computed once by
    the caller (MartiniFuncs.optimize.engine.hessian). The reference is
    mapped onto each pair (mapping.map_reference); every pair uses the same
    internal coordinates (pair_internal_coordinates of the reference);
    options go to reoptimize_pair.

    Each output frame is the input frame with info: barrier_plain,
    barrier_under_force, barrier_md_geometry (eV; see ForceModifiedResult),
    energy_reactant_forced, energy_ts_forced, fmax_reactant_forced,
    fmax_ts_forced (eV/Angstrom), work_under_force (eV), ts_valid,
    ts_n_imaginary, ts_lowest_frequency (cm^-1), ts_forming_bond_projections
    (when the TS check runs, the default),
    generalized_force_norm, mapping_rmsd, and the per-coordinate generalized
    forces as info generalized_forces. If the relaxed reactant fits the reference
    TS better under another symmetry-equivalent labelling (remapped_pair), the
    pair is relabelled and optimized again (info relabelled=True). The forced reactant and TS are extra
    structures (in the reference's atom order, with source_row = the input
    row of each atom, applied_forces and total_forces).
    """

    def __init__(self, calculator, reference, reference_hessian, *, role_labels=None, charge=0, spin=1, scale=1.3,
                 **options):
        if "pair_role" not in reference.arrays:
            raise ValueError("reference needs a pair_role array")
        self.calculator = calculator
        self.reference = reference
        self.reference_hessian = np.asarray(reference_hessian, dtype=float)
        if self.reference_hessian.shape != (3 * len(reference),) * 2:
            raise ValueError("reference_hessian must be 3N x 3N for the reference")
        self.role_labels = role_labels or tuple(dict.fromkeys(np.asarray(reference.arrays["pair_role"]).astype(str)))
        self.specs = pair_internal_coordinates(reference, role_labels=self.role_labels, scale=scale)
        self.charge, self.spin, self.scale = charge, spin, scale
        self.options = options

    def apply(self, structure):
        from MartiniFuncs.recompute.tasks import RecomputeResult, _annotated
        pair = pair_input(structure, self.reference, role_labels=self.role_labels, scale=self.scale)
        result = reoptimize_pair(pair, self.reference, self.calculator, self.reference_hessian, specs=self.specs,
                                 charge=self.charge, spin=self.spin, **self.options)
        relabelled = remapped_pair(pair, result.reactant, self.reference, role_labels=self.role_labels,
                                   scale=self.scale)
        if relabelled is not None:
            pair = relabelled
            result = reoptimize_pair(pair, self.reference, self.calculator, self.reference_hessian, specs=self.specs,
                                     charge=self.charge, spin=self.spin, **self.options)
        out = _annotated(structure, "force_modified_reaction",
                         barrier_plain=result.barrier_plain, barrier_under_force=result.barrier_under_force,
                         barrier_md_geometry=result.barrier_md_geometry, work_under_force=result.work,
                         energy_reactant_forced=result.energy_reactant,
                         energy_ts_forced=result.energy_transition_state,
                         fmax_reactant_forced=result.fmax_reactant, fmax_ts_forced=result.fmax_transition_state,
                         generalized_force_norm=float(np.linalg.norm(result.force.generalized)),
                         generalized_forces=np.asarray(result.force.generalized), mapping_rmsd=pair.mapping_rmsd,
                         relabelled=relabelled is not None)
        if result.ts_check is not None:
            check = result.ts_check
            out.info.update(ts_valid=check.valid, ts_n_imaginary=check.n_imaginary,
                            ts_lowest_frequency=float(check.frequencies[0]),
                            ts_forming_bond_projections=np.asarray(check.projections))
        extras = []
        for kind, atoms in (("reactant", result.reactant), ("transition_state", result.transition_state)):
            atoms = atoms.copy()
            atoms.new_array("source_row", pair.rows.copy())
            atoms.new_array("pair_role", np.asarray(self.reference.arrays["pair_role"]).astype(str))
            if "global_index" in structure.arrays:
                atoms.new_array("global_index", np.asarray(structure.arrays["global_index"])[pair.rows])
            atoms.info.update(structure=kind, charge=self.charge, spin=self.spin,
                              **{key: structure.info[key] for key in ("structure_index", "frame_index", "time_ps")
                                 if key in structure.info})
            extras.append(atoms)
        return RecomputeResult(out, tuple(extras))
