"""Reactant and transition state of an MD pair under its MD external force, with cmcc-reactions.

The steps, per exported pair (pairs.extxyz, after recompute.ForceDecomposition):

1. F_MD (lammps_forces) is the total force on each atom in the MD frame.
2. F_int (isolated_forces) is the force on the pair evaluated alone.
3. F_ext = F_MD - F_int (environment_forces), on the pair rows: the push of
   the surroundings on the pair.
4. The pair at its MD geometry is optimized on E(x) - F_ext . x
   (cmcc ForceOptimizer.reoptimize_with_force, reactant step).
5. F_ext is written in the transition state's frame: cmcc keeps the force as
   a vector field fixed to the reference TS and rotates it onto every
   geometry it evaluates (Eckart embedding, mode_force_function). The vector
   passed to cmcc is therefore F_ext rotated from the MD frame into the TS
   frame at the pair's own geometry, so at the starting geometry cmcc applies
   exactly F_ext.
6. The reference TS (same atoms, mapped onto the pair) is re-optimized under
   that force (reoptimize_with_force, TS step), giving the barrier under force.

cmcc-reactions comes from our fork (git submodule external/cmcc-reactions);
it calls Psience/McUtils for molecules, evaluators and optimizers.
Energies in this module are eV, forces eV/Angstrom, positions Angstrom; cmcc
and Psience work in Hartree and Bohr internally.

Two Psience behaviours are handled here rather than in Psience:
- Its ASE evaluator applies a force by patching the calculator it was given,
  permanently and once more on every optimization, and builds the optimizer's
  Atoms without charge or spin. CmccEvaluator hands Psience a fresh proxy
  calculator each time instead (the UMA calculator itself is never patched),
  and the proxy always sets atoms.info charge and spin.
- The force hook shifts the gradient only. cmcc's reported energies are the
  plain E, so the barrier under force is formed here (see barrier_under_force).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

from MartiniFuncs.reactions.mapping import map_reference
from MartiniFuncs.recompute.fragments import Fragments
from MartiniFuncs.structure.alignment import kabsch_rotation

ENVIRONMENT_FORCES = "environment_forces"   # F_ext = F_MD - F_int, written by recompute.ForceDecomposition


def _units():
    from McUtils.Data import UnitsData
    bohr = UnitsData.convert("Angstroms", "BohrRadius")          # Bohr per Angstrom
    hartree = UnitsData.convert("ElectronVolts", "Hartrees")     # Hartree per eV
    return bohr, hartree


class ChargeSpinProxy(Calculator):
    """Energy and forces of an inner ASE calculator, with charge and spin always set in atoms.info.

    A new proxy is made for every Psience optimization, so the patch Psience
    applies to it for the external force dies with it.
    """
    implemented_properties = ["energy", "forces"]

    def __init__(self, inner, *, charge=0, spin=1):
        super().__init__()
        self.inner, self.charge, self.spin = inner, int(charge), int(spin)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        copy = self.atoms.copy()
        copy.info.update(charge=self.charge, spin=self.spin)
        copy.calc = self.inner
        self.results = {"energy": float(copy.get_potential_energy()), "forces": np.array(copy.get_forces())}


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


def psience_molecule(atoms, evaluator, *, charge=0, spin=1):
    """A Psience Molecule (Bohr coordinates) of ASE Atoms (Angstrom)."""
    from Psience.Molecools import Molecule
    bohr, _ = _units()
    return Molecule(atoms.get_chemical_symbols(), atoms.positions * bohr, charge=charge, spin=spin,
                    energy_evaluator=evaluator)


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


def force_in_ts_frame(optimizer, md_positions, external_forces):
    """F_ext (MD frame, eV/Angstrom, N x 3) written in the TS frame cmcc's force function uses.

    optimizer is a cmcc ForceOptimizer whose reactant (optimizer.rs) is the
    pair at md_positions, possibly re-embedded (rotated) by cmcc. The force is
    rotated with the reactant, MD frame -> cmcc's reactant frame, then by the
    inverse of the rotation cmcc applies at that geometry (TS frame ->
    reactant frame), so mode_force_function gives F_ext back at the start.
    """
    bohr, _ = _units()
    reactant = np.asarray(optimizer.rs.coords) / bohr
    p, q = md_positions - md_positions.mean(axis=0), reactant - reactant.mean(axis=0)
    to_reactant = kabsch_rotation(p, q)
    if np.abs(p @ to_reactant - q).max() > 1e-6:
        raise ValueError("cmcc's reactant is not a rigid rotation of the MD pair")
    embedding = optimizer.ts.get_embedding_data(np.asarray(optimizer.rs.coords).reshape((-1,) + optimizer.ts.coords.shape))
    ts_to_reactant = np.asarray(np.moveaxis(embedding.coord_data.axes, -1, -2) @ embedding.rotations
                                @ embedding.reference_data.axes).reshape(3, 3)
    return np.asarray(external_forces) @ to_reactant @ ts_to_reactant.T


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


@dataclass(frozen=True)
class ForceModifiedResult:
    """Reactant and TS under F_ext. Energies eV, forces eV/Angstrom, geometries Angstrom.

    reactant / transition_state: the force-modified geometries, superposed
    (mass-weighted) on the reference TS, with per-atom arrays
    applied_forces (the force cmcc applied there, net force and torque
    removed) and total_forces (UMA force + applied force; zero at a converged
    stationary point). energy_*: the plain UMA energy E. Barriers:

        barrier_plain        E(TS) - E(R) at the force-modified geometries
        barrier_under_force  barrier_plain - Fbar . (x_TS - x_R), the barrier on
                             E - F.x, with Fbar the mean of the applied forces
                             at R and TS in the common (reference TS) frame
        barrier_reference    E(TS) - E(R) of the unforced inputs (the MD pair
                             geometry and the reference TS)

    fmax_*: the largest per-atom total force (convergence check).
    force_ts_frame: the force handed to cmcc (TS frame, before projection).
    data: cmcc's ForceModifiedReactionData (Hartree/Bohr).
    """
    reactant: Atoms
    transition_state: Atoms
    energy_reactant: float
    energy_transition_state: float
    energy_reactant_reference: float
    energy_transition_state_reference: float
    force_ts_frame: np.ndarray
    data: object

    @property
    def barrier_plain(self):
        return self.energy_transition_state - self.energy_reactant

    @property
    def barrier_reference(self):
        return self.energy_transition_state_reference - self.energy_reactant_reference

    @property
    def barrier_under_force(self):
        mean = 0.5 * (self.reactant.arrays["applied_forces"] + self.transition_state.arrays["applied_forces"])
        work = float(np.sum(mean * (self.transition_state.positions - self.reactant.positions)))
        return self.barrier_plain - work

    @property
    def fmax_reactant(self):
        return float(np.linalg.norm(self.reactant.arrays["total_forces"], axis=1).max())

    @property
    def fmax_transition_state(self):
        return float(np.linalg.norm(self.transition_state.arrays["total_forces"], axis=1).max())


def reoptimize_pair(pair, reference_ts, calculator, ts_hessian, *, charge=0, spin=1, scale_force=1.0,
                    tol=0.01, max_iterations=500, optimizer_method="bfgs", profile_generator="ase-dimer",
                    initial_ts_step=1, num_ts_steps=3, remove_transrot=True, ts_opt_settings=None, **options):
    """Steps 4-6 for one PairInput: cmcc ForceOptimizer.reoptimize_with_force under F_ext.

    reference_ts: the TS as Atoms in the pair's atom order (pair_input maps the
    pair onto it). ts_hessian: its Cartesian Hessian, eV/Angstrom^2.
    scale_force multiplies F_ext (1 = the MD force; 0 = a no-force control).
    tol is the reactant optimizer's force threshold (ASE fmax, eV/Angstrom);
    ts_opt_settings go to cmcc's TS search (profile_generator, default
    Psience's ASE dimer). The cmcc options that assume its own Diels-Alder
    setup are off: no forming-bond constraints on atoms (0,2)/(1,3)
    (apply_constraints), no per-fragment projection, which would remove the
    push of the two molecules on each other (remove_orientation), no mass
    weighting of the force direction (mass_weight), and no pre-displacement
    of the reactant along the force (initial_reactants_step). Net force and
    torque are projected out (remove_transrot; the fork's
    cartesian_transrot_projector), as a free pair has no stationary point
    under them. Further options go to reoptimize_with_force.
    """
    from cmcc_reactions.optimal_directions import ForceOptimizer
    bohr, hartree = _units()
    symbols = pair.atoms.get_chemical_symbols()
    if reference_ts.get_chemical_symbols() != symbols:
        raise ValueError("reference_ts must be in the pair's atom order (see pair_input)")
    evaluator = cmcc_evaluator(symbols, calculator, charge=charge, spin=spin)
    optimizer = ForceOptimizer(psience_molecule(pair.atoms, evaluator, charge=charge, spin=spin),
                               psience_molecule(reference_ts, evaluator, charge=charge, spin=spin),
                               reembed=True, precompute_modes=False,
                               transition_state_hessian=ts_hessian_au(ts_hessian))
    force = force_in_ts_frame(optimizer, pair.atoms.positions, pair.external_forces) * float(scale_force)
    magnitude = float(np.linalg.norm(force))
    direction = force / magnitude if magnitude > 0 else force
    force_options = dict(displacements=direction.reshape(1, -1), mass_weight=False, reembed_displacements=True,
                         remove_transrot=remove_transrot, remove_orientation=False)
    settings = dict(units="ElectronVolts/Angstroms", apply_constraints=False, initial_reactants_step=0,
                    initial_ts_step=initial_ts_step, num_ts_steps=num_ts_steps, optimizer_mode="ase",
                    optimizer_method=optimizer_method, profile_generator=profile_generator,
                    max_iterations=max_iterations, tol=tol, ts_opt_settings=ts_opt_settings) | force_options
    reactant, ts, data = optimizer.reoptimize_with_force(0, magnitude=magnitude, **(settings | options))

    # The force cmcc applied at each result (its own force function), and the total force there.
    per_bohr = hartree / bohr                       # eV/Angstrom -> Hartree/Bohr
    applied, _ = optimizer.mode_force_function(0, magnitude=magnitude * per_bohr, **force_options)
    masses = np.asarray(optimizer.ts.masses, dtype=float)
    reference = np.asarray(optimizer.ts.coords) / bohr

    def result_atoms(molecule):
        coords = np.asarray(molecule.coords)
        f_applied = -np.asarray(applied(coords.ravel(), np.zeros(coords.size))).reshape(-1, 3) / per_bohr
        atoms = Atoms(symbols, positions=coords / bohr)
        atoms.info.update(charge=charge, spin=spin)
        atoms.calc = ChargeSpinProxy(calculator, charge=charge, spin=spin)
        energy, f_model = float(atoms.get_potential_energy()), np.array(atoms.get_forces())
        positions, rotation = _aligned(coords / bohr, reference, masses)
        out = Atoms(symbols, positions=positions)
        out.new_array("applied_forces", f_applied @ rotation)
        out.new_array("total_forces", (f_model + f_applied) @ rotation)
        return out, energy

    (r_atoms, e_r), (ts_atoms, e_ts) = result_atoms(reactant), result_atoms(ts)
    to_ev = 1 / hartree
    return ForceModifiedResult(r_atoms, ts_atoms, e_r, e_ts, float(data.reactant_energy) * to_ev,
                               float(data.transition_state_energy) * to_ev, force, data)


class ForceModifiedReaction:
    """recompute task: reactant and TS of each exported pair under its MD environment force.

    Input frames are ForceDecomposition output (environment_forces = F_MD -
    F_int). reference: the TS as Atoms with a pair_role array (e.g.
    chemistry.anthracene_ma.build.reference_structure("transition_state"));
    reference_hessian: its Cartesian Hessian (eV/Angstrom^2), computed once by
    the caller (MartiniFuncs.optimize.engine.hessian). The reference is
    mapped onto each pair (mapping.map_reference) and options go to
    reoptimize_pair.

    Each output frame is the input frame with info: barrier_reference,
    barrier_plain, barrier_under_force (eV; see ForceModifiedResult),
    energy_reactant_forced, energy_ts_forced, fmax_reactant_forced,
    fmax_ts_forced (eV/Angstrom), applied_force_norm, mapping_rmsd. The forced
    reactant and TS are extra structures (in the reference's atom order, with
    source_row = the input row of each atom, applied_forces and total_forces).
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
        self.role_labels = role_labels
        self.charge, self.spin, self.scale = charge, spin, scale
        self.options = options

    def apply(self, structure):
        from MartiniFuncs.recompute.tasks import RecomputeResult, _annotated
        labels = self.role_labels or tuple(dict.fromkeys(str(r) for r in self.reference.arrays["pair_role"]))
        pair = pair_input(structure, self.reference, role_labels=labels, scale=self.scale)
        result = reoptimize_pair(pair, self.reference, self.calculator, self.reference_hessian,
                                 charge=self.charge, spin=self.spin, **self.options)
        out = _annotated(structure, "force_modified_reaction",
                         barrier_reference=result.barrier_reference, barrier_plain=result.barrier_plain,
                         barrier_under_force=result.barrier_under_force,
                         energy_reactant_forced=result.energy_reactant,
                         energy_ts_forced=result.energy_transition_state,
                         fmax_reactant_forced=result.fmax_reactant, fmax_ts_forced=result.fmax_transition_state,
                         applied_force_norm=float(np.linalg.norm(result.force_ts_frame)),
                         mapping_rmsd=pair.mapping_rmsd)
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
