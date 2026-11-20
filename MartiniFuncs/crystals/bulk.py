"""Bulk properties of a molecular crystal with an ASE calculator (UMA, MACE, ...).

relax_bulk           cell + positions (FrechetCellFilter), optionally keeping the
                     space group (ASE FixSymmetry, spglib), at a target pressure
relax_molecule       isolated molecule (gas-phase reference)
lattice_energy       E_latt = (E_crystal - sum_s n_s E_gas,s) / n_molecules  (eV and kJ/mol per
                     molecule; negative = bound) and the rigid-molecule harmonic estimate
                     dH_sub(T) = -E_latt - 2RT
equation_of_state    E(V) on isotropic scalings with rigid molecules (only COMs scale), with
                     the positions relaxed at each volume (relax=True), fitted by ASE's
                     Birch-Murnaghan EOS: V0, E0, B0 (GPa)
elastic_constants    C_ij (GPa) from central differences of the stress under +-delta strains,
                     positions relaxed at each strain; Voigt/Reuss/Hill moduli and the
                     Born stability check (all eigenvalues of C positive)

Energies are eV, lengths Angstrom, stresses as ASE (eV/Angstrom^3) converted to GPa
in results. Relaxation defaults (fmax 0.01 eV/Angstrom) are tighter than usual
because lattice energies of organics are differences of large numbers.
"""
from __future__ import annotations

import warnings

import numpy as np
from ase import units
from ase.filters import FrechetCellFilter

from .calculators import resolve
from .cif import MolecularCrystal

EV_TO_KJ_MOL = units.mol / units.kJ
OPTIMIZERS = ("BFGS", "LBFGS", "FIRE")


def _optimizer(name):
    from ase import optimize
    if name not in OPTIMIZERS:
        raise ValueError(f"optimizer must be one of {OPTIMIZERS}")
    return getattr(optimize, name)


def _run(obj, optimizer, fmax, steps, trajectory=None, logfile=None):
    opt = _optimizer(optimizer)(obj, trajectory=trajectory, logfile=logfile)
    converged = bool(opt.run(fmax=fmax, steps=steps))
    return converged, int(opt.nsteps)


def relax_positions(atoms, calculator, *, fmax=0.01, steps=500, optimizer="BFGS", fixed=None, logfile=None):
    """Relax positions at fixed cell (in place); fixed: atom indices held still. Returns (energy, converged, steps)."""
    from ase.constraints import FixAtoms
    atoms.calc = resolve(calculator)
    if fixed is not None and len(fixed):
        atoms.set_constraint(FixAtoms(indices=np.asarray(fixed)))
    converged, n = _run(atoms, optimizer, fmax, steps, logfile=logfile)
    energy = float(atoms.get_potential_energy())
    atoms.set_constraint()
    return energy, converged, n


def relax_bulk(crystal: MolecularCrystal, calculator, *, fmax=0.01, steps=1000, relax_cell=True, symmetrize=True,
               symprec=0.01, pressure_GPa=0.0, optimizer="BFGS", trajectory=None, logfile=None, stress_tol_GPa=0.002):
    """Relaxed copy of the crystal and a result dict.

    symmetrize keeps the space group found by spglib at symprec (ASE
    FixSymmetry); without spglib it is skipped with a warning. The result has
    energy (eV, whole cell), energy_per_molecule, converged, steps, the
    relaxed cell, volume/density/cell changes against the input, and the
    final stress (stress_GPa, Voigt) and its largest component.

    stress_tol_GPa: the cell counts as relaxed only when every stress component
    (minus the applied pressure) is below this. FrechetCellFilter compares the
    virial divided by its (exp_)cell_factor (default: the number of atoms) with fmax,
    so fmax alone would accept stresses up to fmax * N / V: about 0.16 GPa for
    anthracene at fmax = 0.01, a few percent of a molecular crystal's moduli and
    enough to dominate small-strain energies. When the stress is still above
    stress_tol_GPa after relaxing at fmax, the relaxation continues at the force
    tolerance that corresponds to it, stress_tol_GPa * V / N (None: fmax only).
    """
    atoms = crystal.atoms.copy()
    atoms.calc = resolve(calculator)
    if symmetrize:
        try:
            from ase.constraints import FixSymmetry
            atoms.set_constraint(FixSymmetry(atoms, symprec=symprec))
        except ImportError:
            warnings.warn("spglib not available: relaxing without FixSymmetry")
            symmetrize = False
    target = FrechetCellFilter(atoms, scalar_pressure=pressure_GPa * units.GPa) if relax_cell else atoms
    converged, n = _run(target, optimizer, fmax, steps, trajectory, logfile)
    if relax_cell and stress_tol_GPa is not None:
        # FrechetCellFilter's cell "force" is virial / N_atoms, so fmax alone accepts stresses up to fmax * N / V.
        # Continue at the force tolerance that corresponds to stress_tol_GPa until the stress is below it.
        def residual():
            st = atoms.get_stress(voigt=True) / units.GPa
            st[:3] += pressure_GPa
            return float(np.abs(st).max())
        fmax_cell = stress_tol_GPa * units.GPa * atoms.get_volume() / len(atoms)
        if converged and residual() > stress_tol_GPa and fmax_cell < fmax:   # only from a converged relaxation
            target = FrechetCellFilter(atoms, scalar_pressure=pressure_GPa * units.GPa)
            converged, n2 = _run(target, optimizer, fmax_cell, steps, trajectory, logfile)
            n += n2
        converged = bool(converged and residual() <= stress_tol_GPa * 1.05)
    energy = float(atoms.get_potential_energy())
    atoms.set_constraint()
    relaxed = crystal.with_atoms(atoms)
    before, after = crystal.atoms.cell.cellpar(), relaxed.atoms.cell.cellpar()
    result = {
        "energy": energy, "energy_per_molecule": energy / crystal.n_molecules, "converged": converged, "steps": n,
        "symmetrized": symmetrize, "pressure_GPa": pressure_GPa,
        "cellpar_initial": before.tolist(), "cellpar": after.tolist(),
        "cell_length_change_pct": (100 * (after[:3] / before[:3] - 1)).tolist(),
        "cell_angle_change_deg": (after[3:] - before[3:]).tolist(),
        "volume_initial": float(crystal.atoms.get_volume()), "volume": float(relaxed.atoms.get_volume()),
        "volume_change_pct": float(100 * (relaxed.atoms.get_volume() / crystal.atoms.get_volume() - 1)),
        "density_g_cm3": relaxed.density,
    }
    stress = atoms.get_stress(voigt=True) / units.GPa
    stress[:3] += pressure_GPa
    result["stress_GPa"] = stress.tolist()
    result["max_stress_GPa"] = float(np.abs(stress).max())
    if "experimental_cellpar" in crystal.source:
        exp = np.asarray(crystal.source["experimental_cellpar"])
        result["cell_length_vs_experiment_pct"] = (100 * (after[:3] / exp[:3] - 1)).tolist()
    if not converged:
        warnings.warn(f"bulk relaxation not converged in {n} steps (fmax={fmax})")
    return relaxed, result


def relax_molecule(molecule, calculator, *, fmax=0.01, steps=1000, optimizer="BFGS", box=None, charge=None, spin=None):
    """Relaxed isolated molecule and its energy (eV).

    box=None keeps it non-periodic; box=L puts it in a periodic L x L x L cell
    (for calculators that need a cell; L must exceed twice the model cutoff
    plus the molecule size).

    charge/spin are written to atoms.info only when given. Leave them unset for
    UMA's omc (and omat) heads: the crystal and slabs carry no charge/spin, and
    UMA's energy depends on them (spin=1 shifts maleic anhydride by 0.28 eV under
    omc), so setting them on the gas molecule alone makes lattice and removal
    energies inconsistent. The omol head needs them (charge=0, spin=1 for a
    closed-shell molecule), and then every structure must carry them.
    """
    mol = molecule.copy()
    mol.arrays.pop("mol_id", None)
    for key in ("charge", "spin"):
        mol.info.pop(key, None)
    if charge is not None:
        mol.info["charge"] = int(charge)
    if spin is not None:
        mol.info["spin"] = int(spin)
    if box:
        mol.set_cell([box] * 3)
        mol.center()
        mol.pbc = True
    else:
        mol.set_cell(None)
        mol.pbc = False
    energy, converged, n = relax_positions(mol, calculator, fmax=fmax, steps=steps, optimizer=optimizer)
    if not converged:
        warnings.warn(f"gas-phase relaxation of {mol.get_chemical_formula()} not converged in {n} steps")
    return mol, energy


def gas_references(crystal: MolecularCrystal, calculator, **options):
    """{formula: (relaxed molecule, energy)} for each molecular species of the crystal."""
    return {formula: relax_molecule(mol, calculator, **options)
            for formula, mol in crystal.representative_molecules().items()}


def lattice_energy(crystal: MolecularCrystal, crystal_energy, gas_energies, *, temperature_K=298.15):
    """Lattice energy per molecule from a crystal energy (whole cell) and {formula: E_gas}."""
    composition = crystal.composition
    missing = set(composition) - set(gas_energies)
    if missing:
        raise ValueError(f"no gas-phase energy for {sorted(missing)}")
    gas = sum(n * gas_energies[f] for f, n in composition.items())
    per_molecule = (crystal_energy - gas) / crystal.n_molecules
    rt = units.kB * temperature_K
    return {
        "lattice_energy_eV": float(per_molecule), "lattice_energy_kJ_mol": float(per_molecule * EV_TO_KJ_MOL),
        "sublimation_enthalpy_kJ_mol": float((-per_molecule - 2 * rt) * EV_TO_KJ_MOL),
        "temperature_K": temperature_K, "composition": composition,
    }


def scale_rigid(crystal: MolecularCrystal, factor):
    """Atoms with the cell scaled by factor (a matrix or a scalar) and molecules moved rigidly with their COMs."""
    F = np.eye(3) * factor if np.isscalar(factor) else np.asarray(factor, dtype=float)
    atoms = crystal.atoms.copy()
    masses = atoms.get_masses()
    for idx in crystal.molecules:
        com = masses[idx] @ atoms.positions[idx] / masses[idx].sum()
        atoms.positions[idx] += com @ F - com
    atoms.set_cell(atoms.cell.array @ F, scale_atoms=False)
    return atoms


def equation_of_state(crystal: MolecularCrystal, calculator, *, volume_range=0.06, n_points=7, relax=True,
                      fmax=0.02, steps=300, eos="birchmurnaghan", log=None):
    """E(V) over volumes (1 +- volume_range) V, rigid-molecule scaling; returns V0, E0, B0_GPa and the data."""
    from ase.eos import EquationOfState
    calculator = resolve(calculator)
    factors = np.linspace(1 - volume_range, 1 + volume_range, int(n_points)) ** (1 / 3)
    volumes, energies = [], []
    for f in factors:
        atoms = scale_rigid(crystal, f)
        if relax:
            energy = relax_positions(atoms, calculator, fmax=fmax, steps=steps)[0]
        else:
            atoms.calc = calculator
            energy = float(atoms.get_potential_energy())
        volumes.append(atoms.get_volume())
        energies.append(energy)
        if log:
            log(f"eos {len(volumes)}/{len(factors)}: V = {volumes[-1]:.2f} A^3, E = {energy:.5f} eV")
    fit = EquationOfState(volumes, energies, eos=eos)
    v0, e0, b = fit.fit()
    return {"V0": float(v0), "E0": float(e0), "B0_GPa": float(b / units.GPa), "eos": eos,
            "volumes": list(map(float, volumes)), "energies": list(map(float, energies)),
            "V0_per_molecule": float(v0 / crystal.n_molecules)}


VOIGT = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]


def elastic_constants(crystal: MolecularCrystal, calculator, *, delta=0.005, deltas=None, relax=True, fmax=0.005,
                      steps=300, log=None, symmetry_average=True, symprec=0.01):
    """6x6 elastic tensor (GPa, Voigt order xx yy zz yz xz xy, engineering shear) from stress-strain.

    Use a well-relaxed (zero-stress) structure. Each Voigt strain is applied at +/- delta (engineering
    shear: e_yz = e_zy = delta/2) and the stress is computed with positions relaxed (relax=True).
    deltas: several step sizes, e.g. (0.0025, 0.005, 0.01): C is then the least-squares slope of
    stress against strain over all of them (12 relaxations per step size), and C_by_delta gives the
    central-difference matrix of each, to check linearity.

    Returns C_GPa (symmetrized), C_raw_GPa (before symmetrizing) and asymmetry (max |C - C^T| over
    max |C|), the stress-strain points, and mechanics.moduli(C) (Voigt/Reuss/Hill moduli, Poisson
    ratio, anisotropy, eigenvalues), symmetry_average_change_GPa (largest change from averaging C
    over the crystal's point group, as the Materials Project does; symmetry_average=False skips it),
    and unconverged_relaxations (strained cells whose relaxation hit
    `steps`; their stresses are not trustworthy). log: callable(str) called after every strained cell.
    """
    import time
    from .mechanics import moduli
    calculator = resolve(calculator)
    deltas = tuple(deltas) if deltas else (delta,)
    points = {j: [] for j in range(6)}           # component -> [(strain, stress(6))]
    total, done_n, t0 = 12 * len(deltas), 0, time.time()
    unconverged = []                             # strained relaxations that hit the step limit
    for d in deltas:
        for j, (a, b) in enumerate(VOIGT):
            for sign in (1, -1):
                eps = np.zeros((3, 3))
                if a == b:
                    eps[a, a] = sign * d
                else:
                    eps[a, b] = eps[b, a] = sign * d / 2
                atoms = crystal.atoms.copy()
                atoms.set_cell(atoms.cell.array @ (np.eye(3) + eps), scale_atoms=True)
                if relax:
                    _, conv, nsteps = relax_positions(atoms, calculator, fmax=fmax, steps=steps)
                    if not conv:
                        unconverged.append({"component": j + 1, "strain": sign * d, "steps": nsteps})
                else:
                    atoms.calc = calculator
                points[j].append((sign * d, atoms.get_stress(voigt=True) / units.GPa))
                done_n += 1
                if log:
                    flag = " NOT CONVERGED" if relax and not conv else ""
                    log(f"elastic {done_n}/{total}: Voigt {j + 1} strain {sign * d:+g}, stress (GPa) "
                        f"{np.round(points[j][-1][1], 3).tolist()}, {time.time() - t0:.0f} s{flag}")
    C_by_delta = {}
    for d in deltas:
        Cd = np.zeros((6, 6))
        for j in range(6):
            plus = next(s for e, s in points[j] if np.isclose(e, d))
            minus = next(s for e, s in points[j] if np.isclose(e, -d))
            Cd[:, j] = (plus - minus) / (2 * d)
        C_by_delta[f"{d:g}"] = Cd.tolist()
    C_raw = np.zeros((6, 6))
    for j in range(6):
        e = np.array([p[0] for p in points[j]])
        sig = np.array([p[1] for p in points[j]])
        C_raw[:, j] = np.polyfit(e, sig, 1)[0]
    C = (C_raw + C_raw.T) / 2
    sym_change = None
    if symmetry_average:
        try:
            from .mechanics import symmetrize_stiffness
            Cs = symmetrize_stiffness(C, crystal.atoms, symprec)
            sym_change = float(np.abs(Cs - C).max())
            C = Cs
        except ImportError:
            import warnings
            warnings.warn("spglib not available: C only averaged with its transpose")
    out = moduli(C)
    out.update({"C_raw_GPa": C_raw.tolist(), "symmetry_average_change_GPa": sym_change, "asymmetry": float(np.abs(C_raw - C_raw.T).max() / np.abs(C_raw).max()),
                "C_by_delta": C_by_delta, "deltas": list(deltas), "delta": deltas[0],
                "unconverged_relaxations": unconverged,
                "stress_strain": {str(j): [[e, s.tolist()] for e, s in points[j]] for j in range(6)}})
    return out
