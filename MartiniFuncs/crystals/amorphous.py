"""Amorphous molecular solids: build blobs and slabs, and the energy to pull single molecules off their surface.

pack_blob(templates, counts)        random, non-overlapping molecules in a sphere (no periodicity)
pack_box(templates, counts)         the same in a periodic cubic box
SphericalWall(center, radius)       ASE constraint: harmonic wall that keeps a hot blob from evaporating
melt_quench(atoms, calculator)      Langevin MD: heat, hold, cool linearly, then minimize (NVT for blobs,
                                    Berendsen NPT for a periodic box, then a zero-stress cell relaxation)
amorphous_slab(bulk, vacuum)        cut an amorphous slab from a relaxed amorphous box (molecules kept whole)
molecule_exposure(atoms)            solvent-accessible surface area of every molecule (Shrake-Rupley)
pull_off_energies(atoms, ...)       vertical and adiabatic energy to remove each chosen molecule

Energies follow surfaces.site_removal_energies: for molecule m of an intact structure (energy E0)
  vertical   = E(rest, frozen) + E(m, frozen) - E0            nothing relaxes: the bare interaction
  adiabatic  = E(rest, relaxed) + E_gas - E0                  the hole relaxes, m leaves as a relaxed molecule
  deformation= E(m, frozen) - E_gas                           how strained m was in the solid
Relaxing the whole remainder of an amorphous solid lets unrelated, distant rearrangements leak into the
energy, so only molecules whose centre of mass lies within free_radius of the removed one move (plus any
fixed region, e.g. the bottom of a slab); every row records how far atoms moved.
All energies are eV unless the key says kJ_mol.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
from ase import Atoms, units

from .bulk import relax_positions
from .calculators import resolve

KJ_MOL_PER_EV = 96.48533212
BONDI = {"H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47, "S": 1.80, "Cl": 1.75, "Br": 1.85, "I": 1.98}


# ---------------------------------------------------------------- packing
def _rotation(rng):
    w, x, y, z = rng.normal(size=4)
    w, x, y, z = np.array([w, x, y, z]) / np.sqrt(w * w + x * x + y * y + z * z)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _centered(template):
    t = template.copy()
    for k in ("mol_id",):
        t.arrays.pop(k, None)
    return t.positions - t.get_center_of_mass(), t.numbers.copy()


def _order(counts, rng):
    order = np.repeat(np.arange(len(counts)), counts)
    rng.shuffle(order)
    return order


def _assemble(placed, templates, names, pbc, cell=None):
    numbers, positions, mol, species = [], [], [], []
    for m, (k, xyz) in enumerate(placed):
        numbers.extend(templates[k].numbers)
        positions.extend(xyz)
        mol.extend([m] * len(xyz))
        species.extend([names[k]] * len(xyz))
    atoms = Atoms(numbers=numbers, positions=positions, pbc=pbc, cell=cell)
    atoms.new_array("mol_id", np.asarray(mol, int))
    atoms.new_array("species", np.asarray(species))
    return atoms


def total_mass_amu(templates, counts):
    return float(sum(t.get_masses().sum() * n for t, n in zip(templates, counts)))


def pack_blob(templates, counts, *, seed, density_g_cm3=0.55, min_distance=2.5, names=None, max_attempts=2000,
              max_expansions=40):
    """Molecules placed at random (uniform rotations) with their centres inside a sphere sized for density_g_cm3.

    The loose start is meant to be collapsed by melt_quench. If random insertion stalls the sphere grows
    by 5 % and packing restarts (up to max_expansions times); info records the final radius and density.
    Returns non-periodic Atoms with a 0-based "mol_id" and a "species" name per atom;
    info["sphere_radius"] bounds every atom (centre radius + the largest molecular half-length).
    """
    names = names or [t.get_chemical_formula(mode="hill") for t in templates]
    mass = total_mass_amu(templates, counts)
    radius = (3 * mass / (density_g_cm3 / 1.66053906660) / (4 * np.pi)) ** (1 / 3)
    cen = [_centered(t)[0] for t in templates]
    half = max(np.linalg.norm(c, axis=1).max() for c, n in zip(cen, counts) if n)
    for expansion in range(max_expansions + 1):
        rng = np.random.default_rng(seed)
        placed, occupied, ok = [], np.empty((0, 3)), True
        for k in _order(counts, rng):
            for _ in range(max_attempts):
                c = rng.normal(size=3)
                c *= radius * rng.uniform() ** (1 / 3) / np.linalg.norm(c)
                xyz = cen[k] @ _rotation(rng).T + c
                if len(occupied) and np.min(np.sum((xyz[:, None] - occupied[None]) ** 2, axis=-1)) < min_distance ** 2:
                    continue
                placed.append((k, xyz))
                occupied = np.vstack([occupied, xyz])
                break
            else:
                ok = False
                break
        if ok:
            break
        radius *= 1.05
    else:
        raise RuntimeError(f"could not pack {sum(counts)} molecules; lower min_distance")
    atoms = _assemble(placed, templates, names, pbc=False)
    atoms.info.update(sphere_radius=float(radius + half), centre_radius=float(radius), seed=int(seed),
                      packing_density=float(mass / (4 / 3 * np.pi * radius ** 3) * 1.66053906660), expansions=expansion)
    return atoms


def pack_box(templates, counts, *, seed, density_g_cm3=0.6, min_distance=2.5, names=None, max_attempts=20000,
             max_expansions=20):
    """Molecules placed at random in a periodic cube sized for density_g_cm3; molecules are kept whole
    (positions not wrapped). If random insertion stalls, the box grows by 5 % in volume and packing restarts
    (up to max_expansions times; the NPT melt compresses it anyway). Returns periodic Atoms with "mol_id"
    and "species"; info records the density actually used."""
    names = names or [t.get_chemical_formula(mode="hill") for t in templates]
    mass = total_mass_amu(templates, counts)
    cen = [_centered(t)[0] for t in templates]
    density = density_g_cm3
    for expansion in range(max_expansions + 1):
        rng = np.random.default_rng(seed)
        L = (mass / (density / 1.66053906660)) ** (1 / 3)
        placed, occupied, ok = [], np.empty((0, 3)), True
        for k in _order(counts, rng):
            for _ in range(max_attempts):
                xyz = cen[k] @ _rotation(rng).T + rng.uniform(size=3) * L
                if len(occupied):
                    d = xyz[:, None] - occupied[None]
                    d -= L * np.round(d / L)
                    if np.min(np.sum(d ** 2, axis=-1)) < min_distance ** 2:
                        continue
                placed.append((k, xyz))
                occupied = np.vstack([occupied, xyz])
                break
            else:
                ok = False
                break
        if ok:
            break
        density /= 1.05
    else:
        raise RuntimeError(f"could not pack {sum(counts)} molecules; lower density_g_cm3 or min_distance")
    atoms = _assemble(placed, templates, names, pbc=True, cell=[L, L, L])
    atoms.info.update(packing_density=float(density), seed=int(seed), expansions=expansion)
    return atoms


# ---------------------------------------------------------------- MD
class SphericalWall:
    """Harmonic wall E = k/2 (r - R)^2 on every atom farther than R from center (eV, Angstrom)."""

    def __init__(self, center, radius, k=1.0):
        self.center, self.radius, self.k = np.asarray(center, float), float(radius), float(k)

    def _excess(self, positions):
        d = positions - self.center
        r = np.linalg.norm(d, axis=1)
        out = np.clip(r - self.radius, 0.0, None)
        return d, r, out

    def adjust_positions(self, atoms, new):
        pass

    def adjust_momenta(self, atoms, momenta):
        pass

    def adjust_forces(self, atoms, forces):
        d, r, out = self._excess(atoms.positions)
        mask = out > 0
        forces[mask] -= (self.k * out[mask] / r[mask])[:, None] * d[mask]

    def adjust_potential_energy(self, atoms):
        return 0.5 * self.k * float(np.sum(self._excess(atoms.positions)[2] ** 2))

    def get_removed_dof(self, atoms):
        return 0

    def todict(self):
        return {"name": "SphericalWall", "kwargs": {"center": self.center.tolist(), "radius": self.radius, "k": self.k}}

    def copy(self):
        return SphericalWall(self.center, self.radius, self.k)


def _molecule_whole(atoms):
    """Unwrap each molecule (minimum image to its first atom) in a periodic cell; in place."""
    if not atoms.pbc.any():
        return atoms
    cell = atoms.cell.array
    inv = np.linalg.inv(cell)
    for m in np.unique(atoms.arrays["mol_id"]):
        idx = np.where(atoms.arrays["mol_id"] == m)[0]
        d = atoms.positions[idx] - atoms.positions[idx[0]]
        f = d @ inv
        f -= np.round(f) * atoms.pbc
        atoms.positions[idx] = atoms.positions[idx[0]] + f @ cell
    return atoms


def minimize(obj, fmax=0.005, steps=20000, chunk=1500, log=None):
    """Minimize atoms (calculator attached) or a cell filter until max force < fmax: BFGS, and when a BFGS
    round stalls (chunk steps without converging), a FIRE round, which copes better with the flat, soft
    landscape of a glass, then BFGS again; at most `steps` steps in all. Returns (converged, steps)."""
    from .bulk import _run
    done, rounds = 0, 0
    while done < steps:
        name = "BFGS" if rounds % 2 == 0 else "FIRE"
        conv, n = _run(obj, name, fmax, min(chunk, steps - done), logfile="-" if log else None)
        done += n
        rounds += 1
        if log:
            log(f"minimize: {name} round {rounds}, {n} steps ({done} total), converged {conv}")
        if conv:
            return True, done
    return False, done


def max_force(atoms):
    return float(np.linalg.norm(atoms.get_forces(), axis=1).max())


def melt_quench(atoms, calculator, *, t_high=550.0, t_low=50.0, heat_ps=2.0, hold_ps=5.0, cool_ps=20.0,
                timestep_fs=1.0, friction_per_fs=0.02, h_mass=2.0, wall_k=1.0, wall_margin=2.0,
                pressure_bar=1.0, hot_pressure_bar=None, fmax=0.005, steps=20000, seed=0, log=None, every_ps=0.25,
                trajectory=None, checkpoint=None):
    """Melt-quench an amorphous structure; returns (minimized Atoms, info dict).

    Blobs (no periodicity) run NVT Langevin inside a SphericalWall (radius = packing radius + margin)
    so the hot liquid cannot evaporate, then the wall is removed and positions minimized. Periodic
    boxes run Berendsen NPT at pressure_bar (the loose packing compresses while hot); with hot_pressure_bar
    they are held at that pressure while heating and hot, and the pressure is lowered linearly to
    pressure_bar while cooling, so a liquid above its boiling point (maleic anhydride boils at about
    475 K) stays condensed instead of foaming. Then cell and
    positions are relaxed together to zero stress (FrechetCellFilter, no symmetry).
    Hydrogens get h_mass (amu) during MD only, to keep 1 fs steps stable at high temperature; this
    changes dynamics, not the potential energy surface, and the minimized energies are unaffected.
    log(str) is called every every_ps with time, temperature, potential energy and (box) density.
    checkpoint: a .npz path; the MD state (positions, momenta, cell, step, log rows) is written there every
    every_ps, and if the file exists the MD continues from it instead of starting over (for jobs that hit
    a time limit). Same inputs must be given on resume; the thermostat noise after a restart differs.
    """
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation
    calculator = resolve(calculator)
    a = atoms.copy()
    a.calc = calculator
    masses0 = a.get_masses().copy()
    m = masses0.copy()
    m[a.numbers == 1] = h_mass
    a.set_masses(m)
    periodic = bool(a.pbc.all())
    wall = None
    if not periodic:
        com = a.get_center_of_mass()
        radius = atoms.info.get("sphere_radius", np.linalg.norm(a.positions - com, axis=1).max()) + wall_margin
        wall = SphericalWall(com, radius, wall_k)
        a.set_constraint(wall)
    rng = np.random.default_rng(seed)
    MaxwellBoltzmannDistribution(a, temperature_K=t_low, rng=rng)
    Stationary(a)
    if not periodic:
        ZeroRotation(a)
    dt = timestep_fs * units.fs
    n_heat, n_hold, n_cool = (int(round(p * 1000 / timestep_fs)) for p in (heat_ps, hold_ps, cool_ps))
    if periodic:
        from ase.md.nptberendsen import NPTBerendsen
        dyn = NPTBerendsen(a, dt, temperature_K=t_low, pressure_au=pressure_bar * units.bar, taut=100 * units.fs,
                           taup=500 * units.fs, compressibility_au=4.57e-5 / units.bar)
        set_t = lambda T: dyn.set_temperature(temperature_K=T)
    else:
        dyn = Langevin(a, dt, temperature_K=t_low, friction=friction_per_fs / units.fs, rng=rng)
        set_t = lambda T: dyn.set_temperature(temperature_K=T)
    traj = None
    if trajectory:
        from ase.io import Trajectory
        traj = Trajectory(trajectory, "w", a)
    t0 = time.time()
    every = max(1, int(round(every_ps * 1000 / timestep_fs)))
    total = n_heat + n_hold + n_cool
    stats, start, t_prev = [], 0, 0.0
    if checkpoint and Path(checkpoint).exists():
        with np.load(checkpoint, allow_pickle=False) as f:
            ck = {k: f[k] for k in f.files}
        if len(ck["positions"]) != len(a) or int(ck["total"]) != total:
            raise ValueError(f"checkpoint {checkpoint} does not match this run")
        a.set_cell(ck["cell"])
        a.positions[:] = ck["positions"]
        a.set_momenta(ck["momenta"])
        start = int(ck["step"])
        stats = json.loads(str(ck["stats"]))
        t_prev = float(ck["seconds"])
        if not periodic:                       # fresh noise for the continued Langevin run
            dyn = Langevin(a, dt, temperature_K=t_low, friction=friction_per_fs / units.fs,
                           rng=np.random.default_rng([seed, start]))
        if log:
            log(f"MD resumed from {Path(checkpoint).name} at {start * timestep_fs / 1000:.2f} ps")

    def save_checkpoint(step):
        if checkpoint:
            tmp = str(checkpoint) + ".tmp.npz"
            np.savez(tmp, positions=a.positions, momenta=a.get_momenta(), cell=a.cell.array, step=step,
                     total=total, stats=json.dumps(stats), seconds=t_prev + time.time() - t0)
            os.replace(tmp, checkpoint)

    def target(i):
        if i < n_heat:
            return t_low + (t_high - t_low) * (i + 1) / n_heat
        if i < n_heat + n_hold:
            return t_high
        return t_high + (t_low - t_high) * (i - n_heat - n_hold + 1) / max(n_cool, 1)

    def target_p(i):
        if i < n_heat + n_hold:
            return hot_pressure_bar
        return hot_pressure_bar + (pressure_bar - hot_pressure_bar) * (i - n_heat - n_hold + 1) / max(n_cool, 1)

    for i in range(start, total):
        set_t(target(i))
        if periodic and hot_pressure_bar is not None:
            dyn.pressure = target_p(i) * units.bar     # set_pressure() is broken in some ASE versions; this is its target in ASE units
        dyn.run(1)
        if (i + 1) % every == 0 or i + 1 == total:
            T = a.get_temperature()
            e = float(a.get_potential_energy())
            row = {"t_ps": (i + 1) * timestep_fs / 1000, "T_target": target(i), "T": float(T), "E_pot": e}
            if periodic:
                row["density_g_cm3"] = float(masses0.sum() / a.get_volume() * 1.66053906660)
                if hot_pressure_bar is not None:
                    row["P_target_bar"] = float(target_p(i))
            stats.append(row)
            if traj is not None:
                traj.write(a)
            save_checkpoint(i + 1)
            if log:
                log(f"MD {row['t_ps']:6.2f}/{total * timestep_fs / 1000:.2f} ps: T {T:6.1f} K (target {row['T_target']:.0f}), "
                    f"E_pot {e:.3f} eV" + (f", density {row['density_g_cm3']:.3f} g/cm3" if periodic else "")
                    + (f", P target {row['P_target_bar']:.0f} bar" if "P_target_bar" in row else "")
                    + f"  [{time.time() - t0:.0f} s]")
    if traj is not None:
        traj.close()
    a.set_constraint()
    a.set_masses(masses0)
    a.arrays.pop("momenta", None)
    a = _molecule_whole(a)
    info = {"md": stats, "md_seconds": t_prev + time.time() - t0, "periodic": periodic}
    if start:
        info["md_resumed_at_step"] = start
    if periodic:
        from ase.filters import FrechetCellFilter
        from .bulk import _run
        a.calc = calculator
        conv, n = minimize(FrechetCellFilter(a), fmax, steps, log=log)
        info.update(minimized_converged=conv, minimize_steps=n,
                    density_g_cm3=float(masses0.sum() / a.get_volume() * 1.66053906660),
                    max_stress_GPa=float(np.abs(a.get_stress()).max() / units.GPa))
    else:
        a.calc = calculator
        conv, n = minimize(a, fmax, steps, log=log)
        info.update(minimized_converged=conv, minimize_steps=n)
    a.calc = calculator
    info["energy"] = float(a.get_potential_energy())
    if log:
        log(f"minimized in {info['minimize_steps']} steps (converged {info['minimized_converged']}), E {info['energy']:.4f} eV"
            + (f", density {info['density_g_cm3']:.3f} g/cm3, max |stress| {info['max_stress_GPa']:.4f} GPa" if periodic else ""))
    a.calc = None
    return a, info


def amorphous_slab(bulk, vacuum=20.0):
    """Slab from a relaxed amorphous box: molecules whole, wrapped by centre of mass into the cell in x, y
    and z, then vacuum added along z (both faces are free amorphous surfaces). Keeps "mol_id"."""
    a = _molecule_whole(bulk.copy())
    cell = a.cell.array
    inv = np.linalg.inv(cell)
    for m in np.unique(a.arrays["mol_id"]):
        idx = a.arrays["mol_id"] == m
        f = a[idx].get_center_of_mass() @ inv
        a.positions[idx] -= np.floor(f) @ cell
    new = cell.copy()
    new[2] = cell[2] / np.linalg.norm(cell[2]) * (np.linalg.norm(cell[2]) + vacuum)
    a.positions[:, 2] += vacuum / 2
    a.set_cell(new, scale_atoms=False)
    a.pbc = (True, True, True)
    a.info["amorphous_slab_vacuum"] = float(vacuum)
    return a


# ---------------------------------------------------------------- exposure
def _sphere_points(n=96):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)


def molecule_exposure(atoms, *, probe=1.4, n_points=96, isolated=None):
    """Solvent-accessible surface area (A^2) of every molecule, Shrake-Rupley with Bondi radii.

    Periodic directions are handled by images. isolated: optional {species or formula: SASA of the
    isolated molecule}; then each row also gets "fraction" = SASA / SASA_isolated. Returns
    {mol_id: {"sasa": ..., "fraction": ..., "com": [...], "n_neighbours": molecules within 4 A}}.
    """
    from scipy.spatial import cKDTree
    pos = atoms.positions
    rad = np.array([BONDI.get(s, 1.7) for s in atoms.get_chemical_symbols()]) + probe
    mol = atoms.arrays["mol_id"]
    shifts = [np.zeros(3)]
    if atoms.pbc.any():
        cell = atoms.cell.array
        rng_ = [(-1, 0, 1) if p else (0,) for p in atoms.pbc]
        shifts = [i * cell[0] + j * cell[1] + k * cell[2] for i in rng_[0] for j in rng_[1] for k in rng_[2]]
    all_pos = np.concatenate([pos + s for s in shifts])
    all_rad = np.tile(rad, len(shifts))
    all_mol = np.tile(mol, len(shifts))
    tree = cKDTree(all_pos)
    pts = _sphere_points(n_points)
    rmax = all_rad.max()
    sasa = np.zeros(len(atoms))
    for i in range(len(atoms)):
        sp = pos[i] + rad[i] * pts
        near = [j for j in tree.query_ball_point(pos[i], rad[i] + rmax) if not (j % len(atoms) == i and np.allclose(all_pos[j], pos[i]))]
        if near:
            d = np.linalg.norm(sp[:, None] - all_pos[near][None], axis=-1)
            free = np.all(d >= all_rad[near][None], axis=1)
        else:
            free = np.ones(len(pts), bool)
        sasa[i] = 4 * np.pi * rad[i] ** 2 * free.mean()
    # neighbouring molecules: any atom pair within 4 A
    contact = cKDTree(all_pos).query_ball_point(pos, 4.0)
    out = {}
    names = atoms.arrays["species"] if "species" in atoms.arrays else None
    for m in np.unique(mol):
        idx = np.where(mol == m)[0]
        nb = {int(all_mol[j]) for i in idx for j in contact[i]} - {int(m)}
        key = (names[idx[0]] if names is not None else atoms[idx].get_chemical_formula(mode="hill"))
        row = {"sasa": float(sasa[idx].sum()), "com": atoms[idx].get_center_of_mass().tolist(), "n_neighbours": len(nb),
               "species": str(key)}
        if isolated and key in isolated:
            row["fraction"] = row["sasa"] / isolated[key]
        out[int(m)] = row
    return out


def isolated_sasa(molecule, probe=1.4, n_points=96):
    a = molecule.copy()
    a.pbc = False
    a.new_array("mol_id", np.zeros(len(a), int))
    return molecule_exposure(a, probe=probe, n_points=n_points)[0]["sasa"]


# ---------------------------------------------------------------- pull-off energies
def min_distance(a, b, cell=None, pbc=None):
    """Smallest distance between two sets of positions; minimum image along periodic directions of cell."""
    d = a[:, None, :] - b[None, :, :]
    if pbc is not None and np.any(pbc):
        f = d @ np.linalg.inv(cell)
        f -= np.round(f) * np.asarray(pbc)
        d = f @ cell
    return float(np.sqrt(np.min(np.sum(d * d, axis=-1)))) if len(a) and len(b) else float("inf")


def pull_off_energies(atoms, calculator, gas_energy, molecules, *, free_radius=12.0, fixed_mask=None, fmax=0.005,
                      steps=5000, log=None, keep_structures=False, rearranged_A=2.0, reinsert=True):
    """Vertical and adiabatic pull-off energy of each molecule id in `molecules` (see module docstring).

    reinsert: after the hole relaxes, put the molecule back where it sat and minimize the same free region.
    If the glass rearranged into a lower-energy arrangement, that reinserted intact structure is lower
    than the original, and adiabatic_reinserted = E(rest, relaxed) + E_gas - min(E_intact, E_reinserted)
    measures only the cost of removing the molecule; basin_shift = E_reinserted - E_intact is the glass's
    own rearrangement. reinsert_ok is False (and adiabatic_reinserted None) if the reinsertion did not
    converge or the molecule ended up closer than 1.6 A to a neighbour.

    atoms: the intact, already minimized structure (with "mol_id"). gas_energy: {formula: eV} of the
    relaxed isolated molecules (same calculator). Only molecules with their centre of mass within
    free_radius (A) of the removed molecule relax, minus any atoms in fixed_mask (bool array).
    log(str) is called after each molecule. Returns a list of rows.
    """
    calculator = resolve(calculator)
    mol = atoms.arrays["mol_id"]
    intact = atoms.copy()
    intact.calc = calculator
    e0 = float(intact.get_potential_energy())
    coms = {int(m): atoms[mol == m].get_center_of_mass() for m in np.unique(mol)}
    cell, pbc = atoms.cell.array, atoms.pbc

    def mic(d):
        if not pbc.any():
            return d
        f = d @ np.linalg.inv(cell)
        f -= np.round(f) * pbc
        return f @ cell

    def single(a):
        a = a.copy()
        a.calc = calculator
        return float(a.get_potential_energy())

    rows, t0 = [], time.time()
    for n, m in enumerate(molecules):
        gone = mol == m
        frozen = atoms[gone].copy()
        for k in ("mol_id", "species"):
            frozen.arrays.pop(k, None)
        frozen.set_cell(None)
        frozen.pbc = False
        formula = frozen.get_chemical_formula(mode="hill")
        e_frozen = single(frozen)
        rest = atoms[~gone].copy()
        e_rest = single(rest)
        near = {k for k, c in coms.items() if k != m and np.linalg.norm(mic(c - coms[m])) <= free_radius}
        rest_mol = rest.arrays["mol_id"]
        fixed = ~np.isin(rest_mol, list(near))
        if fixed_mask is not None:
            fixed |= np.asarray(fixed_mask)[~gone]
        relaxed = rest.copy()
        e_relaxed, conv, nsteps = relax_positions(relaxed, calculator, fmax=fmax, steps=steps, fixed=np.where(fixed)[0])
        disp = np.linalg.norm(relaxed.positions - rest.positions, axis=1)
        e_gas = gas_energy[formula]
        row = {"molecule": int(m), "formula": formula, "species": str(atoms.arrays["species"][gone][0]) if "species" in atoms.arrays else formula,
               "vertical_eV": e_rest + e_frozen - e0, "adiabatic_eV": e_relaxed + e_gas - e0,
               "relaxation_eV": e_relaxed - e_rest, "deformation_eV": e_frozen - e_gas,
               "n_free_molecules": len(near), "converged": bool(conv), "steps": int(nsteps),
               "max_displacement_A": float(disp.max()), "rearranged": bool(disp.max() > rearranged_A), "rms_displacement_free_A": float(np.sqrt(np.mean(disp[~fixed] ** 2))) if (~fixed).any() else 0.0}
        if reinsert:
            # put the molecule back where it sat, into the relaxed hole, and minimize with the same free region:
            # the intact structure in the glass's new arrangement. Taking the lower of the two intact energies
            # cancels a rearrangement of the glass and leaves only the cost of removing the molecule.
            back = relaxed.copy()
            back.set_constraint()
            back.calc = None
            piece = atoms[gone].copy()
            back.extend(piece)
            fixed_back = np.concatenate([fixed, np.zeros(int(gone.sum()), bool)])
            new = np.zeros(len(back), bool)
            new[len(relaxed):] = True
            d_start = min_distance(back.positions[new], back.positions[~new], cell, pbc)
            e_back, conv_b, n_b = relax_positions(back, calculator, fmax=fmax, steps=steps, fixed=np.where(fixed_back)[0])
            d_end = min_distance(back.positions[new], back.positions[~new], cell, pbc)
            mol_shift = float(np.linalg.norm(back.positions[new] - piece.positions, axis=1).max())
            ok = bool(conv_b and d_end > 1.6)       # converged, and the molecule did not bond to a neighbour
            e_ref = min(e0, e_back) if ok else e0
            row.update(reinserted_energy_eV=e_back, basin_shift_eV=e_back - e0, reinsert_converged=bool(conv_b),
                       reinsert_steps=int(n_b), reinsert_min_distance_start_A=d_start, reinsert_min_distance_end_A=d_end,
                       reinsert_molecule_shift_A=mol_shift, reinsert_ok=ok,
                       adiabatic_reinserted_eV=(e_relaxed + e_gas - e_ref) if ok else None)
            row["basin_shift_kJ_mol"] = row["basin_shift_eV"] * KJ_MOL_PER_EV
            row["adiabatic_reinserted_kJ_mol"] = None if row["adiabatic_reinserted_eV"] is None else row["adiabatic_reinserted_eV"] * KJ_MOL_PER_EV
        for k in ("vertical", "adiabatic", "relaxation", "deformation"):
            row[f"{k}_kJ_mol"] = row[f"{k}_eV"] * KJ_MOL_PER_EV
        if keep_structures:
            row["vacancy_atoms"] = relaxed
        rows.append(row)
        if log:
            msg = (f"pull-off {n + 1}/{len(molecules)}: molecule {m} ({row['species']}), vertical {row['vertical_kJ_mol']:.1f}, "
                   f"adiabatic {row['adiabatic_kJ_mol']:.1f} kJ/mol, {nsteps} steps (conv {conv}), max shift {row['max_displacement_A']:.2f} A, "
                   f"{len(near)} molecules free")
            if reinsert:
                msg += (f"; reinserted: intact energy shifted {row['basin_shift_kJ_mol']:+.1f} kJ/mol ({row['reinsert_steps']} steps, "
                        f"closest contact {d_start:.2f} -> {d_end:.2f} A, ok {ok}), adiabatic vs lower intact "
                        + (f"{row['adiabatic_reinserted_kJ_mol']:.1f} kJ/mol" if ok else "n/a"))
            log(msg + f"  [{time.time() - t0:.0f} s]")
    return rows
