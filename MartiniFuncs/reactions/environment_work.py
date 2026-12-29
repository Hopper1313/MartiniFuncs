"""The work of an MD pair's surroundings from reactant to TS: averaging the force, and testing that it is constant.

force_modified applies the environment force F_ext of ONE MD frame, as constant
generalized forces f_q, from the reactant to the TS. Two things about that can
be checked, and this module has the pieces for both:

noise      f_q of one frame carries thermal noise. pair_generalized_force gives
           f_q of a frame; it does not depend on the pair's position or
           orientation, so frames of one molecule pair can be averaged
           (mean_generalized_force) and the average applied with
           reoptimize_pair(generalized_force=...). standard_error allows for
           correlation between successive frames.
constancy  With U_env = E(pair + shell) - E(pair), the work the surroundings
           really do on the pair is U_env(R) - U_env(TS).
           environment_profile computes U_env and the real environment force
           along a path through the pair's MD cavity, with the shell fixed or
           relaxing, to compare with the constant-force work.

Units: eV, Angstrom, radians.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase import Atoms

from MartiniFuncs.reactions.force_modified import (ChargeSpinProxy, _aligned, batched_values_and_derivatives,
                                                   fragment_shear_projector, path_work)


# ---- averaging over frames ---------------------------------------------------------------------------

def pair_generalized_force(pair, reference_ts, specs, *, role_labels):
    """f_q of one PairInput: F_ext with shear, relative rotations and net force projected out, on the specs."""
    roles = np.asarray(reference_ts.arrays["pair_role"]).astype(str)
    first, second = (np.flatnonzero(roles == label) for label in role_labels)
    projector = fragment_shear_projector(pair.atoms.positions, pair.atoms.get_masses(), first, second)
    external = (projector @ np.asarray(pair.external_forces, dtype=float).ravel()).reshape(-1, 3)
    _, bt = batched_values_and_derivatives(pair.atoms.positions[None], specs)
    if np.linalg.matrix_rank(bt[0], tol=1e-6) != external.size - 6:
        raise ValueError("the internal coordinates do not span the pair's internal degrees of freedom")
    return np.linalg.pinv(bt[0], rcond=1e-8) @ external.ravel()                # as InternalForce.from_cartesian


def statistical_inefficiency(series):
    """g >= 1: successive values of a (evenly spaced) series count as len / g independent ones.

    g = 1 + 2 sum_t (1 - t/n) C(t), summed until the autocorrelation C first
    drops to zero (Chodera et al., J. Chem. Theory Comput. 3, 26 (2007)).
    """
    x = np.asarray(series, dtype=float)
    n = len(x)
    x = x - x.mean()
    variance = float(x @ x) / n
    if n < 3 or variance == 0:
        return 1.0
    g = 1.0
    for t in range(1, n - 1):
        c = float(x[:-t] @ x[t:]) / ((n - t) * variance)
        if c <= 0:
            break
        g += 2.0 * c * (1.0 - t / n)
    return max(1.0, g)


def standard_error(series):
    """Standard error of the mean of a correlated series (sample SD x sqrt(g / n)); nan for fewer than 2 values."""
    x = np.asarray(series, dtype=float)
    if len(x) < 2:
        return float("nan")
    return float(x.std(ddof=1) * np.sqrt(statistical_inefficiency(x) / len(x)))


def mean_generalized_force(generalized):
    """Mean f_q over frames (frames x n_specs). All frames must use the same specs and reference labelling."""
    values = np.asarray(generalized, dtype=float)
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError("generalized must be a non-empty finite array, frames x internal coordinates")
    return values.mean(axis=0)


# ---- the real surroundings along a path --------------------------------------------------------------

@dataclass(frozen=True)
class EnvironmentProfile:
    """The surroundings along a pair path inside its shell (environment_profile).

    path: the pair geometries as placed in the cluster (P x N x 3, reference
    order). environment_energy: U_env = E(pair + shell) - E(pair) at each point
    (eV; it includes the shell's own energy, so only differences mean
    something). environment_forces: its force on the pair atoms, F(cluster) -
    F(pair). shells: the shell geometry at each point. converged: per point,
    whether a relaxing shell reached fmax (True for a fixed shell).
    """
    path: np.ndarray
    environment_energy: np.ndarray
    environment_forces: np.ndarray
    pair_energy: np.ndarray
    shells: np.ndarray
    converged: tuple

    @property
    def work(self):
        """Work the surroundings do on the pair from the first to the last point: -(change of U_env), eV."""
        return float(self.environment_energy[0] - self.environment_energy[-1])

    @property
    def force_work(self):
        """The same from the forces, int F_env . dx. Equal to work up to the path's discretization.

        A clear difference from work means a relaxing shell jumped to another
        arrangement between two points.
        """
        return path_work(self.environment_forces, self.path)

    def projected_work(self, masses, first, second):
        """int P F_env . dx, with the part the force method keeps (fragment_shear_projector at each point)."""
        kept = [(fragment_shear_projector(x, masses, first, second) @ f.ravel()).reshape(-1, 3)
                for x, f in zip(self.path, self.environment_forces)]
        return path_work(kept, self.path)


def place_in_cavity(path, cavity, masses):
    """Each path geometry superposed (mass-weighted) on the pair's MD geometry cavity (N x 3)."""
    return np.array([_aligned(np.asarray(x, dtype=float), np.asarray(cavity, dtype=float), masses)[0] for x in path])


def environment_profile(cluster, rows, path, calculator, *, relax=None, shell=None, charge=0, spin=1, fmax=0.03,
                        steps=500, progress=None):
    """EnvironmentProfile of a pair moved along path (P x N x 3, already placed in the cluster's frame).

    rows[k] is the cluster row of path atom k. relax: cluster rows (shell atoms)
    that relax to fmax at every point with the pair held, each point starting
    from the previous one's shell; None keeps the whole shell fixed. shell:
    starting coordinates of the whole cluster for the shell atoms (default: the
    cluster's own). A relaxed shell follows the path, so running the path
    backwards from the last shell shows any hysteresis.
    """
    from ase.constraints import FixAtoms
    from ase.optimize import LBFGS
    rows, path = np.asarray(rows, dtype=int), np.asarray(path, dtype=float)
    symbols = np.asarray(cluster.get_chemical_symbols())
    if relax is not None and np.intersect1d(relax, rows).size:
        raise ValueError("relax must not contain pair rows")
    whole = Atoms(symbols.tolist(), positions=np.array(cluster.positions if shell is None else shell, dtype=float))
    whole.calc = ChargeSpinProxy(calculator, charge=charge, spin=spin)
    alone = Atoms(symbols[rows].tolist(), positions=path[0])
    alone.calc = ChargeSpinProxy(calculator, charge=charge, spin=spin)
    if relax is not None:
        whole.set_constraint(FixAtoms(np.setdiff1d(np.arange(len(whole)), relax)))
    u_env, f_env, e_pair, shells, converged = [], [], [], [], []
    for k, x in enumerate(path):
        positions = whole.positions.copy()
        positions[rows] = x
        whole.set_positions(positions, apply_constraint=False)
        done, taken = True, 0
        if relax is not None and len(relax):
            optimizer = LBFGS(whole, logfile=None, maxstep=0.1)
            done = bool(optimizer.run(fmax=fmax, steps=steps))
            taken = int(optimizer.nsteps)
        alone.positions = x
        energy = float(whole.get_potential_energy())
        forces = np.array(whole.get_forces(apply_constraint=False))[rows]
        e_pair.append(float(alone.get_potential_energy()))
        u_env.append(energy - e_pair[-1])
        f_env.append(forces - np.array(alone.get_forces()))
        shells.append(whole.positions.copy())
        converged.append(done)
        if progress is not None:
            progress(f"point {k + 1}/{len(path)}: U_env - first {u_env[-1] - u_env[0]:+.4f} eV, "
                     f"{taken} shell steps, converged {done}")
    return EnvironmentProfile(path, np.array(u_env), np.array(f_env), np.array(e_pair), np.array(shells),
                              tuple(converged))
