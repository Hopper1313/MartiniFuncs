"""Barriers of an MD pair inside its frozen solvation shell.

The pair is cut out of an MD frame together with the whole molecules around it
(pairs.structures.get_pair_shell_clusters / workflows.postprocess.export_pairs
with a generous shell_radius); select_shell keeps the shell molecules that count
as the pair's environment, and can mark the molecules in contact with the pair
as an inner layer. The (outer) shell is then frozen at its MD geometry while the
pair, and the inner layer if it is to relax, are optimized: reactant, a scan of
the two forming distances, and a saddle-point optimization, so that
barrier = E(TS + shell) - E(R + shell).

select_shell chooses the shell; frozen_shell_reaction runs one pair through
the cmcc frozen-atom drivers (cmcc_reactions.frozen_atoms); two_way_shell_check
then repeats TS and reactant from each other's shell, to see how much of a
barrier is only the relaxing layer having settled differently.
"""
from dataclasses import dataclass, field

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


def select_shell(cluster, *, mode="contact", margin=0.8, radius=None, role_labels=None, scale=1.3, radii=None,
                 inner_margin=None):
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

    inner_margin (Angstrom, optional): kept shell molecules whose contact
    margin is below it are marked as the inner layer; adds the array
    shell_layer ("pair", "inner", "outer") and info inner_margin and
    n_inner_molecules. frozen_shell_reaction(relax_inner=True) relaxes them.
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
    inner = []
    if inner_margin is not None:
        rows_all, margins_all = shell_contact_margins(cluster, role_labels=role_labels, scale=scale, radii=radii)
        inner_ids = {tuple(r) for r, m in zip(rows_all, margins_all) if m < inner_margin}
        inner = [tuple(r) in inner_ids for r in keep]
    order = np.concatenate([fragments.pair, *keep]) if keep else np.asarray(fragments.pair)
    out = Atoms(np.asarray(cluster.get_chemical_symbols())[order].tolist(), positions=cluster.positions[order])
    for name, values in cluster.arrays.items():
        if name not in ("numbers", "positions"):
            out.new_array(name, np.asarray(values)[order])
    out.new_array("source_row", np.asarray(order, dtype=int))
    if inner_margin is not None:
        layer = ["pair"] * len(fragments.pair)
        for molecule, is_inner in zip(keep, inner):
            layer += ["inner" if is_inner else "outer"] * len(molecule)
        out.new_array("shell_layer", np.array(layer, dtype="<U5"))
    out.info.update(cluster.info)
    out.info.update(shell_mode=mode, n_shell=int(len(order) - len(fragments.pair)), n_shell_molecules=len(keep))
    if mode == "contact":
        out.info["shell_margin"] = float(margin)
    else:
        out.info["shell_radius"] = float(radius)
    if inner_margin is not None:
        out.info.update(inner_margin=float(inner_margin), n_inner_molecules=int(sum(inner)))
    if "pair_role" in out.arrays:
        roles = np.asarray(out.arrays["pair_role"]).astype(str)
        if not np.all(roles[len(fragments.pair):] == SHELL_LABEL):
            raise ValueError("selected shell rows are not all labelled shell")
    return out


# ---- one pair in its frozen shell --------------------------------------------------------------------

def _wavenumber_per_root_ev_angstrom2_amu():
    """cm^-1 per sqrt(eV / (Angstrom^2 amu))."""
    from ase import units
    return float(np.sqrt(units._e / units._amu) * 1e10 / (2 * np.pi * units._c * 100))


def free_atom_frequencies(atoms, calculator, free, *, charge=0, spin=1, step=0.005):
    """Harmonic frequencies (cm^-1, imaginary as negative, ascending) and Cartesian modes of the free atoms.

    Central finite differences of the model forces (2 x 3 x len(free) force
    calls on the whole cluster), the other atoms held where they are. Nothing
    is projected out: with the shell frozen, moving the free atoms rigidly
    against it is a real vibration. modes[k] is an (N, 3) array (zero on the
    frozen atoms), scaled so the atom moving most moves 1 Angstrom.
    """
    from MartiniFuncs.reactions.force_modified import ChargeSpinProxy
    free = np.asarray(free, dtype=int)
    work = Atoms(atoms.get_chemical_symbols(), positions=atoms.positions.copy())
    work.calc = ChargeSpinProxy(calculator, charge=charge, spin=spin)
    x0 = work.positions.copy()
    n = 3 * len(free)
    hessian = np.zeros((n, n))
    for k in range(n):
        atom, axis = free[k // 3], k % 3
        forces = []
        for sign in (1, -1):
            x = x0.copy()
            x[atom, axis] += sign * step
            work.positions = x
            forces.append(work.get_forces()[free].ravel())
        hessian[k] = -(forces[0] - forces[1]) / (2 * step)
    hessian = 0.5 * (hessian + hessian.T)
    masses = np.repeat(atoms.get_masses()[free], 3)
    values, vectors = np.linalg.eigh(hessian / np.sqrt(np.outer(masses, masses)))
    frequencies = np.sign(values) * np.sqrt(np.abs(values)) * _wavenumber_per_root_ev_angstrom2_amu()
    modes = []
    for v in vectors.T:
        displacement = (v / np.sqrt(masses)).reshape(-1, 3)
        full = np.zeros_like(x0)
        full[free] = displacement / np.linalg.norm(displacement, axis=1).max()
        modes.append(full)
    return frequencies, modes


@dataclass(frozen=True)
class FrozenShellResult:
    """Reactant and TS of one pair inside its frozen shell. Energies eV (whole cluster, plain model energy).

    reactant / transition_state: the cluster (frozen shell rows unchanged) at
    the optimized geometries; reactant is the minimized MD geometry. scan: one
    dict per scan point (targets and realized forming distances, Angstrom;
    energy; converged). forming: the two forming bonds as cluster rows.
    ts_check: force_modified.TransitionStateCheck of the TS from
    free_atom_frequencies (None if not run); valid here also needs a converged
    search and both forming distances in forming_range. matched: the
    MatchedReactant reached downhill from a valid TS (None otherwise). info:
    reactant / saddle optimizer info, scan_max_index (highest scan point),
    saddle_start_index, saddle_attempts, n_shell_molecules.
    """
    reactant: Atoms
    transition_state: Atoms
    energy_reactant: float
    energy_transition_state: float
    scan: list
    forming: tuple
    ts_check: object = None
    info: dict = field(default_factory=dict)
    matched: object = None

    @property
    def barrier(self):
        """E(TS + shell) - E(R + shell), eV, from the minimized MD geometry.

        If a relaxing inner layer rearranged between the two, that energy is in here too.
        """
        return self.energy_transition_state - self.energy_reactant

    @property
    def matched_barrier(self):
        """E(TS + shell) - E(matched R + shell), eV: from the reactant on the TS's own downhill side (None without one)."""
        if self.matched is None or not self.matched.is_reactant:
            return None
        return self.energy_transition_state - self.matched.energy


@dataclass(frozen=True)
class MatchedReactant:
    """The minimum reached downhill from a TS on its reactant side (matched_reactant). Energy eV, lengths Angstrom.

    is_reactant: the minimization converged with both forming distances above
    the TS range. shell_rms / shell_max: how far the relaxing shell atoms are
    from their positions at the TS (nan without any).
    """
    atoms: Atoms
    energy: float
    distances: list
    is_reactant: bool
    shell_rms: float
    shell_max: float
    info: dict


# Both forming distances (Angstrom) must lie in this range at a Diels-Alder TS; the gas-phase
# anthracene + maleic anhydride reference TS has 2.22 and 2.23.
FORMING_RANGE = (1.7, 2.6)


def _distances(x, forming):
    return [float(np.linalg.norm(x[i] - x[j])) for i, j in forming]


def _cluster_molecule(cluster, calculator, *, charge, spin):
    from MartiniFuncs.reactions.force_modified import cmcc_evaluator, psience_molecule
    return psience_molecule(cluster, cmcc_evaluator(cluster.get_chemical_symbols(), calculator, charge=charge,
                                                    spin=spin), charge=charge, spin=spin)


def _as_atoms(cluster, molecule, frozen):
    """The cluster at a Molecule's coordinates; frozen rows copied back exactly (no Bohr round-trip noise)."""
    from MartiniFuncs.reactions.force_modified import _units
    out = cluster.copy()
    x = np.asarray(molecule.coords, dtype=float) / _units()[0]
    x[frozen] = cluster.positions[frozen]
    out.positions = x
    return out


def frozen_rows(cluster, pair_rows, *, relax_inner=True):
    """(frozen, flexible) rows: flexible is the shell_layer "inner" when relax_inner, frozen the rest of the shell."""
    flexible = np.array([], dtype=int)
    if relax_inner and "shell_layer" in cluster.arrays:
        flexible = np.flatnonzero(np.asarray(cluster.arrays["shell_layer"]).astype(str) == "inner")
    return np.setdiff1d(np.arange(len(cluster)), np.concatenate([pair_rows, flexible])), flexible


def saddle_starts(scan, *, forming_range=FORMING_RANGE, target=2.225, count=2):
    """Scan indices to start the saddle search from, best first.

    Only points with both forming distances in forming_range count: a relaxing
    shell can rearrange earlier in the scan and leave a higher point there that
    has nothing to do with the reaction. First the highest of them, then the
    one whose distances are closest to target (Angstrom, the gas-phase TS),
    then the rest by energy. With none in range: the highest scan point.
    """
    low, high = forming_range
    inside = [k for k, p in enumerate(scan) if k and all(low <= d <= high for d in p["distances"])]
    if not inside:
        return [int(np.argmax([p["energy"] for p in scan]))]
    by_energy = sorted(inside, key=lambda k: -scan[k]["energy"])
    nearest = min(inside, key=lambda k: sum((d - target) ** 2 for d in scan[k]["distances"]))
    return list(dict.fromkeys([by_energy[0], nearest, *by_energy]))[:count]


def check_frozen_ts(ts, calculator, forming, pair_rows, *, charge=0, spin=1, threshold=None, min_projection=0.05,
                    forming_range=FORMING_RANGE, step=0.005, converged=True):
    """(TransitionStateCheck, lowest mode) of a TS in its shell, from free_atom_frequencies of the pair.

    valid: converged, both forming distances in forming_range, one frequency
    below -threshold, and both forming bonds changing by >= min_projection
    with the same sign along it.
    """
    from MartiniFuncs.reactions.force_modified import IMAGINARY_THRESHOLD, TransitionStateCheck
    threshold = IMAGINARY_THRESHOLD if threshold is None else threshold
    frequencies, modes = free_atom_frequencies(ts, calculator, pair_rows, charge=charge, spin=spin, step=step)
    mode = modes[0]
    projections = []
    for i, j in forming:
        bond = ts.positions[i] - ts.positions[j]
        projections.append(float((mode[i] - mode[j]) @ bond / np.linalg.norm(bond)))
    n_imaginary = int(np.sum(frequencies < -threshold))
    low, high = forming_range
    valid = (converged and all(low <= d <= high for d in _distances(ts.positions, forming))
             and n_imaginary == 1 and all(abs(p) >= min_projection for p in projections)
             and len({float(np.sign(p)) for p in projections}) == 1)
    return TransitionStateCheck(frequencies, n_imaginary, tuple(forming), tuple(projections), float(threshold),
                                bool(valid), "finite_diff_free_atoms"), mode


def matched_reactant(ts, calculator, forming, pair_rows, mode, *, charge=0, spin=1, relax_inner=True, push=0.1,
                     maxstep=0.05, fmax=0.01, steps=2000, forming_range=FORMING_RANGE):
    """Relax from a TS to the reactant on its own downhill side, so both share one shell arrangement.

    The reactant minimized from the MD geometry can differ from the TS by a
    rearrangement of the relaxing shell; a barrier between those two mixes
    that energy in. Here the pair is displaced along its imaginary mode
    (largest atom by push, Angstrom) in the direction that opens the forming
    bonds, then every free atom is minimized with short BFGS steps (maxstep,
    Angstrom). This follows the downhill side closely but is not an IRC.
    Returns a MatchedReactant; its shell_rms shows whether the shell still moved.
    """
    from cmcc_reactions.frozen_atoms import frozen_optimize
    frozen, flexible = frozen_rows(ts, pair_rows, relax_inner=relax_inner)
    opening = sum(float((mode[i] - mode[j]) @ (ts.positions[i] - ts.positions[j])) for i, j in forming)
    start = ts.copy()
    start.positions = ts.positions + (1.0 if opening > 0 else -1.0) * push * mode
    molecule, info = frozen_optimize(_cluster_molecule(start, calculator, charge=charge, spin=spin), frozen,
                                     fmax=fmax, steps=steps, optimizer_options={"maxstep": maxstep})
    atoms = _as_atoms(ts, molecule, frozen)
    distances = _distances(atoms.positions, forming)
    moved = np.linalg.norm(atoms.positions - ts.positions, axis=1)[flexible]
    return MatchedReactant(atoms, info["energy"], distances,
                           bool(info["converged"] and min(distances) > forming_range[1]),
                           float(np.sqrt((moved ** 2).mean())) if len(moved) else float("nan"),
                           float(moved.max()) if len(moved) else float("nan"), info)


def cluster_forming_bonds(cluster, reference, *, role_labels, scale=1.3):
    """The reference TS's two forming bonds as rows of the cluster (via mapping.map_reference on the pair)."""
    from MartiniFuncs.reactions.force_modified import forming_bonds
    from MartiniFuncs.reactions.mapping import map_reference
    fragments = Fragments.from_structure(cluster, role_labels=role_labels, scale=scale)
    rows = np.asarray(fragments.pair)
    pair = Atoms(np.asarray(cluster.get_chemical_symbols())[rows].tolist(), positions=cluster.positions[rows])
    pair.new_array("pair_role", np.asarray(cluster.arrays["pair_role"])[rows])
    order, _ = map_reference(pair, reference, role_labels=fragments.role_labels, scale=scale)
    return tuple((int(rows[order[i]]), int(rows[order[j]]))
                 for i, j in forming_bonds(reference, role_labels=fragments.role_labels)), rows


def frozen_shell_reaction(cluster, calculator, reference_ts, *, role_labels=None, charge=0, spin=1, scale=1.3,
                          fmax=0.01, steps=2000, scan_end=1.9, scan_step=0.1, scan_fmax=0.03, scan_steps=500,
                          scan_drop=None, initial_step=0.02, check_ts=True, threshold=None, min_projection=0.05,
                          hessian_step=0.005, saddle_method="prfo", relax_inner=True, max_step=0.1,
                          hessian_every=5, environment_steps=500, saddle_steps=100, saddle_attempts=2,
                          forming_range=FORMING_RANGE, search_range=(1.5, 3.0), match_reactant=True,
                          saddle_log=None, progress=print):
    """Reactant, forming-distance scan, saddle point, TS check and matched reactant of one pair in its frozen shell.

    cluster: select_shell output (pair + shell rows, pair_role). reference_ts:
    the gas-phase TS with pair_role (only its forming bonds are used). Free
    atoms: the pair, plus the inner layer (shell_layer "inner", from
    select_shell(inner_margin=...)) when relax_inner; every other shell atom is
    frozen. Steps (via cmcc_reactions.frozen_atoms):

    1. reactant: minimize the free atoms (fmax, eV/Angstrom);
    2. scan: hold both forming distances and step them together, linearly
       from their reactant values to scan_end (Angstrom; a bond already
       shorter is held at its value) in steps of about scan_step, minimizing
       the other free atoms at each point (scan_fmax). It runs to the end:
       scan_drop (eV below the running maximum) can stop it early, but a
       rearranging inner layer also drops the energy, long before the TS;
    3. saddle, from up to saddle_attempts scan points (saddle_starts: the
       highest with both distances in forming_range first) until one gives a
       valid TS, to fmax on every free atom within saddle_steps:
       saddle_method "prfo" (default): eigenvector following on the pair
       (finite-difference pair Hessian every hessian_every steps, steps capped
       at max_step Angstrom), climbing the mode that overlaps most with the
       forming bonds closing, the inner layer minimized after each step; it
       gives up when a forming distance leaves search_range (Angstrom);
       "dimer": ASE dimer along the scan tangent (initial_step);
    4. ts_check (check_ts): check_frozen_ts;
    5. matched reactant (match_reactant, needs a valid TS): matched_reactant,
       the reference for FrozenShellResult.matched_barrier.

    progress(str) gets one line per step. Returns FrozenShellResult.
    """
    from cmcc_reactions.frozen_atoms import frozen_optimize, frozen_relaxed_scan, frozen_saddle
    from MartiniFuncs.reactions.force_modified import _units
    if saddle_method not in ("prfo", "dimer"):
        raise ValueError("saddle_method must be 'prfo' or 'dimer'")
    if saddle_attempts < 1:
        raise ValueError("saddle_attempts must be at least 1")
    say = progress or (lambda *_: None)
    labels = role_labels or tuple(dict.fromkeys(np.asarray(reference_ts.arrays["pair_role"]).astype(str)))
    forming, pair_rows = cluster_forming_bonds(cluster, reference_ts, role_labels=labels, scale=scale)
    frozen, flexible = frozen_rows(cluster, pair_rows, relax_inner=relax_inner)
    say(f"free atoms: pair {len(pair_rows)} + inner shell {len(flexible)}; frozen {len(frozen)}")
    bohr, _ = _units()
    mol = _cluster_molecule(cluster, calculator, charge=charge, spin=spin)

    reactant_mol, reactant_info = frozen_optimize(mol, frozen, fmax=fmax, steps=steps)
    reactant = _as_atoms(cluster, reactant_mol, frozen)
    start = _distances(reactant.positions, forming)
    say(f"reactant: E {reactant_info['energy']:.4f} eV, fmax {reactant_info['fmax']:.4f}, "
        f"{reactant_info['steps']} steps; forming {np.round(start, 3).tolist()} A")

    if max(start) <= scan_end:
        raise ValueError(f"the reactant's forming distances {np.round(start, 3).tolist()} A are already at or "
                         f"below scan_end = {scan_end} A; nothing to scan")
    ends = np.minimum(start, scan_end)                  # a bond already shorter than scan_end is held, not stretched
    n_points = max(2, int(np.ceil((max(start) - scan_end) / scan_step)) + 1)
    targets = np.linspace(start, ends, n_points)[1:]
    scan = [dict(targets=list(start), distances=start, energy=reactant_info["energy"], converged=True)]
    geometries = [reactant.positions]
    current, best = reactant_mol, reactant_info["energy"]
    for k, row in enumerate(targets, start=1):
        [(current, info)] = frozen_relaxed_scan(current, frozen, forming, [row], fmax=scan_fmax, steps=scan_steps)
        x = np.asarray(current.coords, dtype=float) / bohr
        scan.append(dict(targets=row.tolist(), distances=_distances(x, forming), energy=info["energy"],
                         converged=info["converged"]))
        geometries.append(x)
        best = max(best, info["energy"])
        say(f"scan {k}/{len(targets)}: forming {np.round(row, 3).tolist()} A, "
            f"E - E_R {info['energy'] - reactant_info['energy']:+.4f} eV, {info['steps']} steps")
        if scan_drop is not None and info["energy"] < best - scan_drop:
            say(f"scan stopped: {scan_drop} eV below its maximum")
            break
    top = int(np.argmax([p["energy"] for p in scan]))
    if top == 0 or top == len(scan) - 1:
        say(f"warning: scan maximum at {'the reactant' if top == 0 else 'the last point'}")

    def search(k):
        x = geometries[k]
        closing = np.zeros_like(x)                      # the forming atoms approaching each other
        for i, j in forming:
            u = (x[j] - x[i]) / np.linalg.norm(x[j] - x[i])
            closing[i] += u
            closing[j] -= u
        start_mol = current.modify(coords=x * bohr)
        if saddle_method == "prfo":
            return frozen_saddle(start_mol, frozen, direction=closing, method="prfo", core_atoms=pair_rows,
                                 fmax=fmax, steps=saddle_steps, max_step=max_step, hessian_every=hessian_every,
                                 hessian_step=hessian_step, environment_steps=environment_steps,
                                 bond_limits=[(bond, search_range) for bond in forming], logfile=saddle_log)
        tangent = geometries[min(k + 1, len(scan) - 1)] - geometries[max(k - 1, 0)]
        tangent[frozen] = 0.0
        if np.linalg.norm(tangent) < 1e-8:              # no usable scan tangent: bring the forming atoms together
            tangent = closing
        return frozen_saddle(start_mol, frozen, direction=tangent, fmax=fmax, steps=saddle_steps,
                             initial_step=initial_step)

    def check_of(atoms, converged):
        return check_frozen_ts(atoms, calculator, forming, pair_rows, charge=charge, spin=spin, threshold=threshold,
                               min_projection=min_projection, forming_range=forming_range, step=hessian_step,
                               converged=converged)

    attempts = []
    for k in saddle_starts(scan, forming_range=forming_range, count=saddle_attempts):
        say(f"saddle search from scan point {k}: forming {np.round(scan[k]['distances'], 3).tolist()} A, "
            f"E - E_R {scan[k]['energy'] - reactant_info['energy']:+.4f} eV")
        saddle_mol, info = search(k)
        ts = _as_atoms(cluster, saddle_mol, frozen)
        say(f"saddle: E - E_R {info['energy'] - reactant_info['energy']:+.4f} eV, fmax {info['fmax']:.4f}, "
            f"{info['steps']} steps, converged {info['converged']}"
            f"{' (' + info['stopped'] + ')' if info.get('stopped') else ''}; "
            f"forming {np.round(_distances(ts.positions, forming), 3).tolist()} A")
        check, mode = check_of(ts, True) if check_ts and info["converged"] else (None, None)
        attempts.append((k, ts, info, check, mode))
        if info["converged"] and (check is None or check.valid):
            break
    # a valid TS, else a converged point, else the first attempt
    k, ts, saddle_info, check, mode = max(
        attempts, key=lambda a: (a[3] is not None and a[3].valid, bool(a[2]["converged"])))
    if check_ts:
        if check is None:
            check, mode = check_of(ts, False)
        say(f"TS check: valid {check.valid}; {check.n_imaginary} below -{check.threshold:g} cm^-1; lowest "
            f"{np.round(check.frequencies[:3], 1).tolist()}; forming-bond change {np.round(check.projections, 3).tolist()}")

    matched = None
    if match_reactant and check is not None and check.valid:
        matched = matched_reactant(ts, calculator, forming, pair_rows, mode, charge=charge, spin=spin,
                                   relax_inner=relax_inner, fmax=fmax, steps=steps, forming_range=forming_range)
        say(f"matched reactant: E_TS - E {saddle_info['energy'] - matched.energy:+.4f} eV, forming "
            f"{np.round(matched.distances, 3).tolist()} A, {matched.info['steps']} steps, is reactant "
            f"{matched.is_reactant}; relaxed shell moved {matched.shell_rms:.3f} A rms from the TS")
    info = dict(reactant=reactant_info, saddle=saddle_info, scan_max_index=top, saddle_start_index=int(k),
                saddle_attempts=len(attempts), n_shell_molecules=cluster.info.get("n_shell_molecules"),
                n_flexible_atoms=int(len(flexible)), saddle_method=saddle_method)
    return FrozenShellResult(reactant, ts, reactant_info["energy"], saddle_info["energy"], scan, forming, check, info,
                             matched)


# ---- does the barrier depend on how the relaxing shell settled? --------------------------------------

def shell_energy_parts(atoms, calculator, pair_rows, *, charge=0, spin=1):
    """Energies (eV) of a cluster and its parts: total, pair (alone), shell (alone), interaction (the rest).

    The pair and the shell are each evaluated at their geometry in the
    cluster. A shell part that differs between reactant and TS is the shell's
    own rearrangement.
    """
    from MartiniFuncs.reactions.force_modified import ChargeSpinProxy
    pair_rows = np.asarray(pair_rows, dtype=int)
    shell_rows = np.setdiff1d(np.arange(len(atoms)), pair_rows)
    symbols = np.asarray(atoms.get_chemical_symbols())

    def energy(rows):
        part = Atoms(symbols[rows].tolist(), positions=atoms.positions[rows])
        part.calc = ChargeSpinProxy(calculator, charge=charge, spin=spin)
        return float(part.get_potential_energy())

    total, pair, shell = energy(np.arange(len(atoms))), energy(pair_rows), energy(shell_rows)
    return dict(total=total, pair=pair, shell=shell, interaction=total - pair - shell)


def pair_in_shell(pair_source, shell_source, pair_rows, *, relax_inner=True):
    """shell_source's cluster with the pair at pair_source's positions (same rows, same frozen atoms)."""
    frozen, _ = frozen_rows(shell_source, pair_rows, relax_inner=relax_inner)
    if (pair_source.get_chemical_symbols() != shell_source.get_chemical_symbols()
            or not np.allclose(pair_source.positions[frozen], shell_source.positions[frozen], rtol=0, atol=1e-5)):
        raise ValueError("the two clusters are not the same pair in the same frozen shell")
    out = shell_source.copy()
    x = shell_source.positions.copy()
    x[pair_rows] = pair_source.positions[pair_rows]
    out.positions = x
    return out


@dataclass(frozen=True)
class ShellState:
    """One stationary point of a pair in its shell. kind "ts" or "reactant"; source says how it was reached.

    usable: a valid TS, or a converged minimum with both forming distances
    above the TS range. parts: shell_energy_parts. partner: for a reactant,
    the name of the TS it was relaxed from (None otherwise).
    """
    name: str
    kind: str
    source: str
    atoms: Atoms
    parts: dict
    distances: list
    usable: bool
    partner: object = None
    info: dict = field(default_factory=dict)

    @property
    def energy(self):
        return self.parts["total"]


@dataclass(frozen=True)
class TwoWayShellResult:
    """States found by two_way_shell_check, in the order they were found (the first run's own come first)."""
    states: list
    rounds: int

    def lowest(self, kind):
        """The lowest usable state of a kind (None without one)."""
        usable = [s for s in self.states if s.kind == kind and s.usable]
        return min(usable, key=lambda s: s.energy) if usable else None

    @property
    def barrier(self):
        """Lowest TS minus lowest reactant over every shell arrangement found, eV (None if either is missing)."""
        ts, reactant = self.lowest("ts"), self.lowest("reactant")
        return None if ts is None or reactant is None else ts.energy - reactant.energy

    def own_barriers(self):
        """{TS name: E(TS) - E(the reactant relaxed from it)}, eV, for each usable TS with a usable reactant."""
        by_name = {s.name: s for s in self.states}
        return {s.partner: by_name[s.partner].energy - s.energy for s in self.states
                if s.kind == "reactant" and s.partner and s.usable and by_name[s.partner].usable}


def two_way_shell_check(ts, matched, md_reactant, calculator, forming, pair_rows, *, charge=0, spin=1,
                        relax_inner=True, fmax=0.01, steps=2000, saddle_steps=100, max_step=0.1, hessian_every=5,
                        hessian_step=0.005, environment_steps=500, search_range=(1.5, 3.0),
                        forming_range=FORMING_RANGE, max_rounds=3, tolerance=0.02, saddle_log=None, progress=print):
    """Search the TS and the reactant again from each other's shell arrangement.

    The relaxing shell only finds the nearest minimum, so the TS and the
    reactant of one pair can sit in shell arrangements of different quality
    and that difference ends up in the barrier. ts, matched, md_reactant: one
    frozen_shell_reaction result (matched may be None). Then

    - TS: the TS's pair is put into the shell of the matched reactant and of
      the MD reactant, the shell relaxed around it, and the saddle search
      (P-RFO) repeated; each valid TS is relaxed to its own reactant. While
      that lowers the best TS by more than tolerance (eV), the TS's pair goes
      into its newest reactant's shell again (max_rounds rounds in all);
    - reactant: besides those, the MD reactant's pair is put into the shell of
      the lowest reactant and minimized.

    If the shell movement between reactant and TS belongs to the reaction, the
    new searches come back to the first energies. Returns TwoWayShellResult:
    barrier is the lowest TS minus the lowest reactant.
    """
    from cmcc_reactions.frozen_atoms import frozen_optimize, frozen_saddle
    say = progress or (lambda *_: None)
    pair_rows = np.asarray(pair_rows, dtype=int)
    frozen, _ = frozen_rows(ts, pair_rows, relax_inner=relax_inner)
    states = []

    def add(name, kind, source, atoms, usable, partner=None, info=None):
        state = ShellState(name, kind, source, atoms, shell_energy_parts(atoms, calculator, pair_rows, charge=charge,
                                                                         spin=spin),
                           _distances(atoms.positions, forming), bool(usable), partner, info or {})
        states.append(state)
        say(f"{name} ({source}): E - E(first TS) {state.energy - states[0].energy:+.4f} eV, forming "
            f"{np.round(state.distances, 3).tolist()} A, usable {state.usable}")
        return state

    def is_reactant(atoms):
        return min(_distances(atoms.positions, forming)) > forming_range[1]

    first = add("ts_first", "ts", "first run", ts, True)
    donors = []
    if matched is not None:
        donors.append(add("r_first", "reactant", "first run, relaxed from its TS", matched, is_reactant(matched),
                          "ts_first"))
    donors.append(add("r_md", "reactant", "first run, minimized MD geometry", md_reactant, is_reactant(md_reactant)))

    best, rounds = first, 0
    for rounds in range(1, max_rounds + 1):
        found = []
        for donor in donors:
            start = pair_in_shell(best.atoms, donor.atoms, pair_rows, relax_inner=relax_inner)
            closing = np.zeros_like(start.positions)
            for i, j in forming:
                u = start.positions[j] - start.positions[i]
                closing[i] += u / np.linalg.norm(u)
                closing[j] -= u / np.linalg.norm(u)
            molecule, info = frozen_saddle(_cluster_molecule(start, calculator, charge=charge, spin=spin), frozen,
                                           direction=closing, method="prfo", core_atoms=pair_rows, fmax=fmax,
                                           steps=saddle_steps, max_step=max_step, hessian_every=hessian_every,
                                           hessian_step=hessian_step, environment_steps=environment_steps,
                                           bond_limits=[(bond, search_range) for bond in forming],
                                           logfile=saddle_log)
            atoms, check, mode = _as_atoms(start, molecule, frozen), None, None
            if info["converged"]:
                check, mode = check_frozen_ts(atoms, calculator, forming, pair_rows, charge=charge, spin=spin,
                                              forming_range=forming_range, step=hessian_step)
            name = f"ts_{rounds}_{donor.name}"
            state = add(name, "ts", f"round {rounds}, in the shell of {donor.name}", atoms,
                        check is not None and check.valid, info=dict(
                            steps=info["steps"], converged=info["converged"], stopped=info["stopped"],
                            fmax=info["fmax"], n_imaginary=None if check is None else check.n_imaginary,
                            lowest=None if check is None else float(check.frequencies[0])))
            if not state.usable:
                continue
            m = matched_reactant(atoms, calculator, forming, pair_rows, mode, charge=charge, spin=spin,
                                 relax_inner=relax_inner, fmax=fmax, steps=steps, forming_range=forming_range)
            found.append((state, add(f"r_{rounds}_{donor.name}", "reactant", f"relaxed from {name}", m.atoms,
                                     m.is_reactant, name, dict(steps=m.info["steps"], fmax=m.info["fmax"],
                                                               shell_rms=m.shell_rms, shell_max=m.shell_max))))
        if not found:
            break
        lowest, reactant = min(found, key=lambda pair: pair[0].energy)
        improved = lowest.energy < best.energy - tolerance
        if lowest.energy < best.energy:
            best = lowest
        if not improved or not reactant.usable:
            break
        donors = [reactant]

    usable = [s for s in states if s.kind == "reactant" and s.usable and s.name != "r_md"]
    if usable:
        donor = min(usable, key=lambda s: s.energy)
        start = pair_in_shell(md_reactant, donor.atoms, pair_rows, relax_inner=relax_inner)
        molecule, info = frozen_optimize(_cluster_molecule(start, calculator, charge=charge, spin=spin), frozen,
                                         fmax=fmax, steps=steps)
        atoms = _as_atoms(start, molecule, frozen)
        add("r_md_pair", "reactant", f"MD reactant's pair in the shell of {donor.name}", atoms,
            info["converged"] and is_reactant(atoms), info=dict(steps=info["steps"], fmax=info["fmax"]))
    return TwoWayShellResult(states, rounds)
