"""Umbrella sampling of one diene + dienophile pair in its periodic box, through PLUMED in LAMMPS.

Workflow (docs/workflow_guide.md, "Umbrella sampling"):

1. Targets. cache_targets turns (diene molecule, dienophile molecule, cached
   frame) picks, e.g. from pairs.lifetimes.contact_episodes, into
   UmbrellaTarget records: the LAMMPS atom IDs of the two forming bonds
   (diene terminus, alkene carbon) as measured at that frame, plus, for
   models with a ring dihedral (cpd_n4t), the atoms that define it. It can
   also cut that frame out of the dump for LAMMPS read_dump.
2. Collective variables, in PLUMED (UNITS LENGTH=A ENERGY=eV TIME=ps):
   d1, d2 the forming distances (minimum image), xi = (d1 + d2)/2, and phi the
   ring dihedral (radians), always printed so exo/endo changes are seen.
   A Window restrains xi ("mean"), (d1, d2) ("pair"), or xi together with the
   asymmetry dl = d1 - d2 ("skew", separate kappas) with
   0.5 * sum_d kappa_d (x_d - center_d)^2, PLUMED's RESTRAINT. "mean" leaves
   the two bonds free to form asynchronously; "skew" drives them to.
3. Pulling run (Pull, MOVINGRESTRAINT) from the target's frame toward the
   product, writing a data file every few steps; assign_window_starts picks,
   for every window, the snapshot whose CV values are closest to its center.
4. Window runs (lammps_window_input): NPT from that snapshot with the window's
   restraint. Unbias with sampling.reweighting (WHAM, or MBAR via pymbar).

The pull and window LAMMPS inputs follow examples/lammps/restart_templates:
they assume the fairchem-lammps driver (no pair_style; model, charge and spin
come from the driver configuration) and keep run as the last command.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

KB_EV_PER_K = 8.617333262e-5
CV_KINDS = ("mean", "pair", "skew")
_CV_ARGS = {"mean": "xi", "pair": "d1,d2", "skew": "xi,dl"}


# ----------------------------------------------------------------------------- targets

@dataclass(frozen=True)
class UmbrellaTarget:
    """One pair at one frame, with the LAMMPS atom IDs the PLUMED collective variables need.

    forming_bonds holds two (diene terminus, alkene carbon) LAMMPS IDs, matched
    as measure_diels_alder matches them at this frame; forming_distances are
    those distances (Angstrom). ring_dihedral_atoms, when the pair model has a
    ring dihedral, is (bridge, (terminus, terminus), (alkene, alkene), nitrogen):
    the dihedral bridge - termini midpoint - alkene midpoint - nitrogen.
    Molecule indices refer to the cache's molecule_atom_ids (-1 when unknown).
    frame_file, if set, holds just this frame of the dump (for read_dump).
    """
    pair_model: str
    first_molecule: int
    second_molecule: int
    source_frame: int
    timestep: int
    time_ps: float
    forming_bonds: tuple
    forming_distances: tuple
    ring_dihedral_atoms: tuple | None = None
    ring_dihedral: float | None = None
    approach_type: str | None = None
    frame_file: str | None = None

    @property
    def mean_distance(self):
        return float(np.mean(self.forming_distances))

    def to_json(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        data["forming_bonds"] = tuple(tuple(b) for b in data["forming_bonds"])
        data["forming_distances"] = tuple(data["forming_distances"])
        if data.get("ring_dihedral_atoms") is not None:
            bridge, termini, alkene, nitrogen = data["ring_dihedral_atoms"]
            data["ring_dihedral_atoms"] = (bridge, tuple(termini), tuple(alkene), nitrogen)
        return cls(**data)


def target_from_atoms(atoms, first_ids, second_ids, *, pair_model, shift=(0, 0, 0), scale=1.3,
                      first_molecule=-1, second_molecule=-1, source_frame=-1, timestep=-1, time_ps=float("nan")):
    """UmbrellaTarget of a pair in one frame (ASE Atoms with global_index, and lammps_id when read from a dump).

    first_ids / second_ids are the members' persistent IDs (global_index) in
    the model's role order; shift places the first member (candidate
    convention). Without a lammps_id array, LAMMPS ID = global_index + 1.
    """
    from MartiniFuncs.pairs.assessment import measure_pair
    from MartiniFuncs.pairs.model import get_pair_model, model_sites
    from MartiniFuncs.structure import graph as mfg

    model = get_pair_model(pair_model)
    graph = mfg.build_bond_graph(atoms, scale=scale)
    elements = dict(zip(mfg.atom_ids(atoms), atoms.get_chemical_symbols()))
    first, second = [int(i) for i in first_ids], [int(i) for i in second_ids]
    geometry = measure_pair(atoms, (first, second), shift, model, graph=graph, elements=elements)
    persistent = np.asarray(atoms.arrays["global_index"]).astype(int)
    lammps = (np.asarray(atoms.arrays["lammps_id"]).astype(int) if "lammps_id" in atoms.arrays
              else persistent + 1)
    lammps_of = dict(zip(persistent.tolist(), lammps.tolist()))
    bonds = tuple((lammps_of[int(t)], lammps_of[int(a)]) for t, a in geometry.forming_bonds)
    dihedral_atoms = dihedral = approach = None
    if "ring_dihedral" in model.metric_names:
        first_sites = model_sites(model, graph, elements, first, 0)
        second_sites = model_sites(model, graph, elements, second, 1)
        (termini, _, bridge), (alkene, _, nitrogen) = first_sites[:3], second_sites[:3]
        dihedral_atoms = (lammps_of[int(bridge)], tuple(lammps_of[int(i)] for i in termini),
                          tuple(lammps_of[int(i)] for i in alkene), lammps_of[int(nitrogen)])
        dihedral = float(geometry.ring_dihedral)
        approach = getattr(geometry, "approach_type", None)
    return UmbrellaTarget(model.name, int(first_molecule), int(second_molecule), int(source_frame), int(timestep),
                          float(time_ps), bonds, tuple(float(d) for d in geometry.forming_distances),
                          dihedral_atoms, dihedral, approach)


def collected_frame(candidates, first, second, near, *, within=None):
    """The cached frame closest to near (earlier on ties) where (first, second) is a collected candidate.

    Contact episodes bridge short gaps, so an episode's midpoint need not be
    collected; use this to turn it into a valid cache_targets pick. within,
    if given, is an inclusive (first, last) frame range to search.
    """
    offsets, molecules = np.asarray(candidates["offsets"]), np.asarray(candidates["molecules"])
    frame_of_row = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    frames = frame_of_row[(molecules[:, 0] == first) & (molecules[:, 1] == second)]
    if within is not None:
        frames = frames[(frames >= within[0]) & (frames <= within[1])]
    if not len(frames):
        raise ValueError(f"Molecules ({first}, {second}) are never collected in the requested frames")
    return int(frames[np.lexsort((frames, np.abs(frames - int(near))))[0]])


def cache_targets(cache_dir, picks, *, dump_file=None, data_file=None, frames_dir=None, preloaded=None,
                  scale=None, progress=None):
    """UmbrellaTargets for (first molecule, second molecule, cached frame index) picks from an analysis cache.

    Each pick must be a collected candidate at that cached frame (its periodic
    shift comes from the candidate); frame indices count cached frames, as
    in pairs.lifetimes.contact_episodes. Frames are read from the dump by
    byte offset (workflows.postprocess.cached_frame_offsets), each once.
    frames_dir, if given, receives frame_<timestep>.lammpstrj, the frame's
    exact dump text, recorded as frame_file. dump_file / data_file read
    copies of the source files (workflows.postprocess._export_sources).
    scale defaults to the analysis bond_scale.
    """
    from MartiniFuncs.io.lammps import iter_lammps_frames
    from MartiniFuncs.workflows.postprocess import _export_sources, cached_frame_offsets, load_analysis_cache

    result, manifest = preloaded if preloaded is not None else load_analysis_cache(cache_dir)
    candidates = result.get("pair_candidates")
    if candidates is None:
        raise ValueError("Cache has no pair candidates; rerun the analysis with pairs enabled")
    options = manifest["configuration"]
    scale = options["bond_scale"] if scale is None else scale
    dump, data = _export_sources(result, manifest, dump_file, data_file)
    offsets = cached_frame_offsets(cache_dir, result, dump)
    mapping = options.get("type_symbols")
    reader = dict(units=options["units"], input_datafile=data,
                  type_symbols=None if mapping is None else {int(k): v for k, v in mapping.items()})
    ids = [list(map(int, m)) for m in result["molecule_atom_ids"]]
    cand_offsets, molecules = np.asarray(candidates["offsets"]), np.asarray(candidates["molecules"])
    shifts = np.asarray(candidates["shifts"])
    picks = [(int(a), int(b), int(k)) for a, b, k in picks]
    if frames_dir is not None:
        Path(frames_dir).mkdir(parents=True, exist_ok=True)
    targets = {}
    for k in sorted({k for _, _, k in picks}):
        if not 0 <= k < len(result["frames"]):
            raise ValueError(f"Cached frame {k} is out of range")
        row = result["frames"][k]
        source = int(row["frame"])
        lower, upper = int(offsets[source]), int(offsets[source + 1])
        frame = next(iter_lammps_frames(dump, byte_range=(lower, upper), frame_offset=source, **reader))
        frame_file = None
        if frames_dir is not None:
            frame_file = str((Path(frames_dir) / f"frame_{frame.timestep}.lammpstrj").resolve())
            with open(dump, "rb") as handle:
                handle.seek(lower)
                Path(frame_file).write_bytes(handle.read(upper - lower))
        span = slice(int(cand_offsets[k]), int(cand_offsets[k + 1]))
        for a, b, kk in picks:
            if kk != k:
                continue
            hit = np.flatnonzero((molecules[span, 0] == a) & (molecules[span, 1] == b))
            if not len(hit):
                raise ValueError(f"Molecules ({a}, {b}) are not a collected pair at cached frame {k}")
            target = target_from_atoms(frame.atoms, ids[a], ids[b], pair_model=candidates["model"],
                                       shift=tuple(shifts[span][hit[0]]), scale=scale, first_molecule=a,
                                       second_molecule=b, source_frame=source, timestep=frame.timestep,
                                       time_ps=float(row["time_ps"]))
            targets[(a, b, k)] = UmbrellaTarget(**{**asdict(target), "frame_file": frame_file})
        if progress:
            progress(f"Umbrella targets: cached frame {k} (step {frame.timestep}) done")
    return [targets[p] for p in picks]


# ----------------------------------------------------------------------------- windows and restraints

def kappa_for_spacing(spacing, temperature_K, *, sigma_fraction=0.5):
    """Restraint constant (eV/Angstrom^2) whose thermal spread sqrt(kT/kappa) is sigma_fraction * spacing.

    With sigma_fraction 0.5, neighbouring windows' distributions overlap at one
    standard deviation each, ample for WHAM/MBAR. Steeper free-energy regions
    (near the transition state) may still need a larger kappa or finer spacing.
    """
    if not (spacing > 0 and temperature_K > 0 and sigma_fraction > 0):
        raise ValueError("spacing, temperature_K and sigma_fraction must be positive")
    return KB_EV_PER_K * temperature_K / (sigma_fraction * spacing) ** 2


@dataclass(frozen=True)
class Window:
    """A harmonic restraint 0.5 * sum_d kappa_d (x_d - center_d)^2 (eV).

    cv "mean": xi. cv "pair": (d1, d2). cv "skew": (xi, d1 - d2).
    """
    cv: str
    center: tuple
    kappa: tuple

    def __post_init__(self):
        if self.cv not in CV_KINDS:
            raise ValueError(f"cv must be one of {CV_KINDS}")
        width = 1 if self.cv == "mean" else 2
        if len(self.center) != width or len(self.kappa) != width:
            raise ValueError(f"A {self.cv!r} window needs {width} center and kappa values")
        if not all(k > 0 for k in self.kappa):
            raise ValueError("kappa must be positive")

    def bias(self, values):
        """Bias energy (eV) of samples: (n, 2) rows of (d1, d2) for any cv, or (n,) xi values for "mean"."""
        x = np.asarray(values, dtype=float)
        if x.ndim == 2 and x.shape[1] == 2:
            if self.cv == "mean":
                x = x.mean(axis=1, keepdims=True)
            elif self.cv == "skew":
                x = np.column_stack([x.mean(axis=1), x[:, 0] - x[:, 1]])
        elif self.cv != "mean":
            raise ValueError(f'A "{self.cv}" window needs (n, 2) samples of (d1, d2)')
        x = x.reshape(-1, len(self.center))
        return 0.5 * np.sum(np.asarray(self.kappa) * (x - np.asarray(self.center)) ** 2, axis=1)


def windows_1d(start, stop, spacing, *, temperature_K, kappa=None, sigma_fraction=0.5):
    """Windows on xi from start to stop (Angstrom) every spacing; kappa defaults to kappa_for_spacing."""
    if spacing <= 0:
        raise ValueError("spacing must be positive")
    count = int(np.floor(abs(stop - start) / spacing + 1e-9)) + 1
    centers = start + np.sign(stop - start) * spacing * np.arange(count)
    k = kappa_for_spacing(spacing, temperature_K, sigma_fraction=sigma_fraction) if kappa is None else float(kappa)
    return [Window("mean", (float(c),), (k,)) for c in centers]


def windows_2d(low, high, spacing, *, temperature_K, kappa=None, sigma_fraction=0.5, max_imbalance=None):
    """Square grid of (d1, d2) windows over [low, high]^2 (Angstrom) every spacing.

    max_imbalance, if given, drops windows with |d1 - d2| above it, i.e.
    paths far more asynchronous than chemically plausible.
    """
    if spacing <= 0 or high <= low:
        raise ValueError("Require spacing > 0 and high > low")
    axis = low + spacing * np.arange(int(np.floor((high - low) / spacing + 1e-9)) + 1)
    k = kappa_for_spacing(spacing, temperature_K, sigma_fraction=sigma_fraction) if kappa is None else float(kappa)
    return [Window("pair", (float(a), float(b)), (k, k)) for a in axis for b in axis
            if max_imbalance is None or abs(a - b) <= max_imbalance + 1e-9]


@dataclass(frozen=True)
class Pull:
    """A MOVINGRESTRAINT from start to end (Angstrom) over steps MD steps, on xi ("mean") or (d1, d2) ("pair")."""
    cv: str
    start: tuple
    end: tuple
    steps: int
    kappa: tuple

    def __post_init__(self):
        Window(self.cv, self.start, self.kappa)          # same shape checks
        Window(self.cv, self.end, self.kappa)
        if int(self.steps) < 1:
            raise ValueError("steps must be positive")


def _numbers(values):
    return ",".join(f"{v:.6g}" for v in values)


def plumed_input(target, restraint=None, *, steer_from=None, steer_steps=None, colvar="COLVAR", stride=10,
                 flush=1000):
    """PLUMED input text for a target: the CVs, an optional Window or Pull restraint, and a PRINT line.

    COLVAR columns: time, xi, d1, d2, [phi], and the restraint's bias (and, for
    a pull, its accumulated work). Atom IDs are LAMMPS IDs. stride is in MD steps.

    A Window can start away from its center: with steer_from (the starting
    values of its coordinates) and steer_steps, the restraint moves from there
    to the center during the first steer_steps steps and then stays. Discard
    at least that part before unbiasing.
    """
    (t1, a1), (t2, a2) = target.forming_bonds
    lines = ["# Umbrella sampling of one diene + dienophile pair (MartiniFuncs.sampling.umbrella)",
             f"# pair model {target.pair_model}; molecules {target.first_molecule}, {target.second_molecule}; "
             f"source frame {target.source_frame} (step {target.timestep})",
             "UNITS LENGTH=A ENERGY=eV TIME=ps",
             f"d1: DISTANCE ATOMS={t1},{a1}",
             f"d2: DISTANCE ATOMS={t2},{a2}",
             "xi: COMBINE ARG=d1,d2 COEFFICIENTS=0.5,0.5 PERIODIC=NO"]
    printed = ["xi", "d1", "d2"]
    if getattr(restraint, "cv", None) == "skew":
        lines.append("dl: COMBINE ARG=d1,d2 COEFFICIENTS=1,-1 PERIODIC=NO")
    if target.ring_dihedral_atoms is not None:
        bridge, termini, alkene, nitrogen = target.ring_dihedral_atoms
        lines += [f"termini: CENTER ATOMS={termini[0]},{termini[1]}",
                  f"alkene: CENTER ATOMS={alkene[0]},{alkene[1]}",
                  f"phi: TORSION ATOMS={bridge},termini,alkene,{nitrogen}"]
        printed.append("phi")
    if isinstance(restraint, Window):
        if (steer_from is None) != (steer_steps is None):
            raise ValueError("Give both steer_from and steer_steps, or neither")
        args, center, kappa = _CV_ARGS[restraint.cv], _numbers(restraint.center), _numbers(restraint.kappa)
        if steer_from is None:
            lines.append(f"restraint: RESTRAINT ARG={args} AT={center} KAPPA={kappa}")
        else:
            Window(restraint.cv, tuple(steer_from), restraint.kappa)       # same shape checks
            lines.append(f"restraint: MOVINGRESTRAINT ARG={args} STEP0=0 AT0={_numbers(steer_from)} KAPPA0={kappa} "
                         f"STEP1={int(steer_steps)} AT1={center} KAPPA1={kappa}")
        printed.append("restraint.bias")
    elif isinstance(restraint, Pull):
        args = _CV_ARGS[restraint.cv]
        lines.append(f"pull: MOVINGRESTRAINT ARG={args} "
                     f"STEP0=0 AT0={_numbers(restraint.start)} KAPPA0={_numbers(restraint.kappa)} "
                     f"STEP1={int(restraint.steps)} AT1={_numbers(restraint.end)} KAPPA1={_numbers(restraint.kappa)}")
        printed += ["pull.bias", "pull.work"]
    elif restraint is not None:
        raise ValueError("restraint must be a Window, a Pull or None")
    lines += [f"PRINT ARG={','.join(printed)} STRIDE={int(stride)} FILE={colvar}",
              f"FLUSH STRIDE={int(flush)}"]
    return "\n".join(lines) + "\n"


def assign_window_starts(colvar, windows, snapshot_steps, *, timestep_ps):
    """For each window, the pull snapshot (MD step) whose CV values are closest to the window center.

    colvar is the pull run's COLVAR (reweighting.read_colvar); snapshot_steps
    are the steps at which data files were written. Each snapshot's CVs are
    the COLVAR row nearest in time. Returns one dict per window: window index,
    step, the snapshot's CV values and their distance from the center.
    """
    time = np.asarray(colvar["time"], dtype=float)
    steps = np.asarray(sorted(int(s) for s in snapshot_steps))
    rows = np.abs(time[None, :] - (steps * timestep_ps)[:, None]).argmin(axis=1)
    assigned = []
    for index, window in enumerate(windows):
        d1, d2 = (np.asarray(colvar[n], dtype=float)[rows] for n in ("d1", "d2"))
        values = {"mean": ((d1 + d2) / 2,), "pair": (d1, d2), "skew": ((d1 + d2) / 2, d1 - d2)}[window.cv]
        values = np.column_stack(values)
        distance = np.linalg.norm(values - np.asarray(window.center), axis=1)
        best = int(distance.argmin())
        assigned.append({"window": index, "step": int(steps[best]), "values": values[best].tolist(),
                         "distance_from_center": float(distance[best])})
    return assigned


# ----------------------------------------------------------------------------- LAMMPS inputs

_HEADER = """# {title}
# Generated by MartiniFuncs.sampling.umbrella. fairchem-lammps driver: no pair_style here;
# model, charge and spin (spin: 1, closed shell) come from the driver configuration.

# ---- Settings ---------------------------------------------------------------
variable        my_temp        equal {temperature_K}        # K
variable        my_pressure    equal {pressure_bar}        # bar
variable        t_damp         equal {t_damp}          # thermostat damping, ps
variable        p_damp         equal {p_damp}          # barostat damping, ps
variable        dt_ps          equal {dt_ps}        # timestep, ps
variable        thermo_every   equal {thermo_every}
# ----------------------------------------------------------------------------
"""

_DYNAMICS = """
neighbor        2.0 bin
neigh_modify    every 10 delay 0 check yes
comm_modify     cutoff 6.0
timestep        ${{dt_ps}}
# PLUMED's MOVINGRESTRAINT/COLVAR count steps from here
reset_timestep  0

# LAMMPS requires fix plumed before any fix that computes pressure, such as fix npt
fix             umbrella all plumed plumedfile {plumed_file} outfile {plumed_log}
fix             integrate_npt all npt temp ${{my_temp}} ${{my_temp}} ${{t_damp}} &
                                      iso ${{my_pressure}} ${{my_pressure}} ${{p_damp}}

thermo_style    custom step time temp pe ke etotal press vol density
thermo_modify   norm no
thermo          ${{thermo_every}}
timer           full
"""


def _settings(temperature_K, pressure_bar, t_damp, p_damp, dt_ps, thermo_every):
    return dict(temperature_K=float(temperature_K), pressure_bar=float(pressure_bar), t_damp=float(t_damp),
                p_damp=float(p_damp), dt_ps=float(dt_ps), thermo_every=int(thermo_every))


def lammps_pull_input(target, *, steps, write_every, temperature_K, pressure_bar, restart_file=None,
                      data_file=None, atom_style="atomic", dump_every=None, elements=("C", "H", "N", "O"),
                      plumed_file="plumed_pull.dat", snapshot_dir="snapshots", t_damp=0.1, p_damp=1.0,
                      dt_ps=0.0005, thermo_every=1000):
    """LAMMPS input for the pulling run: the target's frame, then NPT + PLUMED pull.

    Give exactly one start. data_file: a write_data file of the target's own
    frame (positions, velocities, masses, box). restart_file: supplies units,
    atom style, types, masses and the box, while the frame itself (positions,
    image flags, velocities, box) comes from target.frame_file with read_dump.
    A data file is written at step 0 and every write_every steps, as
    snapshot_dir/pull_<step>.data. dump_every, if given, also writes
    pull.lammpstrj (positions, for relabeling with another model); elements
    names the atom types in order.
    """
    if (restart_file is None) == (data_file is None):
        raise ValueError("Give exactly one of restart_file and data_file")
    if restart_file is not None and target.frame_file is None:
        raise ValueError("target.frame_file is not set; make targets with cache_targets(frames_dir=...)")
    steps, write_every = int(steps), int(write_every)
    if steps < 1 or write_every < 1:
        raise ValueError("steps and write_every must be positive")
    text = _HEADER.format(title="Umbrella sampling: pulling run (writes window starting structures)",
                          **_settings(temperature_K, pressure_bar, t_damp, p_damp, dt_ps, thermo_every))
    text += f"""variable        pull_steps     equal {steps}
variable        write_every    equal {write_every}
variable        snapshot_dir   string {snapshot_dir}
variable        snap_step      equal step
"""
    if data_file is not None:
        text += f"""
units           metal
atom_style      {atom_style}
boundary        p p p
# This target's frame: positions, velocities, masses and box
read_data       {data_file}
"""
    else:
        text += f"""
read_restart    {restart_file}
# This target's frame: positions, image flags, velocities and box from the dump
read_dump       {target.frame_file} {target.timestep} x y z vx vy vz ix iy iz box yes replace yes
"""
    text += _DYNAMICS.format(plumed_file=plumed_file, plumed_log="plumed_pull.log")
    if dump_every is not None:
        if int(dump_every) < 1:
            raise ValueError("dump_every must be positive")
        text += f"""
dump            frames all custom {int(dump_every)} pull.lammpstrj id type element x y z
dump_modify     frames element {' '.join(elements)} sort id
"""
    text += """
shell           mkdir ${snapshot_dir}
write_data      ${snapshot_dir}/pull_0.data
# MUST remain the final top-level command for fairchem-lammps
run             ${pull_steps} every ${write_every} "write_data ${snapshot_dir}/pull_${snap_step}.data"
"""
    return text


def lammps_window_input(*, data_file, steps, temperature_K, pressure_bar, plumed_file="plumed.dat",
                        atom_style="atomic", t_damp=0.1, p_damp=1.0, dt_ps=0.0005, thermo_every=1000,
                        dump_every=None, elements=("C", "H", "N", "O"), final_data=None):
    """LAMMPS input for one window: read_data the assigned pull snapshot, NPT with the window's PLUMED restraint.

    dump_every, if given, writes window.lammpstrj (positions; elements names the
    atom types in order). final_data, if given, is written after the last step:
    a completed window, and the start of a longer one.
    """
    if int(steps) < 1:
        raise ValueError("steps must be positive")
    text = _HEADER.format(title="Umbrella sampling: one window",
                          **_settings(temperature_K, pressure_bar, t_damp, p_damp, dt_ps, thermo_every))
    text += f"""variable        window_steps   equal {int(steps)}

units           metal
atom_style      {atom_style}
boundary        p p p
# Velocities, masses and the (triclinic) box come from the snapshot
read_data       {data_file}
"""
    text += _DYNAMICS.format(plumed_file=plumed_file, plumed_log="plumed.log")
    if dump_every is not None:
        if int(dump_every) < 1:
            raise ValueError("dump_every must be positive")
        text += f"""
dump            frames all custom {int(dump_every)} window.lammpstrj id type element x y z
dump_modify     frames element {' '.join(elements)} sort id
"""
    end = "" if final_data is None else f' every ${{window_steps}} "write_data {final_data}"'
    text += f"""
# MUST remain the final top-level command for fairchem-lammps
run             ${{window_steps}}{end}
"""
    return text


def write_window_inputs(target, windows, assignments, snapshot_dir, output_dir, *, steps, temperature_K,
                        pressure_bar, stride=10, **lammps_options):
    """One directory per window (window_000, ...) with plumed.dat and in.window; windows.json summarizes them.

    assignments come from assign_window_starts; snapshot_dir holds the pull's
    pull_<step>.data files (referenced by absolute path, not copied).
    """
    output_dir, snapshot_dir = Path(output_dir), Path(snapshot_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for window, start in zip(windows, assignments):
        directory = output_dir / f"window_{start['window']:03d}"
        directory.mkdir(exist_ok=True)
        data_file = snapshot_dir / f"pull_{start['step']}.data"
        (directory / "plumed.dat").write_text(plumed_input(target, window, stride=stride), encoding="utf-8")
        (directory / "in.window").write_text(
            lammps_window_input(data_file=data_file.as_posix(), steps=steps, temperature_K=temperature_K,
                                pressure_bar=pressure_bar, **lammps_options), encoding="utf-8")
        summary.append({**asdict(window), **start, "directory": directory.name, "data_file": data_file.as_posix()})
    (output_dir / "windows.json").write_text(json.dumps({"target": asdict(target), "windows": summary}, indent=2),
                                             encoding="utf-8")
    return summary


def read_windows(path):
    """(UmbrellaTarget, [Window], [summary dict]) from a windows.json written by write_window_inputs."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    windows = [Window(w["cv"], tuple(w["center"]), tuple(w["kappa"])) for w in data["windows"]]
    return UmbrellaTarget.from_dict(data["target"]), windows, data["windows"]
