"""How the lattice-matching strain changes a slab: strain energy, in-plane stiffness, removal energies.

An interface strains each slab homogeneously in plane by its stretch tensor (build_interface's
info["strain_a"] / info["strain_b"], in that slab's own frame). The same strain applied to a single
slab of the face gives the same per-molecule effects at a fraction of the cost. For each strain state
(name exx eyy exy, plus the unstrained reference "none") this writes:

  energy     strain energy per area and per molecule against the unstrained slab: relaxed (all atoms
             free), rigid molecules unrelaxed (only molecular centres follow the strain), and affine
             unrelaxed (every bond stretched with the cell, what rigid_molecules=False would give)
  stiffness  2D in-plane stiffness Q2D (N/m, xx yy xy, engineering shear) from +/- delta strains
             applied on top of the state (positions relaxed), and Q2D / thickness in GPa
  removal    per-site removal energies (site_removal_energies) of a slab at least --min-lengths wide,
             strained the same way (only for states named in --removal, default all)

    python examples/strained_slab_properties.py antcen_uma --face 110 --termination 0 \
        --strain shared -0.00239 -0.00509 -0.00155 --strain full -0.00478 -0.01016 -0.00309 \
        --biaxial 0.02 -0.02 --out strained_110.json --model uma_data/uma-s-1p2p1.pt --ncpus 24
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from ase import units
from ase.io import read, write

from MartiniFuncs.crystals import build_slab, crystal_calculator, crystal_from_atoms, terminations
from MartiniFuncs.crystals.bulk import relax_positions
from MartiniFuncs.crystals.interfaces import _apply_inplane
from MartiniFuncs.crystals.surfaces import EV_A2_TO_J_M2, KJ_MOL_PER_EV, site_removal_energies
from MartiniFuncs.crystals.workflow import _parse_face


def strained(atoms, eps, rigid=True):
    return _apply_inplane(atoms, np.eye(2) + np.asarray(eps, float), rigid)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--face", required=True)
    ap.add_argument("--termination", type=int, default=0)
    ap.add_argument("--strain", nargs=4, action="append", default=[], metavar=("NAME", "EXX", "EYY", "EXY"))
    ap.add_argument("--biaxial", type=float, nargs="*", default=[], help="equal biaxial strains, e.g. 0.02 -0.02")
    ap.add_argument("--removal", nargs="*", default=None, help="states to compute removal energies for (default: all)")
    ap.add_argument("--min-thickness", type=float, default=20.0)
    ap.add_argument("--min-layers", type=int, default=3)
    ap.add_argument("--min-lengths", type=float, default=15.0)
    ap.add_argument("--vacuum", type=float, default=15.0)
    ap.add_argument("--delta", type=float, default=0.005, help="strain step for the in-plane stiffness")
    ap.add_argument("--fmax", type=float, default=0.01)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--removal-fmax", type=float, default=0.02, help="fmax of the removal (pull-off) relaxations")
    ap.add_argument("--removal-steps", type=int, default=600)
    ap.add_argument("--no-stiffness", action="store_true", help="skip the +/- delta Q2D relaxations")
    ap.add_argument("--out", default="strained_slab.json")
    ap.add_argument("--model", default=None)
    ap.add_argument("--task", default="omc")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--ncpus", type=int, default=None)
    args = ap.parse_args(argv)

    run = Path(args.run_dir)
    previous = json.loads((run / "results.json").read_text())
    crystal = crystal_from_atoms(read(run / "bulk_relaxed.extxyz"))
    latt = previous["lattice_energy"]["lattice_energy_eV"]
    calc = crystal_calculator("uma", model=args.model, task=args.task, device=args.device, ncpus=args.ncpus)
    hkl = _parse_face(args.face)
    term = terminations(crystal, hkl)[args.termination]
    probe = build_slab(crystal, hkl, min_thickness=args.min_thickness, termination=term)
    layers = max(args.min_layers, probe.layers)
    slab = build_slab(crystal, hkl, layers=layers, termination=term, vacuum=args.vacuum)
    nmol, area0 = slab.n_molecules, slab.area
    states = [("none", [[0, 0], [0, 0]])]
    states += [(n, [[float(a), float(c)], [float(c), float(b)]]) for n, a, b, c in args.strain]
    states += [(f"biaxial_{100 * e:+g}%", [[e, 0.0], [0.0, e]]) for e in args.biaxial]
    out_path = run / args.out
    done = json.loads(out_path.read_text()) if out_path.exists() else {"states": {}}
    done.update(face=list(hkl), termination=args.termination, layers=layers, thickness=slab.thickness,
                n_molecules=nmol, area=area0, n_atoms=len(slab.atoms), lattice_energy_eV=latt, settings=vars(args))
    sdir = out_path.with_name(out_path.stem + "_structures")
    sdir.mkdir(exist_ok=True)

    def single(atoms):
        a = atoms.copy()
        a.calc = calc
        return float(a.get_potential_energy())

    def relaxed(atoms):
        a = atoms.copy()
        e, conv, n = relax_positions(a, calc, fmax=args.fmax, steps=args.steps, logfile="-")   # every optimizer step printed
        a.calc = calc
        return a, e, bool(conv), n

    def stiffness(base):
        """Q2D (eV/A^2 -> N/m) at the state of `base` (already relaxed), from +/- delta."""
        Q = np.zeros((3, 3))
        for j, (ex, ey, g) in enumerate(((1, 0, 0), (0, 1, 0), (0, 0, 1))):
            sig = []
            for sign in (1, -1):
                d = sign * args.delta
                eps = [[d * ex, d * g / 2], [d * g / 2, d * ey]]
                a = _apply_inplane(base, np.eye(2) + np.asarray(eps), False)    # small affine step, then relax
                a, _, n_s, _ = relaxed(a)
                log(f"  stiffness strain {'xx yy xy'.split()[j]} {d:+g}: relaxed")
                s = a.get_stress(voigt=True) * a.get_volume() / np.linalg.norm(np.cross(a.cell[0], a.cell[1]))
                sig.append(np.array([s[0], s[1], s[5]]))
            Q[:, j] = (sig[0] - sig[1]) / (2 * args.delta)
        return Q * EV_A2_TO_J_M2           # eV/A^2 -> J/m^2 = N/m

    t_start = time.time()
    log = lambda msg: print(f"[{time.time() - t_start:7.0f} s] {msg}", flush=True)
    todo = [n for n, _ in states if n not in done["states"]]
    log(f"{hkl} T{args.termination}: {len(slab.atoms)}-atom slab ({layers} layers); states to run: {todo}; "
        f"removal for {args.removal if args.removal is not None else 'all'}")
    ref = done["states"].get("none")
    e0u = single(slab.atoms)
    for name, eps in states:
        if name in done["states"]:
            continue
        t0 = time.time()
        row = {"eps": eps, "principal": np.linalg.eigvalsh(np.asarray(eps)).tolist()}
        rigid = strained(slab.atoms, eps, True)
        affine = strained(slab.atoms, eps, False)
        log(f"{name}: relaxing the strained slab")
        a_rel, e_rel, conv, n = relaxed(rigid)
        write(sdir / f"{name}_relaxed.extxyz", a_rel)
        log(f"{name}: relaxed in {n} steps (converged {conv}), E = {e_rel:.5f} eV")
        row.update(relaxed_energy=e_rel, converged=conv, steps=n, rigid_energy=single(rigid), affine_energy=single(affine))
        if name != "none":
            ref = done["states"]["none"]
            per = lambda de: {"meV_per_molecule": 1000 * de / nmol, "kJ_mol": de / nmol * KJ_MOL_PER_EV,
                              "mJ_m2": de / area0 * EV_A2_TO_J_M2 * 1000}
            row["strain_energy"] = {"relaxed": per(e_rel - ref["relaxed_energy"]), "rigid": per(row["rigid_energy"] - e0u),
                                    "affine": per(row["affine_energy"] - e0u)}
        Q = None
        if not args.no_stiffness:
            log(f"{name}: in-plane stiffness (6 relaxations)")
            Q = stiffness(a_rel)
            log(f"{name}: Q2D diag {np.round(np.diag(Q), 2).tolist()} N/m")
            row["Q2D_N_m"] = Q.tolist()
            row["Q_GPa"] = (Q / (slab.thickness * 1e-10) / 1e9).tolist()
        if args.removal is None or name in args.removal:
            big = build_slab(crystal, hkl, layers=layers, termination=term, vacuum=args.vacuum, min_lengths=args.min_lengths)
            big.atoms = strained(big.atoms, eps, True)
            log(f"{name}: removal energies on a {len(big.atoms)}-atom slab (slab + one vacancy relaxation per site)")
            res = site_removal_energies(big, calc, previous["gas"], side="top", relax=True, n_fixed_layers=1,
                                        fmax=args.removal_fmax, steps=args.removal_steps, lattice_energy=latt, log=log,
                                        logfile="-")   # every optimizer step printed
            row["removal"] = [{k: r.get(k) for k in ("site", "molecule", "multiplicity", "vertical_kJ_mol", "vertical_relaxed_kJ_mol",
                                                     "adiabatic_kJ_mol", "adiabatic_over_lattice", "converged",
                                                     "steps_slab", "steps_vacancy")} for r in res["sites"]]
            row["removal_fmax"] = args.removal_fmax
            row["removal_n_atoms"] = len(big.atoms)
            write(sdir / f"{name}_removal_intact.extxyz", res["slab_atoms"])
        row["seconds"] = time.time() - t0
        done["states"][name] = row
        out_path.write_text(json.dumps(done, indent=1, default=str))
        se = row.get("strain_energy", {}).get("relaxed", {})
        print(f"{hkl} T{args.termination} {name:14s} principal {np.round(row['principal'], 4).tolist()}  "
              f"E_strain {se.get('kJ_mol', 0):.3f} kJ/mol ({se.get('mJ_m2', 0):.2f} mJ/m^2)  "
              f"Q2D diag {np.round(np.diag(Q), 1).tolist() if Q is not None else '-'} N/m  removal "
              f"{[round(r['adiabatic_kJ_mol'], 1) for r in row.get('removal', [])]}  [{row['seconds']:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
