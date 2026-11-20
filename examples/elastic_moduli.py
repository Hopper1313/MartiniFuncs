"""Elastic tensor, engineering moduli and an equation of state of a relaxed molecular crystal.

From a finished crystal workflow run (bulk_relaxed.extxyz). Writes elastic.json in the run directory:
C (GPa, Voigt xx yy zz yz xz xy, engineering shear, in the crystal's Cartesian frame) as a least-
squares slope over several strain steps, the matrix per step (linearity), the raw unsymmetrized
matrix (asymmetry), every stress-strain point, Voigt/Reuss/Hill moduli, directional Young's moduli
along the cell axes and face normals, the in-plane stiffness Q and biaxial modulus of each face,
and a Birch-Murnaghan equation of state.

    python examples/elastic_moduli.py antcen_uma --faces 001 110 20-1 --model uma_data/uma-s-1p2p1.pt --ncpus 24
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from ase.io import read

from MartiniFuncs.crystals import build_slab, crystal_calculator, crystal_from_atoms, terminations
from MartiniFuncs.crystals import mechanics
from MartiniFuncs.crystals.bulk import elastic_constants, equation_of_state
from MartiniFuncs.crystals.workflow import _parse_face


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--faces", nargs="*", default=[])
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.0025, 0.005, 0.01])
    ap.add_argument("--fmax", type=float, default=0.002)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--no-eos", action="store_true")
    ap.add_argument("--out", default="elastic.json")
    ap.add_argument("--model", default=None)
    ap.add_argument("--task", default="omc")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--ncpus", type=int, default=None)
    args = ap.parse_args(argv)
    run = Path(args.run_dir)
    crystal = crystal_from_atoms(read(run / "bulk_relaxed.extxyz"))
    calc = crystal_calculator("uma", model=args.model, task=args.task, device=args.device, ncpus=args.ncpus)

    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:7.0f} s] {msg}", flush=True)
    log(f"{run}: {len(crystal.atoms)} atoms; elastic tensor from {12 * len(args.deltas)} relaxed strained cells "
        f"(steps {args.deltas}), then {len(args.faces)} faces{'' if args.no_eos else ' and a 7-point equation of state'}")
    el = elastic_constants(crystal, calc, deltas=args.deltas, fmax=args.fmax, steps=args.steps, log=log)
    C = np.array(el["C_GPa"])
    print("C (GPa):\n", np.round(C, 2), "\nasymmetry", round(el["asymmetry"], 4), "eigenvalues", np.round(el["eigenvalues_GPa"], 2), flush=True)
    for d, Cd in el["C_by_delta"].items():
        print(f"  delta {d}: diag {np.round(np.diag(Cd), 2).tolist()}", flush=True)
    cell = crystal.atoms.cell.array
    recip = np.linalg.inv(cell).T
    el["directional"] = {
        "cell_axes": {ax: {"E_GPa": mechanics.directional_youngs(C, cell[i]),
                           "beta_per_GPa": mechanics.linear_compressibility(C, cell[i])} for i, ax in enumerate("abc")}}
    faces = {}
    for f in args.faces:
        hkl = _parse_face(f)
        n = np.asarray(hkl, float) @ recip
        slab = build_slab(crystal, hkl, layers=1, termination=terminations(crystal, hkl)[0])
        Q = mechanics.inplane_stiffness(mechanics.rotate_stiffness(C, mechanics.slab_rotation(crystal, slab)))
        faces[",".join(map(str, hkl))] = {"E_normal_GPa": mechanics.directional_youngs(C, n),
                                          "Q_GPa": Q.tolist(), "biaxial_modulus_GPa": mechanics.biaxial_modulus(Q),
                                          "E_inplane_x_GPa": float(Q[0, 0] - Q[0, 1] ** 2 / Q[1, 1]),
                                          "E_inplane_y_GPa": float(Q[1, 1] - Q[0, 1] ** 2 / Q[0, 0])}
        print(f"  {hkl}: E_normal {faces[','.join(map(str, hkl))]['E_normal_GPa']:.2f} GPa, biaxial M "
              f"{faces[','.join(map(str, hkl))]['biaxial_modulus_GPa']:.2f} GPa", flush=True)
    el["faces"] = faces
    el["density_g_cm3"] = float(crystal.atoms.get_masses().sum() / crystal.atoms.get_volume() * 1.66053906660)
    el["volume_per_molecule_A3"] = float(crystal.atoms.get_volume() / crystal.n_molecules)
    if not args.no_eos:
        el["eos"] = equation_of_state(crystal, calc, log=log)
        log(f"B0 (equation of state) = {el['eos']['B0_GPa']:.2f} GPa")
    print({k: round(v, 3) for k, v in el.items() if isinstance(v, float)}, flush=True)
    (run / args.out).write_text(json.dumps(el, indent=1, default=str))


if __name__ == "__main__":
    main()
