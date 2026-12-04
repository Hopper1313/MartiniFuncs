"""Re-derive a strained slab's in-plane stiffness (Q2D) and holding load with tight relaxations.

strained_slab_properties.py relaxed each strained slab and its +/- delta stiffness steps to the same
fmax (0.005 eV/A). The loads that actually hold each strain came out 0.5-0.8x of what that Q2D
predicts, which points at the short stiffness relaxations leaving the soft molecular rotations
partly unrelaxed. This reads each saved relaxed state (<out>_structures/<name>_relaxed.extxyz next
to the strained_*.json), relaxes it again to --fmax (default 5e-4, as the bulk elastic constants),
and repeats the +/- delta steps at that fmax. Written per state:

  N_N_m       in-plane force per length N = sigma V / A (xx, yy, xy; N/m, positive = tension)
  dN_N_m      holding load N(eps) - N(0) against the tightly relaxed unstrained slab
  Q2D_N_m     stiffness from +/- delta, column j = (N+ - N-) / (2 delta), engineering shear
  energy      relaxed energy (eV) and the strain energy against "none" (mJ/m^2)
  loose_*     the stored loose-relaxation stress and energy, for comparison

    python examples/slab_stiffness_tight.py mleica_uma_tight strained_100t2_rec.json \
        --model uma_data/uma-s-1p2p1.pt --ncpus 24
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from ase.io import read, write

from MartiniFuncs.crystals import crystal_calculator
from MartiniFuncs.crystals.bulk import relax_positions
from MartiniFuncs.crystals.interfaces import _apply_inplane
from MartiniFuncs.crystals.surfaces import EV_A2_TO_J_M2


def inplane_load(atoms):
    """(N_xx, N_yy, N_xy) in N/m from the attached calculator's stress."""
    s = atoms.get_stress(voigt=True)
    area = np.linalg.norm(np.cross(atoms.cell[0], atoms.cell[1]))
    return np.array([s[0], s[1], s[5]]) * atoms.get_volume() / area * EV_A2_TO_J_M2


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("states_json", help="a strained_slab_properties.py output inside run_dir")
    ap.add_argument("--states", nargs="*", default=None, help="state names to redo (default: all)")
    ap.add_argument("--fmax", type=float, default=5e-4)
    ap.add_argument("--delta", type=float, default=0.005)
    ap.add_argument("--start", choices=("rigid", "affine"), default="rigid",
                    help="how each +/- delta step is applied before relaxing (rigid molecules is closer to relaxed)")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--out", default=None, help="default: <states_json stem>_tight.json")
    ap.add_argument("--model", default=None)
    ap.add_argument("--task", default="omc")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--ncpus", type=int, default=None)
    args = ap.parse_args(argv)

    run = Path(args.run_dir)
    src = json.loads((run / args.states_json).read_text())
    sdir = run / (Path(args.states_json).stem + "_structures")
    out_path = run / (args.out or Path(args.states_json).stem + "_tight.json")
    done = json.loads(out_path.read_text()) if out_path.exists() else {"states": {}}
    done.update(source=args.states_json, face=src["face"], termination=src["termination"], area=src["area"],
                thickness=src["thickness"], n_molecules=src["n_molecules"], settings=vars(args))
    calc = crystal_calculator("uma", model=args.model, task=args.task, device=args.device, ncpus=args.ncpus)
    names = [n for n in src["states"] if args.states is None or n in args.states]
    names = ["none"] + [n for n in names if n != "none"]          # the reference goes first
    area0 = src["area"]
    t_start = time.time()
    log = lambda msg: print(f"[{time.time() - t_start:7.0f} s] {msg}", flush=True)
    log(f"{src['face']} T{src['termination']}: states {names}, fmax {args.fmax}, delta {args.delta}, {args.start} start")

    def relaxed(atoms, what):
        a = atoms.copy()
        log(f"{what}: relaxing to fmax {args.fmax}")
        e, conv, n = relax_positions(a, calc, fmax=args.fmax, steps=args.steps, logfile="-")   # every BFGS step printed
        a.calc = calc
        log(f"{what}: {n} steps, converged {conv}, E = {e:.6f} eV")
        return a, e, bool(conv), n

    for name in names:
        if name in done["states"]:
            log(f"{name}: already done")
            continue
        t0 = time.time()
        loose = read(sdir / f"{name}_relaxed.extxyz")
        row = {"eps": src["states"][name]["eps"], "loose_energy": float(loose.get_potential_energy())}
        row["loose_N_N_m"] = (np.array([*loose.get_stress(voigt=True)[[0, 1, 5]]]) * loose.get_volume()
                              / np.linalg.norm(np.cross(loose.cell[0], loose.cell[1])) * EV_A2_TO_J_M2).tolist()
        base, e, conv, n = relaxed(loose, f"{name} base")
        write(sdir / f"{name}_tight.extxyz", base)
        N = inplane_load(base)
        row.update(energy=e, converged=conv, steps=n, N_N_m=N.tolist())
        log(f"{name}: N = {np.round(N, 4).tolist()} N/m (loose {np.round(row['loose_N_N_m'], 4).tolist()}), "
            f"E - E_loose = {1000 * (e - row['loose_energy']):.3f} meV")
        Q = np.zeros((3, 3))
        steps_q, conv_q = [], []
        for j, (ex, ey, g) in enumerate(((1, 0, 0), (0, 1, 0), (0, 0, 1))):
            loads = []
            for sign in (1, -1):
                d = sign * args.delta
                eps = [[d * ex, d * g / 2], [d * g / 2, d * ey]]
                a = _apply_inplane(base, np.eye(2) + np.asarray(eps), args.start == "rigid")
                a, _, c, k = relaxed(a, f"{name} stiffness {'xx yy xy'.split()[j]} {d:+g}")
                loads.append(inplane_load(a))
                steps_q.append(k)
                conv_q.append(c)
            Q[:, j] = (loads[0] - loads[1]) / (2 * args.delta)
        row.update(Q2D_N_m=Q.tolist(), Q_GPa=(Q / src["thickness"] * 10).tolist(), stiffness_steps=steps_q,
                   stiffness_converged=all(conv_q), seconds=time.time() - t0)
        if name != "none":
            ref = done["states"]["none"]
            row["dN_N_m"] = (N - np.array(ref["N_N_m"])).tolist()
            row["strain_energy_mJ_m2"] = (e - ref["energy"]) / area0 * EV_A2_TO_J_M2 * 1000
        done["states"][name] = row
        out_path.write_text(json.dumps(done, indent=1))
        log(f"{name}: Q2D diag {np.round(np.diag(Q), 2).tolist()} N/m (loose {np.round(np.diag(src['states'][name]['Q2D_N_m']), 2).tolist()})"
            + (f", holding load {np.round(row['dN_N_m'], 3).tolist()} N/m" if name != "none" else "") + f"  [{row['seconds']:.0f} s]")
    print("TASK_SUCCESS", flush=True)


if __name__ == "__main__":
    main()
