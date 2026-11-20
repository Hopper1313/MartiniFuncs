"""Diagnose an elastic tensor: is the stress right, are the relaxations complete, is the result linear?

For a relaxed bulk crystal (RUN_DIR/bulk_relaxed.extxyz) and one calculator, every step logged:

  A  stress vs energy: at the reference cell, each Voigt stress component against a central finite
     difference of the clamped energy, dE/de / V (they must agree if the stress is the energy's derivative)
  B  clamped-ion C (atoms move affinely with the cell, no relaxation): an upper bound
  C  relaxed-ion C with two starting points for each strained relaxation, affine (every atom follows the
     cell) and rigid-molecule (only centres of mass follow; molecules keep their shape and orientation),
     relaxed tightly; logs steps, energy drop, largest atom displacement and largest molecular rotation.
     If the two disagree, the relaxations stop in different local minima
  D  relaxed-ion C_ii from the energy curvature, (E(+d) + E(-d) - 2 E0) / (V d^2), for the three normal
     strains: independent of the stress
  E  a fine equation of state around the reference (+/- 2 % in 0.5 % steps, rigid-molecule scaling, tight
     relaxation): the local bulk modulus, to compare with the Reuss bulk modulus from C

With --relax-bulk the crystal is first relaxed with this calculator (needed for any calculator other than
the one that produced RUN_DIR). Writes RUN_DIR/<out>.

    python examples/elastic_diagnostics.py antcen_uma_tight --calculator uma --model uma-s-1p2p1.pt --ncpus 24
    python examples/elastic_diagnostics.py antcen_uma_tight --calculator mace --model MACE-OFF23_medium.model --relax-bulk
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
from ase import units
from ase.io import read, write

from MartiniFuncs.crystals import crystal_calculator, crystal_from_atoms
from MartiniFuncs.crystals.bulk import VOIGT, relax_bulk, relax_positions, scale_rigid
from MartiniFuncs.crystals.mechanics import moduli


def strain_matrix(j, d):
    eps = np.zeros((3, 3))
    a, b = VOIGT[j]
    if a == b:
        eps[a, a] = d
    else:
        eps[a, b] = eps[b, a] = d / 2
    return eps


def rigid_strained(crystal, eps):
    """Molecular centres of mass follow the strain; each molecule is translated, not deformed."""
    atoms = crystal.atoms.copy()
    F = np.eye(3) + eps
    mol, masses = atoms.arrays["mol_id"], atoms.get_masses()
    for m in np.unique(mol):
        idx = mol == m
        com = masses[idx] @ atoms.positions[idx] / masses[idx].sum()
        atoms.positions[idx] += com @ F - com
    atoms.set_cell(atoms.cell.array @ F, scale_atoms=False)
    return atoms


def affine_strained(crystal, eps):
    atoms = crystal.atoms.copy()
    atoms.set_cell(atoms.cell.array @ (np.eye(3) + eps), scale_atoms=True)
    return atoms


def max_rotation_deg(a0, a1):
    """Largest rotation of any molecule between two structures (Kabsch, degrees)."""
    mol = a0.arrays["mol_id"]
    worst = 0.0
    for m in np.unique(mol):
        idx = mol == m
        p, q = a0.positions[idx] - a0.positions[idx].mean(0), a1.positions[idx] - a1.positions[idx].mean(0)
        u, _, vt = np.linalg.svd(p.T @ q)
        r = u @ vt
        worst = max(worst, np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))))
    return float(worst)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--calculator", default="uma")
    ap.add_argument("--model", default=None)
    ap.add_argument("--task", default="omc")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--ncpus", type=int, default=None)
    ap.add_argument("--relax-bulk", action="store_true")
    ap.add_argument("--delta", type=float, default=0.005)
    ap.add_argument("--fmax", type=float, default=5e-4)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--starts", default="rigid,affine", help="relaxation starting points for C and D (comma-separated)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore", message="logm result may be inaccurate")
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:7.0f} s] {msg}", flush=True)
    if args.ncpus:
        import torch
        torch.set_num_threads(args.ncpus)
    run = Path(args.run_dir)
    tag = args.calculator if args.model is None else f"{args.calculator}_{Path(args.model).stem}"
    out_path = run / (args.out or f"elastic_diagnostics_{tag}.json")
    crystal = crystal_from_atoms(read(run / "bulk_relaxed.extxyz"))
    calc = crystal_calculator(args.calculator, model=args.model, task=args.task, device=args.device,
                              **({"ncpus": args.ncpus} if args.calculator == "uma" else {}))
    res = {"run_dir": str(run), "calculator": tag, "settings": vars(args)}
    save = lambda: out_path.write_text(json.dumps(res, indent=1, default=str))
    log(f"{run} with {tag}: {len(crystal.atoms)} atoms, delta {args.delta}, relaxation fmax {args.fmax}")
    if args.relax_bulk:
        log("relaxing the bulk with this calculator (cell + positions, stress < 0.002 GPa); every step below")
        crystal, info = relax_bulk(crystal, calc, fmax=0.005, steps=args.steps, stress_tol_GPa=0.002, logfile="-")
        res["bulk"] = {k: info[k] for k in ("converged", "steps", "max_stress_GPa", "volume_change_pct", "cell_length_change_pct",
                                            "energy_per_molecule")}
        write(out_path.with_suffix(".bulk.extxyz"), crystal.atoms)
        log(f"bulk relaxed: {res['bulk']}")
        save()
    V = crystal.atoms.get_volume()
    ref = crystal.atoms.copy()
    ref.calc = calc
    e0, s0 = float(ref.get_potential_energy()), ref.get_stress(voigt=True) / units.GPa
    log(f"reference: E = {e0:.6f} eV, stress (GPa) {np.round(s0, 4).tolist()}")

    # A: stress vs energy derivative (clamped)
    h, rows = 1e-3, []
    for j in range(6):
        ep = affine_strained(crystal, strain_matrix(j, h))
        em = affine_strained(crystal, strain_matrix(j, -h))
        ep.calc = em.calc = calc
        dEde = (ep.get_potential_energy() - em.get_potential_energy()) / (2 * h) / V / units.GPa
        rows.append({"component": j + 1, "stress_GPa": float(s0[j]), "dE_de_over_V_GPa": float(dEde)})
        log(f"A Voigt {j + 1}: stress {s0[j]:+.5f} GPa, dE/de / V {dEde:+.5f} GPa")
    res["A_stress_vs_energy"] = rows
    save()

    # B: clamped-ion C
    def stress_of(atoms):
        atoms.calc = calc
        return atoms.get_stress(voigt=True) / units.GPa
    Cb = np.zeros((6, 6))
    for j in range(6):
        sp = stress_of(affine_strained(crystal, strain_matrix(j, args.delta)))
        sm = stress_of(affine_strained(crystal, strain_matrix(j, -args.delta)))
        Cb[:, j] = (sp - sm) / (2 * args.delta)
        log(f"B clamped Voigt {j + 1}: column {np.round(Cb[:, j], 2).tolist()}")
    res["B_clamped_C_GPa"] = Cb.tolist()
    save()

    # C: relaxed-ion C from two starting points; also D's energies for normal strains
    relaxed_E = {}
    starts = [x for x in args.starts.split(",") if x]
    for start, make in [(k, {"rigid": rigid_strained, "affine": affine_strained}[k]) for k in starts]:
        C = np.zeros((6, 6))
        detail = []
        for j in range(6):
            sig = []
            for sign in (1, -1):
                a0 = make(crystal, strain_matrix(j, sign * args.delta))
                a = a0.copy()
                e_start = None
                a.calc = calc
                e_start = float(a.get_potential_energy())
                e, conv, n = relax_positions(a, calc, fmax=args.fmax, steps=args.steps)
                s = a.get_stress(voigt=True) / units.GPa
                sig.append(s)
                rot = max_rotation_deg(a0, a)
                disp = float(np.linalg.norm(a.positions - a0.positions, axis=1).max())
                detail.append({"component": j + 1, "strain": sign * args.delta, "steps": n, "converged": bool(conv),
                               "energy_drop_meV": 1000 * (e_start - e), "max_displacement_A": disp, "max_rotation_deg": rot,
                               "energy": e, "stress_GPa": s.tolist()})
                relaxed_E[(start, j, sign)] = e
                log(f"C {start} Voigt {j + 1} {sign * args.delta:+g}: {n} steps (conv {conv}), relaxation lowered E by "
                    f"{1000 * (e_start - e):.2f} meV, max displacement {disp:.3f} A, max molecular rotation {rot:.2f} deg, "
                    f"stress {np.round(s, 4).tolist()}")
            C[:, j] = (sig[0] - sig[1]) / (2 * args.delta)
        res[f"C_relaxed_{start}_start"] = {"C_GPa": C.tolist(), "moduli": moduli((C + C.T) / 2), "detail": detail}
        log(f"C relaxed ({start} start) diag {np.round(np.diag(C), 2).tolist()}, K_Reuss {moduli((C + C.T) / 2)['bulk_modulus_reuss']:.2f} GPa")
        save()

    # D: energy curvature (normal strains, both starts; reference energy relaxed tightly at zero strain)
    a = crystal.atoms.copy()
    e_ref, _, _ = relax_positions(a, calc, fmax=args.fmax, steps=args.steps)
    curv = {}
    for start in starts:
        curv[start] = [float((relaxed_E[(start, j, 1)] + relaxed_E[(start, j, -1)] - 2 * e_ref) / (V * args.delta ** 2) / units.GPa)
                       for j in range(3)]
        log(f"D energy curvature ({start} start): C11 C22 C33 = {np.round(curv[start], 2).tolist()} GPa")
    res["D_energy_curvature_Cii_GPa"] = curv
    save()

    # E: fine equation of state
    vols, ens = [], []
    for f in np.linspace(0.98, 1.02, 9):
        at = scale_rigid(crystal, f ** (1 / 3))
        e, _, n = relax_positions(at, calc, fmax=args.fmax, steps=args.steps)
        vols.append(at.get_volume())
        ens.append(e)
        log(f"E volume {100 * (f - 1):+.1f} %: E = {e:.6f} eV ({n} steps)")
    p = np.polyfit(np.array(vols) / V - 1, ens, 3)
    B_local = float(2 * p[1] / V / units.GPa)          # E = ... + p1 x^2 with x = dV/V  ->  B = 2 p1 / V
    res["E_eos"] = {"volumes": vols, "energies": ens, "B_local_GPa": B_local,
                    "B_compression_side_GPa": float(2 * np.polyfit(np.array(vols[:5]) / V - 1, ens[:5], 2)[0] / V / units.GPa),
                    "B_expansion_side_GPa": float(2 * np.polyfit(np.array(vols[4:]) / V - 1, ens[4:], 2)[0] / V / units.GPa)}
    log(f"E local bulk modulus {B_local:.2f} GPa (compression side {res['E_eos']['B_compression_side_GPa']:.2f}, "
        f"expansion side {res['E_eos']['B_expansion_side_GPa']:.2f})")
    save()
    log(f"done; wrote {out_path}")


if __name__ == "__main__":
    main()
