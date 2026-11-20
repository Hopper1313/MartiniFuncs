"""Re-relax a workflow run's bulk crystal (and gas references) to a tight stress tolerance.

The first workflow runs relaxed the cell to fmax = 0.01 eV/A, which FrechetCellFilter turns into a
stress tolerance of fmax * N / V (about 0.16 GPa for anthracene): small for an inorganic solid, but
a few percent of a molecular crystal's moduli. This reports the stress and energy of the existing
bulk with the calculator given, relaxes it until every stress component is below --stress-tol, re-
relaxes the gas molecules with the same calculator, and writes OUT_DIR with bulk_relaxed.extxyz,
gas_*.extxyz and a results.json whose bulk, gas and lattice_energy entries are consistent with them.
Every optimizer step is logged.

    python examples/rerelax_bulk.py antcen_uma antcen_uma_tight --model uma_data/uma-s-1p2p1.pt --ncpus 24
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
from MartiniFuncs.crystals.bulk import lattice_energy, relax_bulk, relax_molecule


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--fmax", type=float, default=0.005)
    ap.add_argument("--stress-tol", type=float, default=0.002, help="GPa")
    ap.add_argument("--gas-fmax", type=float, default=0.002)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--model", default=None)
    ap.add_argument("--task", default="omc")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--ncpus", type=int, default=None)
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore", message="logm result may be inaccurate")   # FrechetCellFilter noise
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:7.0f} s] {msg}", flush=True)
    run, out = Path(args.run_dir), Path(args.out_dir)
    out.mkdir(exist_ok=True)
    previous = json.loads((run / "results.json").read_text())
    crystal = crystal_from_atoms(read(run / "bulk_relaxed.extxyz"))
    calc = crystal_calculator("uma", model=args.model, task=args.task, device=args.device, ncpus=args.ncpus)

    a = crystal.atoms.copy()
    a.calc = calc
    e_start = float(a.get_potential_energy()) / crystal.n_molecules
    s_start = a.get_stress(voigt=True) / units.GPa
    log(f"{run}: {len(a)} atoms, {crystal.n_molecules} molecules; starting bulk with this calculator: "
        f"E = {e_start:.6f} eV/molecule (results.json: {previous['bulk']['energy_per_molecule']:.6f}), "
        f"stress (GPa) {np.round(s_start, 4).tolist()}")
    log(f"relaxing cell + positions: fmax {args.fmax} eV/A, then until |stress| < {args.stress_tol} GPa; every step below")
    relaxed, info = relax_bulk(crystal, calc, fmax=args.fmax, steps=args.steps, stress_tol_GPa=args.stress_tol, logfile="-")
    log(f"bulk relaxed: converged {info['converged']} in {info['steps']} steps, max |stress| {info['max_stress_GPa']:.4f} GPa, "
        f"E = {info['energy_per_molecule']:.6f} eV/molecule ({1000 * (info['energy_per_molecule'] - e_start):+.2f} meV), "
        f"cell lengths {np.round(info['cell_length_change_pct'], 3).tolist()} %, volume {info['volume_change_pct']:+.3f} %")
    write(out / "bulk_relaxed.extxyz", relaxed.atoms)

    gas = {}
    files = sorted(run.glob("gas_*.extxyz"))
    starts = [(read(f), f.name) for f in files] or [(m, f"gas_{k}.extxyz") for k, m in relaxed.representative_molecules().items()]
    for mol, name in starts:
        for k in ("charge", "spin"):
            mol.info.pop(k, None)
        formula = mol.get_chemical_formula(mode="hill")
        log(f"relaxing gas molecule {formula} (from {'the previous run' if files else 'the crystal'})")
        relaxed_mol, e = relax_molecule(mol, calc, fmax=args.gas_fmax, steps=args.steps)
        gas[formula] = e
        write(out / name, relaxed_mol)
        log(f"gas {formula}: E = {e:.6f} eV (results.json: {previous['gas'].get(formula, float('nan')):.6f})")
    latt = lattice_energy(relaxed, info["energy"], gas)
    log(f"lattice energy {latt['lattice_energy_kJ_mol']:.2f} kJ/mol (before: {previous['lattice_energy']['lattice_energy_kJ_mol']:.2f}), "
        f"sublimation enthalpy {latt['sublimation_enthalpy_kJ_mol']:.2f} kJ/mol")
    results = dict(previous)
    results["bulk"] = info
    results["gas"] = gas
    results["lattice_energy"] = latt
    results["rerelaxed"] = {"from": str(run), "start_energy_per_molecule": e_start, "start_stress_GPa": s_start.tolist(),
                            "settings": vars(args)}
    (out / "results.json").write_text(json.dumps(results, indent=1, default=str))
    log(f"wrote {out}/bulk_relaxed.extxyz and results.json")


if __name__ == "__main__":
    main()
