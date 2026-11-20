"""Is a relaxed crystal sitting in a cusp of the potential? Follow-up to elastic_diagnostics.py.

Symptom it chases: relaxed stresses at +/- delta uniaxial strain differ by ~2x in magnitude, far more
anharmonicity than a molecular crystal has, which suggests the energy is not smooth at the reference
or the reference is not a true minimum (relax_bulk keeps the space group, and BFGS started from a
symmetric structure stays symmetric, so a symmetric saddle is never left). Every step is logged.

  M  the calculator's graph settings (cutoff, max_neighbors, strict cap) and the neighbour count per
     atom within the cutoff at the reference and at -/+1 % volume, against that cap
  F  clamped (affine) scans along Voigt 1-3 from -1 % to +1 % in 0.1 % steps: energy, stress and the
     one-sided slopes of the stress; a kink in the potential itself shows here without any relaxation
  G  relaxed stress-strain along Voigt 1 at +/- 0.05, 0.1, 0.2, 0.5, 1 %: is the slope on each side of
     zero different (a kink at the reference) or smooth (curvature)?
  H  rattle: displace every atom (--rattle A, several seeds), relax cell + positions WITHOUT symmetry
     constraints to the same stress tolerance, compare energy, cell and stress with the reference;
     then repeat G's +/- 0.5 % points starting from the lowest rattled structure, rattling again
     before each strained relaxation
  S  a 2x2x2 supercell: energy per atom and clamped stresses at +/- 0.5 % Voigt 1 must equal the cell's

    python examples/elastic_cusp_checks.py antcen_uma_tight --model uma-s-1p2p1.pt --ncpus 24
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
from ase import units
from ase.io import read, write
from ase.neighborlist import neighbor_list

from MartiniFuncs.crystals import crystal_calculator, crystal_from_atoms
from MartiniFuncs.crystals.bulk import VOIGT, relax_bulk, relax_positions


def strain_matrix(j, d):
    eps = np.zeros((3, 3))
    a, b = VOIGT[j]
    if a == b:
        eps[a, a] = d
    else:
        eps[a, b] = eps[b, a] = d / 2
    return eps


def rigid_strained(atoms0, eps):
    atoms = atoms0.copy()
    F = np.eye(3) + eps
    mol, masses = atoms.arrays["mol_id"], atoms.get_masses()
    for m in np.unique(mol):
        idx = mol == m
        com = masses[idx] @ atoms.positions[idx] / masses[idx].sum()
        atoms.positions[idx] += com @ F - com
    atoms.set_cell(atoms.cell.array @ F, scale_atoms=False)
    return atoms


def affine(atoms0, eps):
    atoms = atoms0.copy()
    atoms.set_cell(atoms.cell.array @ (np.eye(3) + eps), scale_atoms=True)
    return atoms


def graph_settings(calc):
    """cutoff / max_neighbors attributes found anywhere in the calculator's torch model."""
    found = {}
    roots = []
    for path in ("predictor.model", "predictor.model.module", "predictor"):
        obj = calc
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
            roots.append(obj)
        except AttributeError:
            pass
    for root in roots:
        mods = root.named_modules() if hasattr(root, "named_modules") else [("", root)]
        for name, mod in mods:
            for attr in ("cutoff", "max_neighbors", "enforce_max_neighbors_strictly", "max_num_elements",
                         "otf_graph", "regress_stress", "direct_forces"):
                if hasattr(mod, attr) and not callable(getattr(mod, attr)):
                    found.setdefault(attr, {})[name or type(mod).__name__] = str(getattr(mod, attr))
    for attr in ("inference_settings",):
        if hasattr(getattr(calc, "predictor", None), attr):
            found[attr] = str(getattr(calc.predictor, attr))
    return found


def neighbour_stats(atoms, cutoff):
    i = neighbor_list("i", atoms, cutoff)
    n = np.bincount(i, minlength=len(atoms))
    return {"min": int(n.min()), "mean": float(n.mean()), "max": int(n.max())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--model", default=None)
    ap.add_argument("--task", default="omc")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--ncpus", type=int, default=None)
    ap.add_argument("--fmax", type=float, default=5e-4)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--rattle", type=float, default=0.03)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--stress-tol", type=float, default=0.002)
    ap.add_argument("--skip", default="", help="comma-separated sections to skip, e.g. S,G")
    ap.add_argument("--out", default="elastic_cusp_checks.json")
    args = ap.parse_args(argv)
    skip = set(args.skip.upper().split(",")) - {""}
    warnings.filterwarnings("ignore", message="logm result may be inaccurate")
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:7.0f} s] {msg}", flush=True)
    if args.ncpus:
        import torch
        torch.set_num_threads(args.ncpus)
    run = Path(args.run_dir)
    out_path = run / args.out
    crystal = crystal_from_atoms(read(run / "bulk_relaxed.extxyz"))
    calc = crystal_calculator("uma", model=args.model, task=args.task, device=args.device, ncpus=args.ncpus)
    res = {"run_dir": str(run), "settings": vars(args)}
    save = lambda: out_path.write_text(json.dumps(res, indent=1, default=str))
    ref = crystal.atoms.copy()
    V = ref.get_volume()
    log(f"{run}: {len(ref)} atoms, V = {V:.3f} A^3; sections {sorted(set('MFGHS') - skip)}")

    def es(atoms):
        atoms.calc = calc
        return float(atoms.get_potential_energy()), atoms.get_stress(voigt=True) / units.GPa

    e0, s0 = es(ref.copy())
    log(f"reference E = {e0:.6f} eV, stress {np.round(s0, 4).tolist()} GPa")
    res["reference"] = {"energy": e0, "stress_GPa": s0.tolist()}

    # M: graph settings and neighbour counts
    if "M" not in skip:
        gs = graph_settings(calc)
        res["M_graph_settings"] = gs
        log(f"M graph settings: {json.dumps(gs)}")
        cut = 6.0
        try:
            cut = float(next(iter(gs.get("cutoff", {}).values())))
        except (StopIteration, ValueError):
            pass
        rows = {}
        for f in (0.99, 1.0, 1.01):
            a = ref.copy()
            a.set_cell(a.cell.array * f ** (1 / 3), scale_atoms=True)
            rows[f"{100 * (f - 1):+.0f}%"] = neighbour_stats(a, cut)
            log(f"M neighbours within {cut} A at volume {100 * (f - 1):+.0f} %: {rows[f'{100 * (f - 1):+.0f}%']}")
        res["M_neighbours"] = {"cutoff_A": cut, "by_volume": rows}
        save()

    # S: supercell consistency (cheap single points, so early)
    if "S" not in skip:
        sc = ref.repeat((2, 2, 2))
        e_sc, s_sc = es(sc.copy())
        row = {"energy_per_atom_cell": e0 / len(ref), "energy_per_atom_supercell": e_sc / len(sc),
               "stress_supercell_GPa": s_sc.tolist()}
        for sign in (1, -1):
            _, sa = es(affine(ref, strain_matrix(0, sign * 0.005)))
            _, sb = es(affine(sc, strain_matrix(0, sign * 0.005)))
            row[f"clamped_stress_{sign * 0.005:+g}"] = {"cell": sa.tolist(), "supercell": sb.tolist()}
            log(f"S clamped Voigt 1 {sign * 0.005:+g}: cell {np.round(sa, 4).tolist()}, 2x2x2 {np.round(sb, 4).tolist()}")
        log(f"S energy per atom: cell {e0 / len(ref):.8f}, 2x2x2 {e_sc / len(sc):.8f} eV "
            f"(diff {1e6 * (e_sc / len(sc) - e0 / len(ref)):+.2f} ueV); 2x2x2 stress {np.round(s_sc, 4).tolist()}")
        res["S_supercell"] = row
        save()

    # F: clamped scans
    if "F" not in skip:
        grid = np.round(np.arange(-0.010, 0.0101, 0.001), 4)
        scans = {}
        for j in range(3):
            pts = []
            for d in grid:
                e, s = es(affine(ref, strain_matrix(j, d)))
                pts.append({"strain": float(d), "energy": e, "stress_GPa": s.tolist()})
                log(f"F clamped Voigt {j + 1} {d:+.3f}: E - E0 = {1000 * (e - e0):+9.3f} meV, sigma_{j + 1} {s[j]:+.4f} GPa")
            sj = np.array([p["stress_GPa"][j] for p in pts])
            slopes = np.diff(sj) / np.diff(grid)
            scans[j + 1] = {"points": pts, "segment_slopes_GPa": slopes.tolist()}
            log(f"F Voigt {j + 1} clamped slope per 0.1 % segment (GPa): {np.round(slopes, 1).tolist()}")
            save()
        res["F_clamped_scans"] = scans
        save()

    # G: relaxed stress-strain on both sides of zero
    def relaxed_point(start_atoms, j, d, rattle=0.0, seed=0):
        a = rigid_strained(start_atoms, strain_matrix(j, d))
        if rattle:
            a.rattle(stdev=rattle, seed=seed)
        e, conv, n = relax_positions(a, calc, fmax=args.fmax, steps=args.steps)
        s = a.get_stress(voigt=True) / units.GPa
        return e, s, conv, n

    if "G" not in skip:
        pts = []
        for d in (-0.01, -0.005, -0.002, -0.001, -0.0005, 0.0005, 0.001, 0.002, 0.005, 0.01):
            e, s, conv, n = relaxed_point(ref, 0, d)
            pts.append({"strain": d, "energy": e, "stress_GPa": s.tolist(), "converged": bool(conv), "steps": n})
            log(f"G relaxed Voigt 1 {d:+.4f}: {n} steps (conv {conv}), E - E0 = {1000 * (e - e0):+8.3f} meV, "
                f"sigma {np.round(s, 4).tolist()}, sigma_1/strain {s[0] / d:+.1f} GPa")
            res["G_relaxed_scan_voigt1"] = pts
            save()

    # H: rattle out of a possible symmetric saddle / cusp
    if "H" not in skip:
        trials = []
        best = None
        for seed in range(args.seeds):
            c = crystal_from_atoms(ref.copy())
            c.atoms.rattle(stdev=args.rattle, seed=seed)
            log(f"H seed {seed}: rattled {args.rattle} A, relaxing cell + positions without symmetry (every step below)")
            relaxed, info = relax_bulk(c, calc, fmax=0.005, steps=args.steps, symmetrize=False,
                                       stress_tol_GPa=args.stress_tol, logfile="-")
            e = float(info["energy"])
            cell_change = 100 * (relaxed.atoms.cell.cellpar() / ref.cell.cellpar() - 1)
            row = {"seed": seed, "energy": e, "dE_meV_per_cell": 1000 * (e - e0), "converged": info["converged"],
                   "max_stress_GPa": info["max_stress_GPa"], "cellpar_change_pct": cell_change.tolist(),
                   "volume_change_pct": float(100 * (relaxed.atoms.get_volume() / V - 1))}
            trials.append(row)
            log(f"H seed {seed}: E - E0 = {row['dE_meV_per_cell']:+.3f} meV/cell, converged {info['converged']}, "
                f"max |stress| {info['max_stress_GPa']:.4f} GPa, cellpar change {np.round(cell_change, 3).tolist()} %, "
                f"volume {row['volume_change_pct']:+.3f} %")
            write(out_path.with_name(f"rattled_seed{seed}.extxyz"), relaxed.atoms)
            if best is None or e < best[0]:
                best = (e, relaxed.atoms.copy())
            res["H_rattle"] = {"trials": trials}
            save()
        eb, start = best
        pts = []
        for d in (-0.005, 0.005):
            for seed in range(2):
                e, s, conv, n = relaxed_point(start, 0, d, rattle=0.01, seed=100 + seed)
                pts.append({"strain": d, "seed": seed, "energy": e, "stress_GPa": s.tolist(), "converged": bool(conv)})
                log(f"H from rattled minimum, Voigt 1 {d:+.4f} (re-rattled 0.01 A, seed {seed}): {n} steps (conv {conv}), "
                    f"E - E_min = {1000 * (e - eb):+.3f} meV, sigma {np.round(s, 4).tolist()}")
                res["H_rattle"]["strained_from_best"] = pts
                save()
    log(f"done; wrote {out_path}")


if __name__ == "__main__":
    main()
