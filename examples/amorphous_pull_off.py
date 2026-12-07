"""Pull-off energies of single molecules from an amorphous blob or an amorphous slab (one realization per run).

One run = one composition, one geometry, one random seed:
  1  pack the molecules loosely at random (blob: in a sphere; slab: in a periodic box)
  2  melt-quench with the calculator (blob: NVT inside a soft spherical wall; box: NPT, then a
     zero-stress cell relaxation), minimize; slab: cut from the box with vacuum along z, minimize
  3  find surface molecules (solvent-accessible area >= --min-exposure of the isolated molecule's;
     slab: top surface only, centre of mass above the mid-plane)
  4  pull each one off: vertical and adiabatic energy (molecules within --free-radius relax; slab: the
     bottom --fixed-depth Angstrom stays fixed)
Repeated runs with different seeds (and sizes) give the distribution. Every stage logs as it goes, writes
its structures, and the JSON is rewritten after every molecule, so a run can be resumed (--resume) after a
time limit: finished stages and molecules are skipped.

    python examples/amorphous_pull_off.py runs_amorphous --ant 32 --geometry blob --seed 0 \
        --refs antcen_uma_tight mleica_uma_tight --model uma-s-1p2p1.pt --ncpus 24
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from ase.io import read, write

from MartiniFuncs.crystals import crystal_calculator
from MartiniFuncs.crystals.calculators import uma_settings
from MartiniFuncs.crystals import amorphous as am
from MartiniFuncs.crystals.bulk import relax_positions

SPECIES = {"ant": "C14H10", "mal": "C4H2O3"}
NAMES = {"C14H10": "anthracene", "C4H2O3": "maleic_anhydride"}


def with_species(atoms):
    """extxyz does not keep the per-atom species names; rebuild them from each molecule's formula."""
    if "species" not in atoms.arrays:
        mol = atoms.arrays["mol_id"]
        name = {int(m): NAMES.get(atoms[mol == m].get_chemical_formula(mode="hill"), "") for m in np.unique(mol)}
        atoms.new_array("species", np.array([name[int(m)] for m in mol]))
    return atoms


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out_root")
    ap.add_argument("--ant", type=int, default=0, help="number of anthracene molecules")
    ap.add_argument("--mal", type=int, default=0, help="number of maleic anhydride molecules")
    ap.add_argument("--geometry", choices=("blob", "slab"), default="blob")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--refs", nargs="+", required=True, help="run dirs holding gas_<formula>.extxyz and results.json (gas energies)")
    ap.add_argument("--pack-density", type=float, default=None, help="g/cm3 (default 0.55 blob, 0.6 box)")
    ap.add_argument("--t-high", type=float, default=550.0)
    ap.add_argument("--t-low", type=float, default=50.0)
    ap.add_argument("--heat-ps", type=float, default=2.0)
    ap.add_argument("--hold-ps", type=float, default=5.0)
    ap.add_argument("--cool-ps", type=float, default=20.0)
    ap.add_argument("--timestep-fs", type=float, default=1.0)
    ap.add_argument("--vacuum", type=float, default=20.0)
    ap.add_argument("--hot-pressure-bar", type=float, default=1000.0,
                    help="slab boxes: pressure while heating and hot, lowered to 1 bar while cooling (keeps maleic anhydride from boiling)")
    ap.add_argument("--min-exposure", type=float, default=0.10)
    ap.add_argument("--max-sites", type=int, default=None, help="pull off at most this many surface molecules (random subset)")
    ap.add_argument("--free-radius", type=float, default=12.0)
    ap.add_argument("--fixed-depth", type=float, default=8.0, help="slab: bottom region kept fixed (Angstrom)")
    ap.add_argument("--fmax", type=float, default=0.005)
    ap.add_argument("--steps", type=int, default=20000, help="step limit for each minimization (BFGS with FIRE rounds when it stalls)")
    ap.add_argument("--pull-steps", type=int, default=5000, help="step limit for each hole relaxation")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-merge-mole", action="store_true", help="do not merge UMA's experts for the MD (fixed composition)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--task", default="omc")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--ncpus", type=int, default=None)
    args = ap.parse_args(argv)
    t_start = time.time()
    log = lambda msg: print(f"[{time.time() - t_start:7.0f} s] {msg}", flush=True)

    counts = {"C14H10": args.ant, "C4H2O3": args.mal}
    formulas = [f for f, n in counts.items() if n > 0]
    if not formulas:
        raise SystemExit("give --ant and/or --mal")
    tag = f"{args.geometry}_" + "_".join(f"{k}{n}" for k, n in (("ant", args.ant), ("mal", args.mal)) if n) + f"_s{args.seed}"
    out = Path(args.out_root) / tag
    out.mkdir(parents=True, exist_ok=True)
    res_path = out / "pull_off.json"
    res = json.loads(res_path.read_text()) if (args.resume and res_path.exists()) else {}
    save = lambda: res_path.write_text(json.dumps(res, indent=1, default=str))
    res.update(tag=tag, settings=vars(args), counts=counts)

    templates, gas = {}, {}
    for d in map(Path, args.refs):
        r = json.loads((d / "results.json").read_text())
        for f in formulas:
            if (d / f"gas_{f}.extxyz").exists():
                templates[f] = read(d / f"gas_{f}.extxyz")
                gas[f] = r["gas"][f]
    missing = [f for f in formulas if f not in templates]
    if missing:
        raise SystemExit(f"no gas_<formula>.extxyz / results.json gas energy for {missing} in {args.refs}")
    res["gas_energies"] = gas
    iso = {NAMES[f]: am.isolated_sasa(templates[f]) for f in formulas}
    res["isolated_sasa"] = iso
    calc = crystal_calculator("uma", model=args.model, task=args.task, device=args.device, ncpus=args.ncpus)
    # MD and minimization keep one composition, so UMA's mixture of experts can be merged for it (same energies,
    # faster); pull-off energies change the composition and use the general calculator
    calc_md = calc if args.no_merge_mole else crystal_calculator("uma", model=args.model, task=args.task, device=args.device,
                                                                 inference_settings=uma_settings(merge_mole=True))
    n_atoms = sum(len(templates[f]) * counts[f] for f in formulas)
    log(f"{tag}: {sum(counts.values())} molecules ({counts}), {n_atoms} atoms; MD {args.heat_ps}+{args.hold_ps}+{args.cool_ps} ps "
        f"at {args.timestep_fs} fs up to {args.t_high} K; output {out}")

    # 1-2: pack and melt-quench
    final = out / ("blob.extxyz" if args.geometry == "blob" else "slab.extxyz")
    if args.resume and final.exists():
        atoms = with_species(read(final))
        log(f"resuming from {final.name}")
    else:
        ckpt = out / "md_checkpoint.npz"
        if args.resume and ckpt.exists() and (out / "packed.extxyz").exists():
            packed = with_species(read(out / "packed.extxyz"))   # the MD continues from the checkpoint; same start
            log("reusing packed.extxyz; MD checkpoint found")
        else:
            ckpt.unlink(missing_ok=True)
            tl = [templates[f] for f in formulas]
            nl = [counts[f] for f in formulas]
            names = [NAMES[f] for f in formulas]
            if args.geometry == "blob":
                packed = am.pack_blob(tl, nl, seed=args.seed, density_g_cm3=args.pack_density or 0.55, names=names)
            else:
                packed = am.pack_box(tl, nl, seed=args.seed, density_g_cm3=args.pack_density or 0.6, names=names)
            write(out / "packed.extxyz", packed)
            log(f"packed {len(packed)} atoms at {packed.info['packing_density']:.3f} g/cm3"
                + (f" in a sphere of radius {packed.info['sphere_radius']:.1f} A" if args.geometry == "blob"
                   else f" in a {packed.cell.lengths()[0]:.1f} A box"))
        quenched, info = am.melt_quench(packed, calc_md, t_high=args.t_high, t_low=args.t_low, heat_ps=args.heat_ps,
                                        hold_ps=args.hold_ps, cool_ps=args.cool_ps, timestep_fs=args.timestep_fs,
                                        fmax=args.fmax, steps=args.steps, seed=args.seed, log=log, checkpoint=ckpt,
                                        hot_pressure_bar=args.hot_pressure_bar if args.geometry == "slab" else None)
        res["melt_quench"] = info
        save()
        if args.geometry == "blob":
            atoms = quenched
        else:
            write(out / "amorphous_box.extxyz", quenched)
            atoms = am.amorphous_slab(quenched, vacuum=args.vacuum)
            log(f"cut slab with {args.vacuum} A vacuum; relaxing positions (every step below)")
            atoms.calc = calc_md
            conv, n = am.minimize(atoms, args.fmax, args.steps, log=log)
            e = float(atoms.get_potential_energy())
            atoms.calc = None
            res["slab_relax"] = {"energy": e, "converged": conv, "steps": n}
            log(f"slab relaxed in {n} steps (converged {conv}), E {e:.4f} eV")
        write(final, atoms)
        save()

    # the intact structure must be a true local minimum, or every hole relaxation also relaxes the rest
    atoms.calc = calc_md
    f0 = am.max_force(atoms)
    if f0 > args.fmax * 1.05:
        log(f"intact structure has max force {f0:.4f} eV/A > fmax {args.fmax}: minimizing further")
        conv, n = am.minimize(atoms, args.fmax, args.steps, log=log)
        res["extra_minimize"] = {"converged": conv, "steps": n, "max_force_before": f0}
        write(final, atoms)
        save()
    res["intact_max_force"] = am.max_force(atoms)
    atoms.calc = None
    log(f"intact structure: max force {res['intact_max_force']:.4f} eV/A")

    # 3: surface molecules
    exp = am.molecule_exposure(atoms, isolated=iso)
    mol = atoms.arrays["mol_id"]
    zc = {m: r["com"][2] for m, r in exp.items()}
    if args.geometry == "slab":
        zs = atoms.positions[:, 2]
        mid = 0.5 * (zs.min() + zs.max())
        surface = [m for m, r in exp.items() if r.get("fraction", 0) >= args.min_exposure and zc[m] > mid]
        fixed_mask = atoms.positions[:, 2] < zs.min() + args.fixed_depth
    else:
        surface = [m for m, r in exp.items() if r.get("fraction", 0) >= args.min_exposure]
        fixed_mask = None
    if args.max_sites and len(surface) > args.max_sites:
        surface = sorted(np.random.default_rng(args.seed + 1000).choice(surface, args.max_sites, replace=False).tolist())
    res["exposure"] = {str(m): r for m, r in exp.items()}
    res["surface_molecules"] = surface
    if args.geometry == "blob":
        com = atoms.get_center_of_mass()
        rg = float(np.sqrt(np.mean(np.sum((atoms.positions - com) ** 2, axis=1))))
        res["blob"] = {"radius_of_gyration_A": rg, "n_molecules": int(len(np.unique(mol)))}
    save()
    log(f"{len(surface)} of {len(exp)} molecules are surface molecules (exposure >= {args.min_exposure}); pulling them off")

    # 4: pull-off energies, one molecule at a time (resumable)
    rows = {r["molecule"]: r for r in res.get("pull_off", [])}
    todo = [m for m in surface if m not in rows]
    for m in todo:
        r = am.pull_off_energies(atoms, calc, gas, [m], free_radius=args.free_radius, fixed_mask=fixed_mask,
                                 fmax=args.fmax, steps=args.pull_steps, log=log)[0]
        r.update({k: exp[m][k] for k in ("sasa", "n_neighbours")}, exposure=exp[m].get("fraction"), z_com=zc[m])
        rows[m] = r
        res["pull_off"] = list(rows.values())
        save()
    n_re = sum(r.get("rearranged", False) for r in rows.values())
    log(f"{n_re} of {len(rows)} hole relaxations rearranged the surroundings (an atom moved > 2 A)")
    a = np.array([r["adiabatic_kJ_mol"] for r in rows.values()])
    v = np.array([r["vertical_kJ_mol"] for r in rows.values()])
    if len(a):
        log(f"done: {len(a)} molecules; adiabatic {a.mean():.1f} +/- {a.std():.1f} kJ/mol (range {a.min():.1f} to {a.max():.1f}); "
            f"vertical {v.mean():.1f} +/- {v.std():.1f}")
    log(f"wrote {res_path}")


if __name__ == "__main__":
    main()
