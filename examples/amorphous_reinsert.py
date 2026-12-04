"""Redo the pull-offs of a finished amorphous_pull_off.py run with the reinsertion reference.

Reads RUN_DIR/pull_off.json (settings, gas energies, which molecules were pulled off) and the run's final
structure (blob.extxyz or slab.extxyz), then for each of those molecules repeats the vertical and relaxed
pull-off and adds the reinsertion step: the molecule is put back into the relaxed hole and the same region
minimized, so a rearrangement of the glass is cancelled (see amorphous.pull_off_energies). Writes
RUN_DIR/pull_off_reinsert.json after every molecule (resumable); every stage is logged.

    python examples/amorphous_reinsert.py amorphous_pilot2/blob_ant20_s0 --model uma-s-1p2p1.pt --ncpus 24
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from ase.io import read

from MartiniFuncs.crystals import crystal_calculator
from MartiniFuncs.crystals import amorphous as am


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--molecules", type=int, nargs="*", default=None, help="default: the molecules in pull_off.json")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--model", default=None)
    ap.add_argument("--task", default="omc")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--ncpus", type=int, default=None)
    args = ap.parse_args(argv)
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:7.0f} s] {msg}", flush=True)
    run = Path(args.run_dir)
    prev = json.loads((run / "pull_off.json").read_text())
    st = prev["settings"]
    geom = st["geometry"]
    atoms = read(run / ("slab.extxyz" if geom == "slab" else "blob.extxyz"))
    gas = prev["gas_energies"]
    mols = args.molecules if args.molecules is not None else [r["molecule"] for r in prev.get("pull_off", [])]
    fixed_mask = None
    if geom == "slab":
        z = atoms.positions[:, 2]
        fixed_mask = z < z.min() + st["fixed_depth"]
    out_path = run / "pull_off_reinsert.json"
    res = json.loads(out_path.read_text()) if out_path.exists() else {"rows": []}
    res.update(run=str(run), settings={"free_radius": st["free_radius"], "fmax": st["fmax"], "steps": args.steps,
                                       "fixed_depth": st.get("fixed_depth") if geom == "slab" else None})
    done = {r["molecule"] for r in res["rows"]}
    todo = [m for m in mols if m not in done]
    calc = crystal_calculator("uma", model=args.model, task=args.task, device=args.device, ncpus=args.ncpus)
    log(f"{run}: {len(atoms)} atoms ({geom}); {len(todo)} of {len(mols)} molecules to redo with reinsertion "
        f"(free radius {st['free_radius']} A, fmax {st['fmax']} eV/A)")
    exposure = prev.get("exposure", {})
    for m in todo:
        r = am.pull_off_energies(atoms, calc, gas, [m], free_radius=st["free_radius"], fixed_mask=fixed_mask, fmax=st["fmax"],
                                 steps=args.steps, log=log, reinsert=True)[0]
        e = exposure.get(str(m), {})
        r.update(exposure=e.get("fraction"), sasa=e.get("sasa"), n_neighbours=e.get("n_neighbours"),
                 species=e.get("species") or {"C14H10": "anthracene", "C4H2O3": "maleic_anhydride"}.get(r["formula"], r["formula"]))
        res["rows"].append(r)
        out_path.write_text(json.dumps(res, indent=1, default=str))
    rows = res["rows"]
    ok = [r for r in rows if r.get("reinsert_ok")]
    if ok:
        a = np.array([r["adiabatic_reinserted_kJ_mol"] for r in ok])
        log(f"done: {len(ok)} of {len(rows)} reinsertions usable; adiabatic vs lower intact {a.mean():.1f} +/- {a.std():.1f} kJ/mol "
            f"(range {a.min():.1f} to {a.max():.1f}); glass rearranged lower in {sum(r['basin_shift_eV'] < -1e-3 for r in ok)} of them")
    log(f"wrote {out_path}")


if __name__ == "__main__":
    main()
