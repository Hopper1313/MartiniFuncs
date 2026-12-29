"""Build reports/amorphous_pull_off.html from amorphous pull-off runs.

    python reports/builders/amorphous_pull_off/assemble.py "pilot 1=RUNS_DIR_1" "pilot 2=RUNS_DIR_2" ...

Each argument is LABEL=RUNS_DIR (or just RUNS_DIR); runs are keyed "LABEL: tag" on the page. A RUNS_DIR holds
one folder per run (<geometry>_ant<N>_mal<M>_s<seed>) as written by examples/amorphous_pull_off.py:
packed.extxyz, blob.extxyz | amorphous_box.extxyz + slab.extxyz, pull_off.json, and optionally job.log
(the task's cluster output, read for live MD progress). Missing stages show as pending on the page.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from ase.io import read

HERE = Path(__file__).parent
REPORTS = HERE.parent.parent
PLANNED = ["blob_ant20_s0", "blob_mal40_s0", "blob_ant12_mal24_s0", "slab_mal32_s0"]   # pilot task order
R = lambda x, n=3: round(float(x), n)


NAMES = {"C14H10": "anthracene", "C4H2O3": "maleic_anhydride"}


def species_of(a):
    """Per-atom species name: from the "species" array if saved, else from each molecule's formula."""
    if "species" in a.arrays:
        return [str(x) for x in a.arrays["species"]]
    mol = a.arrays["mol_id"]
    name = {int(m): NAMES.get(a[mol == m].get_chemical_formula(mode="hill"), "") for m in np.unique(mol)}
    return [name[int(m)] for m in mol]


def wrap_molecules(a):
    """Shift each whole molecule by lattice vectors so its center of mass lies inside the cell (periodic
    directions only). MD leaves molecules wherever they drifted, often far outside the drawn cell."""
    cell, pbc = a.cell.array, a.pbc
    inv = np.linalg.inv(cell)
    mol = a.arrays["mol_id"]
    for m in np.unique(mol):
        idx = mol == m
        f = a[idx].get_center_of_mass() @ inv
        shift = np.floor(f) * pbc
        a.positions[idx] -= shift @ cell
    return a


def structure(path):
    a = read(path)
    if a.pbc.any():
        a = wrap_molecules(a)
    s = {"els": a.get_chemical_symbols(), "pos": [[R(x, 2) for x in p] for p in a.positions],
         "mol": [int(x) for x in a.arrays["mol_id"]],
         "species": species_of(a),
         "pbc": bool(a.pbc.any()), "cell": [[R(x, 3) for x in v] for v in a.cell.array] if a.pbc.any() else None}
    for k in ("sphere_radius", "centre_radius", "packing_density"):
        if k in a.info:
            s[k] = R(a.info[k], 3)
    if a.pbc.all():
        s["density"] = R(a.get_masses().sum() / a.get_volume() * 1.66053906660, 4)
    return s


def live_md(log):
    pat = re.compile(r"\[\s*(\d+) s\] MD\s+([\d.]+)/([\d.]+) ps: T\s+([\d.]+) K \(target (\d+)\), E_pot (-?[\d.]+) eV(?:, density ([\d.]+))?")
    md, total, last_s = [], None, None
    for line in log.read_text(errors="ignore").splitlines():
        m = pat.search(line)
        if m:
            row = {"t_ps": float(m[2]), "T": float(m[4]), "T_target": float(m[5]), "E_pot": float(m[6])}
            if m[7]:
                row["density_g_cm3"] = float(m[7])
            md.append(row)
            total, last_s = float(m[3]), int(m[1])
    return md, total, (R(last_s / md[-1]["t_ps"], 1) if md else None)


def collect(label, runs, out):
    tags = [t for t in PLANNED if (runs / t).is_dir()] + sorted(p.name for p in runs.iterdir() if p.is_dir() and p.name not in PLANNED)
    for tag in tags:
        d = runs / tag
        m = re.match(r"(blob|slab)_(?:ant(\d+))?_?(?:mal(\d+))?_s(\d+)", tag)
        geom, na, nm, seed = m.group(1), int(m.group(2) or 0), int(m.group(3) or 0), int(m.group(4))
        run = {"tag": tag, "series": label, "geometry": geom, "ant": na, "mal": nm, "seed": seed, "stages": {}}
        for stage, fname in (("packed", "packed.extxyz"), ("quenched", "blob.extxyz" if geom == "blob" else "amorphous_box.extxyz"),
                             ("slab", "slab.extxyz")):
            if geom == "blob" and stage == "slab":
                continue
            if (d / fname).exists():
                run["stages"][stage] = structure(d / fname)
        if (d / "pull_off.json").exists():
            r = json.loads((d / "pull_off.json").read_text())
            mq = r.get("melt_quench") or {}
            run["md"] = [{k: R(v, 4) for k, v in row.items()} for row in mq.get("md", [])]
            run["md_seconds"] = mq.get("md_seconds")
            run["minimize"] = {k: mq.get(k) for k in ("minimized_converged", "minimize_steps", "energy", "density_g_cm3", "max_stress_GPa") if k in mq}
            run["slab_relax"] = r.get("slab_relax")
            run["settings"] = {k: r.get("settings", {}).get(k) for k in ("heat_ps", "hold_ps", "cool_ps", "t_high", "t_low", "timestep_fs",
                                                                           "free_radius", "min_exposure", "max_sites", "fixed_depth")}
            run["exposure"] = r.get("exposure")
            run["surface"] = r.get("surface_molecules")
            rows = [{k: (R(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k != "vacancy_atoms"}
                    for row in r.get("pull_off", [])]
            # a molecule that left the blob during the MD is fully exposed and barely bound: not a surface site
            detached = lambda row: row.get("exposure", 0) > 0.95 and row["vertical_kJ_mol"] < 5.0
            run["pull_off"] = [row for row in rows if not detached(row)]
            run["detached"] = [row["molecule"] for row in rows if detached(row)]
            run["blob"] = r.get("blob")
            run["gas_energies"] = r.get("gas_energies")
            run["intact_max_force"] = r.get("intact_max_force")
            if (d / "pull_off_reinsert.json").exists():
                re_rows = {x["molecule"]: x for x in json.loads((d / "pull_off_reinsert.json").read_text())["rows"]}
                keys = ("adiabatic_reinserted_kJ_mol", "basin_shift_kJ_mol", "reinsert_ok", "reinsert_min_distance_start_A",
                        "reinsert_molecule_shift_A", "reinsert_steps")
                for row in run["pull_off"]:
                    x = re_rows.get(row["molecule"])
                    if x:
                        row.update({k: (R(x[k], 3) if isinstance(x[k], float) else x[k]) for k in keys if k in x})
                run["reinserted"] = True
        if (d / "job.log").exists():
            md, total, rate = live_md(d / "job.log")
            if not run.get("md"):
                run["md"] = md
            run["md_total_ps"], run["md_rate_s_per_ps"] = total, rate
            secs = [int(x) for x in re.findall(r"(?m)^\[\s*(\d+) s\]", (d / "job.log").read_text(errors="ignore"))]
            # a resumed run has its logs joined, and each part starts its clock again: add up the parts
            run["wall_seconds"] = sum(a for a, b in zip(secs, secs[1:] + [-1]) if b < a) if secs else None
        key = f"{label}: {tag}" if label else tag
        out[key] = run
        print(key, "stages", list(run["stages"]), "md points", len(run.get("md", [])), "pull-offs", len(run.get("pull_off", [])))


def main(*sources):
    out = {}
    for src in sources:
        label, _, path = src.rpartition("=")
        collect(label, Path(path), out)
    data = json.dumps(out, separators=(",", ":"))
    t = (HERE / "template.html").read_text(encoding="utf-8")
    (REPORTS / "amorphous_pull_off.html").write_text(t.replace("__DATA__", data.replace("</", "<\\/")), encoding="utf-8")
    print("wrote", REPORTS / "amorphous_pull_off.html")


if __name__ == "__main__":
    main(*sys.argv[1:])
