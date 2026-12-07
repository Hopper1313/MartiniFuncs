"""Chart data for the anthracene + maleic anhydride section of the UMA distillation summary.

Reads the distill_antma outputs pulled from VISION (results/*.npz, student run logs and dumps, the production
test trajectory) plus the UMA logs already mirrored locally, and writes data/antma.json:
  ind     forces/pressure of student vs UMA on the 201 production frames (1 ns UMA run, every 5 ps)
  shear   Pxy of student vs UMA on the 100 held-out shear frames (60-70 ps of the UMA shear run)
  rdf     g(r) of UMA (production, 500-1000 ps) and student (two replicas, 100-1000 ps)
  density run averages (+/- SEM over 5 blocks) of UMA and student runs
  speed   ns/day of UMA (production, 8 GPUs) and of the student (LAMMPS, 1 GPU)
Usage: python extract_antma.py PULLED_DIR   (PULLED_DIR holds results/, runs/ as on the cluster)
"""
import json
import sys
from pathlib import Path

import numpy as np
from ase.io.trajectory import TrajectoryReader

HERE = Path(__file__).parent
VISION = Path("C:/Users/nicho/Documents/Vision_hpclib")
PROD_LOG = VISION / "anthracene_ma_production/ant40_ma40/antma_1320_prod_1223620.out"
TEACHER_LOG = VISION / "distill_antma/logs_pulled/distill_antma_01_teacher_1276852.out"   # npt_25kbar thermo
EV_A3_TO_BAR = 1.602176634e6
PAIRS = [("C", "C"), ("C", "O"), ("O", "H"), ("O", "O")]
DR, RMAX = 0.05, 10.0
EDGES = np.arange(0, RMAX + DR / 2, DR)


def log(*a):
    print(*a, flush=True)


def accum(acc, pos, cell, sym):
    inv = np.linalg.inv(cell)
    vol = abs(np.linalg.det(cell))
    shell = 4 / 3 * np.pi * (EDGES[1:] ** 3 - EDGES[:-1] ** 3)
    for a, b in PAIRS:
        ia, ib = np.where(sym == a)[0], np.where(sym == b)[0]
        d = pos[ia][:, None, :] - pos[ib][None, :, :]
        f = d @ inv
        f -= np.round(f)
        r = np.sqrt(((f @ cell) ** 2).sum(-1))
        if a == b:
            r, npair = r[np.triu_indices(len(ia), 1)], len(ia) * (len(ia) - 1) / 2
        else:
            r, npair = r.ravel(), len(ia) * len(ib)
        acc[f"{a}-{b}"] += np.histogram(r, EDGES)[0] / (npair * shell / vol)


def lammpstrj(path, first, every):
    """Frames (positions, cell, symbols) of a LAMMPS custom dump with columns id type element x y z."""
    with open(path) as f:
        k = 0
        while f.readline():
            f.readline(); f.readline()
            n = int(f.readline())
            head = f.readline().split()
            b = [[float(x) for x in f.readline().split()] for _ in range(3)]
            f.readline()
            lines = [f.readline() for _ in range(n)]
            if k >= first and (k - first) % every == 0:
                tl = [r[2] for r in b] if "xy" in head else [0.0, 0.0, 0.0]
                xy, xz, yz = tl
                xlo = b[0][0] - min(0, xy, xz, xy + xz); xhi = b[0][1] - max(0, xy, xz, xy + xz)
                ylo = b[1][0] - min(0, yz); yhi = b[1][1] - max(0, yz)
                cell = np.array([[xhi - xlo, 0, 0], [xy, yhi - ylo, 0], [xz, yz, b[2][1] - b[2][0]]])
                arr = np.array([l.split() for l in lines])
                yield arr[:, 3:6].astype(float), cell, arr[:, 2]
            k += 1


def thermo(path, col="Density"):
    cols, rows = None, []
    for line in open(path, errors="ignore"):
        s = line.split()
        if s[:1] == ["Step"]:
            cols = s
            continue
        if cols and len(s) == len(cols):
            try:
                rows.append([float(x) for x in s])
            except ValueError:
                pass
    a = np.array(rows)
    return a[:, cols.index("Time")], a[:, cols.index(col)]


def run_density(t, rho, t0, t1=None):
    w = rho[(t >= t0) & (t <= (t1 if t1 is not None else t[-1]))]
    blocks = [b.mean() for b in np.array_split(w, 5)]
    return float(w.mean()), float(np.std(blocks, ddof=1) / np.sqrt(5))


def speed(path):
    for line in open(path, errors="ignore"):
        if line.startswith("Performance:"):
            v = float(line.split()[1])
    return v


def main():
    pulled = Path(sys.argv[1])
    res, runs = pulled / "results", pulled / "runs"
    out = {}

    s, u = np.load(res / "labels_student_prod.npz"), np.load(res / "labels_uma_prod.npz")
    assert np.array_equal(s["frame_index"], u["frame_index"])
    ps = -np.trace(s["stress"], axis1=1, axis2=2) / 3 * EV_A3_TO_BAR
    pu = -np.trace(u["stress"], axis1=1, axis2=2) / 3 * EV_A3_TO_BAR
    fs, fu = s["forces"].reshape(-1), u["forces"].reshape(-1)
    idx = np.random.default_rng(0).choice(len(fu), 2500, replace=False)
    out["ind"] = {"frames": int(len(ps)), "force": [[round(float(fu[i]), 3), round(float(fs[i]), 3)] for i in idx],
                  "pressure": [[round(float(a), 1), round(float(b), 1)] for a, b in zip(pu, ps)],
                  "force_mae_meV": float(np.abs(fs - fu).mean() * 1000), "force_rms_true": float(np.sqrt((fu ** 2).mean())),
                  "p_bias": float((ps - pu).mean()), "p_mae": float(np.abs(ps - pu).mean())}
    log("production frames:", {k: v for k, v in out["ind"].items() if k not in ("force", "pressure")},
        "P range", pu.min(), pu.max(), "F range", fu.min(), fu.max())

    s, u = np.load(res / "labels_student_shear.npz"), np.load(res / "labels_uma_shear.npz")
    pxs, pxu = -s["stress"][:, 0, 1] * EV_A3_TO_BAR, -u["stress"][:, 0, 1] * EV_A3_TO_BAR
    out["shear"] = {"uma": pxu.round(1).tolist(), "student": pxs.round(1).tolist(), "uma_mean": float(pxu.mean()),
                    "student_mean": float(pxs.mean()), "corr": float(np.corrcoef(pxu, pxs)[0, 1])}
    log("shear:", {k: v for k, v in out["shear"].items() if k not in ("uma", "student")}, "range", pxu.min(), pxu.max())

    nb = len(EDGES) - 1
    rdf = {"r": ((EDGES[1:] + EDGES[:-1]) / 2).round(3).tolist()}
    acc, n = {f"{a}-{b}": np.zeros(nb) for a, b in PAIRS}, 0
    for r in (1, 2):   # student dumps every 1 ps; 100-1000 ps, every 3rd frame
        for pos, cell, sym in lammpstrj(runs / f"student_npt_r{r}/student_npt.lammpstrj", 100, 3):
            accum(acc, pos, cell, sym); n += 1
            if n % 50 == 0:
                log("  student rdf frames", n)
    rdf["student"], rdf["n_student"] = {k: (v / n).round(4).tolist() for k, v in acc.items()}, n
    tr = TrajectoryReader(str(runs / "production_1ns/production_1ns.traj"))   # every 5 ps
    acc, n = {f"{a}-{b}": np.zeros(nb) for a, b in PAIRS}, 0
    for i in range(len(tr)):
        if i * 5.0 < 500:
            continue
        at = tr[i]
        accum(acc, at.positions, at.cell.array, np.array(at.get_chemical_symbols())); n += 1
    rdf["uma"], rdf["n_uma"] = {k: (v / n).round(4).tolist() for k, v in acc.items()}, n
    out["rdf"] = rdf
    log("rdf frames: student", rdf["n_student"], "uma", rdf["n_uma"])

    dens = {"uma_prod": run_density(*thermo(PROD_LOG), 100.0, 1000.0)}
    t, rho = thermo(TEACHER_LOG)          # the 1276852 log holds npt_25kbar first: 0-105 ps
    first = np.r_[True, np.diff(t) > 0].cumprod().astype(bool)
    dens["uma_teacher_105ps"] = run_density(t[first], rho[first], 20.0)
    for r in (1, 2):
        dens[f"student_r{r}"] = run_density(*thermo(runs / f"student_npt_r{r}/log.lammps"), 100.0)
    out["density"] = dens
    log("density:", dens)

    out["speed"] = {"uma_8gpu": speed(PROD_LOG),
                    "student_1gpu": [speed(runs / f"student_npt_r{r}/stdout.log") for r in (1, 2)]}
    log("speed:", out["speed"])
    (HERE / "data/antma.json").write_text(json.dumps(out))
    log("wrote", HERE / "data/antma.json")


if __name__ == "__main__":
    main()
