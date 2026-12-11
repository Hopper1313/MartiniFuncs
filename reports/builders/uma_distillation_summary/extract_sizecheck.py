"""Chart data for the System 1 size check (distill_ours/size_check, jobs 1397812-1397815 and 1400843) -> data/sizecheck.json.

    python extract_sizecheck.py SIZE_CHECK_DIR

SIZE_CHECK_DIR (a pulled copy) holds results/summary.json (from size_summary.py on the cluster) and
runs/{npt,shear_1e9}_{1x1x1,3x3x3}/log.lammps. From the logs: the NPT density trace (every 1 ps) and, for the
shear runs at 1e9 /s, -Pxy and density averaged in strain bins of 0.025 (as size_summary.py plots them).
"""
import json
import sys
from pathlib import Path

import numpy as np

RATE = 0.001          # strain per ps (1e9 /s)
BIN = 0.025


def thermo(log):
    cols, names, rows = None, None, []
    for line in open(log, errors="replace"):
        s = line.split()
        if s[:1] == ["Step"]:
            cols = names = s
            continue
        if s[:2] == ["Loop", "time"]:
            cols = None
        elif cols and len(s) == len(cols):
            try:
                rows.append([float(x) for x in s])
            except ValueError:
                pass
    a = np.array(rows)
    return {k: a[:, i] for i, k in enumerate(names)}


def main():
    root = Path(sys.argv[1])
    S = json.load(open(root / "results/summary.json"))
    out = {"summary": {k: S[k] for k in ("npt", "shear", "speed", "shear_check_ref")}, "npt_trace": {}, "shear_bins": {}}
    for rep in ("1x1x1", "3x3x3"):
        t = thermo(root / f"runs/npt_{rep}/log.lammps")
        tt = t["Time"] - t["Time"][0]
        keep = np.isclose(tt % 1.0, 0) | np.isclose(tt % 1.0, 1.0)
        out["npt_trace"][rep] = [[round(float(a), 1), round(float(b), 5)] for a, b in zip(tt[keep], t["Density"][keep])]
        t = thermo(root / f"runs/shear_1e9_{rep}/log.lammps")
        g = (t["Time"] - t["Time"][0]) * RATE
        idx = np.floor(g / BIN).astype(int)
        bins = []
        for k in range(idx.max() + 1):
            m = idx == k
            if m.sum() > 2:
                bins.append([round((k + 0.5) * BIN, 4), round(float(-t["Pxy"][m].mean()), 1), round(float(t["Density"][m].mean()), 5)])
        out["shear_bins"][rep] = bins
        print(rep, "npt points", len(out["npt_trace"][rep]), "shear bins", len(bins))
    dst = Path(__file__).parent / "data/sizecheck.json"
    dst.write_text(json.dumps(out), encoding="utf-8")
    print("wrote", dst)


if __name__ == "__main__":
    main()
