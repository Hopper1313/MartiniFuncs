"""Build reports/uma_distillation_summary.html from template.html, the chart data in data/ and the network SVGs in svg/.

Sections: overview (shared), System 1 (CPD + N-(p-tolyl)maleimide), System 2 (anthracene + maleic anhydride),
network architectures. Every chart is inline SVG drawn here, coloured by the page's CSS variables.
  data/acc.json, data/rdf.json   CPD + N4T chart data (student exp02 vs UMA)
  data/cpd_pdb.json              CPD + N4T box and molecule PDB strings for the 3D views
  data/antma.json                anthracene + MA chart data, from extract_antma.py
The anthracene + MA box is read from the end of its 1 ns UMA production run (VISION mirror).
Usage: python build.py [ANTMA_JSON OUT_HTML]   (defaults: data/antma.json, reports/uma_distillation_summary.html)
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
NS_PER_DAY = 0.5 * 86400 / 1e6   # steps/s -> ns/day at 0.5 fs
# 1-GPU size benchmark, System 1 at 1,360 atoms, steps/s: UMA (bench_fc226) and student (job 1253189, minimage)
UMA_CPD_1GPU_SPS = 24.4
STU_CPD_1GPU_SPS = 166.7
STU_ANTMA_1GPU_SPS = 167.3   # System 2 student, same benchmark at 1,320 atoms (job 1397809, minimage)
OUT = HERE.parents[1] / "uma_distillation_summary.html"
ANTMA_DATA = Path("C:/Users/nicho/Documents/Vision_hpclib/anthracene_ma_production/ant40_ma40/ant40_ma40_npt1ns.data")


def fmt(v, dec):
    return f"{v:.{dec}f}".replace("-", "−")


def axes(o, X, Y, xt, yt, xdec, ydec, xlab, ylab, L, T, Rr, B):
    for v in xt:
        x = X(v); o.append(f'<line x1="{x:.1f}" y1="{T}" x2="{x:.1f}" y2="{B}" stroke="var(--line)"/>')
        o.append(f'<text x="{x:.1f}" y="{B+16}" font-size="11.5" text-anchor="middle" fill="var(--muted)">{fmt(v,xdec)}</text>')
    for v in yt:
        y = Y(v); o.append(f'<line x1="{L}" y1="{y:.1f}" x2="{Rr}" y2="{y:.1f}" stroke="var(--line)"/>')
        o.append(f'<text x="{L-6}" y="{y+4:.1f}" font-size="11.5" text-anchor="end" fill="var(--muted)">{fmt(v,ydec)}</text>')
    o.append(f'<text x="{(L+Rr)/2:.1f}" y="{B+34}" font-size="12.5" text-anchor="middle" fill="var(--muted)">{xlab}</text>')
    o.append(f'<text transform="translate({L-40},{(T+B)/2:.1f}) rotate(-90)" font-size="12.5" text-anchor="middle" fill="var(--muted)">{ylab}</text>')


def parity(pts, lo, hi, ticks, xlab, ylab, note, aria):
    W, H, L, T, Rr, B = 420, 380, 62, 14, 404, 326
    X = lambda v: L + (v - lo) / (hi - lo) * (Rr - L); Y = lambda v: B - (v - lo) / (hi - lo) * (B - T)
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{aria}">']
    axes(o, X, Y, ticks, ticks, 0, 0, xlab, ylab, L, T, Rr, B)
    o.append(f'<line x1="{X(lo):.1f}" y1="{Y(lo):.1f}" x2="{X(hi):.1f}" y2="{Y(hi):.1f}" stroke="var(--uma)" stroke-width="1.5"/>')
    for a, b in pts: o.append(f'<circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="2.2" fill="var(--stu)" fill-opacity="0.45"/>')
    o.append(f'<text x="{L+10}" y="{T+18}" font-size="12.5" fill="var(--ink)">{note}</text>')
    o.append('</svg>'); return "<div>" + "\n".join(o) + "</div>"


def nice_range(vals, step, pad=0.0):
    lo, hi = min(vals) - pad, max(vals) + pad
    return step * np.floor(lo / step), step * np.ceil(hi / step)


def parity_pair(I, run, f_lim, p_lim, p_ticks):
    F = parity(I["force"], -f_lim, f_lim, list(range(-(int(f_lim) // 2 * 2), int(f_lim) // 2 * 2 + 1, 2)), "UMA force component (eV/Å)",
               "student (eV/Å)", f"mean error {I['force_mae_meV']:.1f} meV/Å", f"Force parity, student vs UMA, {run}")
    P = [[a / 1000, b / 1000] for a, b in I["pressure"]]
    Pp = parity(P, p_lim[0], p_lim[1], p_ticks, "UMA pressure (kbar)", "student (kbar)",
                f"mean error {I['p_mae']:.0f} bar", f"Pressure parity, student vs UMA, {run}")
    return F + Pp


def shear_fig(S, lo, hi, yticks):
    u = np.array(S["uma"]) / 1000; s = np.array(S["student"]) / 1000; t = np.arange(len(u)) * 0.1
    W, H, L, T, Rr, B = 900, 300, 62, 14, 884, 246
    X = lambda v: L + v / 10 * (Rr - L); Y = lambda v: B - (v - lo) / (hi - lo) * (B - T)
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" style="min-width:600px" role="img" aria-label="Shear stress over time, UMA and student">']
    axes(o, X, Y, [0, 2, 4, 6, 8, 10], yticks, 0, 0, "time within the held-out window (ps)", "shear stress Pxy (kbar)", L, T, Rr, B)
    pu = " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(t, u)); ps = " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(t, s))
    o.append(f'<polyline points="{pu}" fill="none" stroke="var(--uma)" stroke-width="2.2" stroke-linejoin="round"/>')
    o.append(f'<polyline points="{ps}" fill="none" stroke="var(--stu)" stroke-width="2" stroke-dasharray="5 3" stroke-linejoin="round"/>')
    o.append('</svg>'); return "\n".join(o)


def rdf_fig(R, pairs):
    r = np.array(R["r"])
    pw, ph = 225, 210; W = pw * 4; H = ph + 34
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" style="min-width:760px" role="img" aria-label="Radial distribution functions, UMA vs student">']
    for k, (key, lab, (a, b)) in enumerate(pairs):
        gu = np.array(R["uma"][key]); gs = np.array(R["student"][key]); m = (r >= a) & (r <= b)
        gmax = max(gu[m].max(), gs[m].max()) * 1.08
        L = k * pw + 34; Rr = k * pw + pw - 8; T = 22; B = ph - 14
        X = lambda v, L=L, Rr=Rr: L + (v - a) / (b - a) * (Rr - L); Y = lambda v, T=T, B=B: B - v / gmax * (B - T)
        o.append(f'<text x="{L}" y="14" font-size="13.5" font-weight="600" fill="var(--ink)">{lab}</text>')
        step = 1 if b - a <= 5 else 2
        for v in np.arange(np.ceil(a), b + 0.01, step):
            o.append(f'<line x1="{X(v):.1f}" y1="{T}" x2="{X(v):.1f}" y2="{B}" stroke="var(--line)"/>')
            o.append(f'<text x="{X(v):.1f}" y="{B+15}" font-size="11" text-anchor="middle" fill="var(--muted)">{v:.0f}</text>')
        ystep = 2 if gmax > 5 else (1 if gmax > 2 else 0.5)
        for v in np.arange(0, gmax, ystep):
            o.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{Rr}" y2="{Y(v):.1f}" stroke="var(--line)"/>')
            o.append(f'<text x="{L-5}" y="{Y(v)+4:.1f}" font-size="11" text-anchor="end" fill="var(--muted)">{v:g}</text>')
        for g, sty in ((gu, 'stroke="var(--uma)" stroke-width="2.2"'), (gs, 'stroke="var(--stu)" stroke-width="1.8" stroke-dasharray="4 3"')):
            pts = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in zip(r[m], g[m]))
            o.append(f'<polyline points="{pts}" fill="none" {sty} stroke-linejoin="round"/>')
    o.append(f'<text x="{W/2}" y="{H-2}" font-size="12.5" text-anchor="middle" fill="var(--muted)">distance r (Å) · vertical axis: g(r)</text>')
    o.append('</svg>'); return "\n".join(o)


def density_fig(rows, lo, hi, tick):
    W, L, Rr, T, rh = 470, 172, 454, 8, 40; H = T + rh * len(rows) + 42
    X = lambda v: L + (v - lo) / (hi - lo) * (Rr - L)
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" style="min-width:380px" role="img" aria-label="Density of UMA and student runs">']
    nt = int(round((hi - lo) / tick))
    for i in range(nt + 1):
        v = lo + i * tick; x = X(v); o.append(f'<line x1="{x:.1f}" y1="{T}" x2="{x:.1f}" y2="{H-34}" stroke="var(--line)"/>')
        if i % 2 == 0: o.append(f'<text x="{x:.1f}" y="{H-19}" font-size="11.5" text-anchor="middle" fill="var(--muted)">{v:.3f}</text>')
    o.append(f'<text x="{(L+Rr)/2}" y="{H-3}" font-size="12.5" text-anchor="middle" fill="var(--muted)">density (g/cm³)</text>')
    for k, (lab, v, e, c) in enumerate(rows):
        y = T + rh * k + rh / 2
        o.append(f'<text x="0" y="{y+4:.1f}" font-size="13" fill="var(--ink)">{lab}</text>')
        o.append(f'<line x1="{X(v-e):.1f}" y1="{y:.1f}" x2="{X(v+e):.1f}" y2="{y:.1f}" stroke="var({c})" stroke-width="2" stroke-linecap="round"/>')
        o.append(f'<circle cx="{X(v):.1f}" cy="{y:.1f}" r="5.5" fill="var({c})" stroke="var(--panel)" stroke-width="2"/>')
    o.append('</svg>'); return "\n".join(o)


def speed_fig(bars, mx):
    W, L, Rr, T, rh = 440, 130, 400, 8, 46; H = T + rh * len(bars) + 40
    X = lambda v: L + v / mx * (Rr - L)
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" style="min-width:380px" role="img" aria-label="Simulation speed in ns per day">']
    for v in range(0, int(mx) + 1, 2):
        x = X(v); o.append(f'<line x1="{x:.1f}" y1="{T}" x2="{x:.1f}" y2="{H-32}" stroke="var(--line)"/>')
        o.append(f'<text x="{x:.1f}" y="{H-17}" font-size="11.5" text-anchor="middle" fill="var(--muted)">{v}</text>')
    o.append(f'<text x="{(L+Rr)/2}" y="{H-2}" font-size="12.5" text-anchor="middle" fill="var(--muted)">ns of MD per day (0.5 fs steps)</text>')
    for k, (lab, v, c) in enumerate(bars):
        y = T + rh * k + 8; h = rh - 16
        o.append(f'<text x="0" y="{y+h/2+4:.1f}" font-size="13" fill="var(--ink)">{lab}</text>')
        o.append(f'<path d="M{L},{y} H{X(v)-4:.1f} a4,4 0 0 1 4,4 V{y+h-4} a4,4 0 0 1 -4,4 H{L} Z" fill="var({c})"/>')
        o.append(f'<text x="{X(v)+6:.1f}" y="{y+h/2+4:.1f}" font-size="12.5" class="mono" fill="var(--ink)">{v:.2f}</text>')
    o.append('</svg>'); return "\n".join(o)


def data_fig(runs, hatch_id):
    """Which simulations trained the student and which test it; the last row (student MD) sits under a rule."""
    W, L, BW, T, rh = 940, 170, 260, 34, 40; H = T + rh * len(runs) + 10
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" style="min-width:760px;display:block" role="img" aria-label="Which simulation data was used for training and which for testing">',
         f'<defs><pattern id="{hatch_id}" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
         '<rect width="7" height="7" fill="var(--panel)"/><line x1="0" y1="0" x2="0" y2="7" stroke="var(--ink)" stroke-width="2.4"/></pattern></defs>']
    o.append('<text x="0" y="16" font-size="11.5" class="mono" fill="var(--muted)">SIMULATION</text>')
    o.append(f'<text x="{L}" y="16" font-size="11.5" class="mono" fill="var(--muted)">LENGTH (bars not to scale)</text>')
    o.append(f'<text x="{L+BW+16}" y="16" font-size="11.5" class="mono" fill="var(--muted)">HOW IT WAS USED</text>')
    fills = {"train": 'fill="var(--train)"', "test": f'fill="url(#{hatch_id})" stroke="var(--ink)" stroke-width="1.2"', "stu": 'fill="var(--stu)"'}
    for k, (lab, ln, segs, use) in enumerate(runs):
        y = T + rh * k
        if k == len(runs) - 1:
            o.append(f'<line x1="0" y1="{y-8}" x2="{W}" y2="{y-8}" stroke="var(--line)"/>')
        o.append(f'<text x="0" y="{y+16}" font-size="13" fill="var(--ink)">{lab}</text>')
        x = L
        for frac, kind in segs:
            w = BW * frac
            o.append(f'<rect x="{x:.1f}" y="{y+2}" width="{w-2:.1f}" height="20" rx="4" {fills[kind]}/>')
            x += w
        o.append(f'<text x="{L+6}" y="{y+16}" font-size="11.5" fill="var(--panel)" font-weight="600">{ln}</text>' if segs[0][1] != "test"
                 else f'<text x="{L+6}" y="{y+16}" font-size="11.5" fill="var(--ink)" font-weight="600" paint-order="stroke" stroke="var(--panel)" stroke-width="3">{ln}</text>')
        o.append(f'<text x="{L+BW+16}" y="{y+16}" font-size="12.5" fill="var(--ink)">{use}</text>')
    o.append('</svg>'); return "\n".join(o)


# ---------------------------------------------------------------- 3D views: box and molecules as PDB strings
def system_pdbs(path, elements, radii, resname):
    """Box PDB (molecules whole, centres inside the box) and one centred example per molecule type."""
    L = open(path).read().splitlines()
    lo, hi = [float(x) for x in L[5].split()[:2]]
    natoms = int(L[2].split()[0])
    i = L.index("Atoms # atomic") + 2
    A = sorted((int(p[0]), elements[int(p[1])], float(p[2]), float(p[3]), float(p[4])) for p in (l.split() for l in L[i:i + natoms]))
    sym = np.array([a[1] for a in A]); pos = np.array([a[2:5] for a in A]) - lo; box = hi - lo
    d = pos[:, None, :] - pos[None, :, :]; d -= box * np.round(d / box); r = np.sqrt((d ** 2).sum(-1))
    R = np.array([radii[s] for s in sym]); bond = (r < 1.2 * (R[:, None] + R[None, :])) & (r > 0.1)
    par = list(range(len(A)))

    def fnd(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    for a, b in zip(*np.where(np.triu(bond))):
        par[fnd(a)] = fnd(b)
    mol = collections.defaultdict(list)
    for k in range(len(A)):
        mol[fnd(k)].append(k)
    lines, examples, counts, n = [], {}, collections.Counter(), 0
    for resi, ix in enumerate(sorted(mol.values(), key=min), 1):
        ix = sorted(ix); resn = resname(collections.Counter(sym[ix])); counts[resn] += 1
        P = {ix[0]: pos[ix[0]]}; q = [ix[0]]
        while q:   # unwrap the molecule by walking its bonds
            a = q.pop()
            for b in np.where(bond[a])[0]:
                if b not in P:
                    dd = pos[b] - pos[a]; dd -= box * np.round(dd / box); P[b] = P[a] + dd; q.append(b)
        cen = np.mean([P[k] for k in ix], 0); shift = -box * np.floor(cen / box)
        for k in ix:
            n += 1; x, y, z = P[k] + shift
            lines.append(f"HETATM{n:5d} {sym[k]:>2s}   {resn} A{resi:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {sym[k]:>2s}")
        if resn not in examples:
            X = np.array([P[k] for k in ix]); X -= X.mean(0)
            w, V = np.linalg.eigh(X.T @ X); X = X @ V[:, ::-1]   # flattest direction along the view axis
            examples[resn] = "\n".join(f"HETATM{j:5d} {sym[k]:>2s}   {resn} A   1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {sym[k]:>2s}"
                                       for j, (k, (x, y, z)) in enumerate(zip(ix, X.tolist()), 1)) + "\nEND\n"
    return "\n".join(lines) + "\nEND\n", examples, float(box), dict(counts)


# ---------------------------------------------------------------- System 1: CPD + N-(p-tolyl)maleimide
def cpd_parts():
    A = json.load(open(HERE / "data/acc.json")); R = json.load(open(HERE / "data/rdf.json")); I = A["ind"]
    p = {}
    p["CPD_PARITY"] = parity_pair(I, "independent 1 ns UMA run", 6.5, (-1, 18), [0, 5, 10, 15])
    p["CPD_PARITY_CAP"] = (
        f"Test data: {I['frames']} snapshots, one every 5 ps, from the independent 1 ns UMA run at 300 K and 10 kbar (never used in training). "
        f"For each snapshot, UMA and the student compute forces and stress on exactly the same structure. "
        f"Left: 2,500 randomly chosen force components; typical forces are about {I['force_rms_true']:.1f} eV/Å, so the error is about "
        f"{100*I['force_mae_meV']/1000/I['force_rms_true']:.1f}%. Right: the pressure of each snapshot from the interatomic forces "
        f"(the virial part, without the kinetic term); the point near 17 kbar is the run's first frame, before it relaxed. "
        f"On average the student's pressure is {I['p_bias']:.0f} bar higher than UMA's.")
    p["CPD_SHEAR"] = shear_fig(A["shear"], -8, 6, [-8, -6, -4, -2, 0, 2, 4, 6])
    um, sm = A["shear"]["uma_mean"], A["shear"]["student_mean"]
    p["CPD_SHEAR_CAP"] = (
        f"The last 10 ps of a 70 ps UMA shear run (10¹⁰ s⁻¹ at 10 kbar), which the student never trained on. The student did not run a shear simulation here: it computed the stress on the same sheared structures UMA produced. Points are snapshots 0.1 ps apart; "
        f"the swings are thermal fluctuations. The student's shear stress follows UMA's snapshot by snapshot (correlation {A['shear']['corr']:.3f}). "
        f"Averaged over the window, UMA gives {fmt(um/1000,2)} kbar and the student {fmt(sm/1000,2)} kbar: the student underestimates the shear stress by "
        f"{100*(1-sm/um):.1f}%. Virial part of the stress, as in the pressure plot above.")
    p["CPD_RDF"] = rdf_fig(R, [("C-C", "C–C", (1, 6)), ("O-H", "O–H", (1.5, 8)), ("N-H", "N–H", (1.5, 8)), ("O-O", "O–O", (2, 8))])
    p["CPD_RDF_CAP"] = (
        "Radial distribution functions at 300 K and 10 kbar. UMA: one 1 ns run (500–1000 ps). Student: the same trained model run twice for 1 ns of NPT (no shear) in LAMMPS, from the same starting structure but with different random starting velocities (100–1000 ps of each). "
        "The curves overlap except for O–O contacts at 2.7–3.4 Å, where the difference is about 1.5× the run-to-run noise (only 80 of the 1,360 atoms are O).")
    p["CPD_DENSITY"] = density_fig([("UMA 1 ns run (test)", 1.35716, 0.00044, "--uma"), ("UMA 105 ps run (training)", 1.35849, 0.00064, "--uma"),
                                    ("Student, run 1", 1.35548, 0.00086, "--stu"), ("Student, run 2", 1.35746, 0.00061, "--stu")], 1.353, 1.361, 0.001)
    p["CPD_DENSITY_CAP"] = (
        "NPT at 300 K and 10 kbar; points are run averages, bars ± one standard error. Student runs 1 and 2 are NPT without shear; they use the same trained model and starting structure; only the random starting velocities differ, so the 0.15% gap between them "
        "is sampling noise. The comparison is the mean of the two student runs against the independent 1 ns UMA run: 1.3565 vs 1.3572 g/cm³ (−0.05%). "
        "The 105 ps UMA run, which supplied training data, is shown only to give UMA's own run-to-run spread.")
    p["CPD_SPEED"] = speed_fig([("UMA, 8 GPUs", 2.45, "--uma"), ("Student, 1 GPU", 5.80, "--stu")], 6.5)
    p["CPD_SPEED_CAP"] = (
        "Production runs in LAMMPS on NVIDIA H200 GPUs (1,360 atoms). The student on 1 GPU is 2.4× faster than UMA on 8. "
        "UMA gains little from extra GPUs at this size (8 GPUs run it only 2.1× faster than 1), so on equal hardware the gap is larger: "
        f"in a size benchmark on 1 GPU each, the student ran {STU_CPD_1GPU_SPS} steps/s and UMA {UMA_CPD_1GPU_SPS} (about {STU_CPD_1GPU_SPS/UMA_CPD_1GPU_SPS:.0f}×).")
    p["CPD_DATAFIG"] = data_fig([
        ("UMA, 10 kbar", "1 ns", [(1.0, "test")], "Test only: forces and pressure (201 snapshots), structure, density"),
        ("UMA, 10 kbar", "105 ps", [(1.0, "train")], "Training: 2,000 snapshots + 2,000 perturbed copies"),
        ("UMA, 5 kbar", "25 ps", [(1.0, "train")], "Training: 501 + 500"),
        ("UMA, 15 kbar", "25 ps", [(1.0, "train")], "Training: 501 + 500"),
        ("UMA, shear 10¹⁰ s⁻¹", "70 ps", [(60/70, "train"), (10/70, "test")], "Training: 0–60 ps (1,201 + 1,200). Test: 60–70 ps (100 snapshots)"),
        ("Student MD, 10 kbar", "1 ns × 2", [(1.0, "stu")], "NPT, no shear; 2 runs, different starting velocities; vs the 1 ns UMA run"),
    ], "hatch-cpd")
    pdb = json.load(open(HERE / "data/cpd_pdb.json"))
    return p, {"key": "cpd", "boxL": 23.095, "box": pdb["BOX_PDB"],
               "mols": [{"resn": "CPD", "color": "--cpd", "pdb": pdb["CPD_PDB"], "zoom": 1.5},
                        {"resn": "TMI", "color": "--tmi", "pdb": pdb["TMI_PDB"], "zoom": 1.15}]}


# ---------------------------------------------------------------- System 2: anthracene + maleic anhydride
def antma_parts(path=HERE / "data/antma.json"):
    D = json.load(open(path)); I = D["ind"]; S = D["shear"]; dn = D["density"]
    p = {}
    plo, phi = nice_range([v for pr in I["pressure"] for v in pr], 5000)
    p_lim = (plo / 1000, phi / 1000)
    p_ticks = list(range(int(p_lim[0]), int(p_lim[1]) + 1, 5 if p_lim[1] - p_lim[0] <= 25 else 10))
    f_lim = float(np.ceil(max(abs(v) for pr in I["force"] for v in pr) + 0.3))
    p["ANTMA_PARITY"] = parity_pair(I, "independent 1 ns UMA production run", f_lim, p_lim, p_ticks)
    p["ANTMA_PARITY_CAP"] = (
        f"Test data: {I['frames']} snapshots, one every 5 ps, from the independent 1 ns UMA production run at 400 K and 25 kbar (never used in training; "
        f"the training runs started from its last frame). For each snapshot, UMA and the student compute forces and stress on exactly the same structure. "
        f"Left: 2,500 randomly chosen force components; typical forces are about {I['force_rms_true']:.1f} eV/Å, so the error is about "
        f"{100*I['force_mae_meV']/1000/I['force_rms_true']:.1f}%. Right: the pressure of each snapshot from the interatomic forces "
        f"(the virial part, without the kinetic term). On average the student's pressure is {I['p_bias']:.0f} bar higher than UMA's, "
        f"{100*I['p_bias']/25000:.1f}% of the 25 kbar target.")
    slo, shi = nice_range(S["uma"] + S["student"], 2000)
    p["ANTMA_SHEAR"] = shear_fig(S, slo / 1000, shi / 1000, list(range(int(slo / 1000), int(shi / 1000) + 1, 2)))
    um, sm = S["uma_mean"], S["student_mean"]
    p["ANTMA_SHEAR_CAP"] = (
        f"The last 10 ps of a 70 ps UMA shear run (10¹⁰ s⁻¹ at 25 kbar and 400 K), which the student never trained on. As for System 1, the student computed the stress on the sheared structures UMA produced. Points are snapshots 0.1 ps apart. "
        f"The student's shear stress follows UMA's snapshot by snapshot (correlation {S['corr']:.3f}). "
        f"Averaged over the window, UMA gives {fmt(um/1000,2)} kbar and the student {fmt(sm/1000,2)} kbar: the student "
        f"{'underestimates' if abs(sm) < abs(um) else 'overestimates'} the shear stress by {100*abs(1-sm/um):.1f}%. Virial part of the stress.")
    R = D["rdf"]
    p["ANTMA_RDF"] = rdf_fig(R, [("C-C", "C–C", (1, 6)), ("C-O", "C–O", (1, 6)), ("O-H", "O–H", (1.5, 8)), ("O-O", "O–O", (2, 8))])
    p["ANTMA_RDF_CAP"] = (
        f"Radial distribution functions at 400 K and 25 kbar. UMA: the 1 ns production run (500–1000 ps, {R['n_uma']} snapshots 5 ps apart). "
        f"Student: two 1 ns NPT runs (no shear) in LAMMPS from the production run's last frame, with different random starting velocities "
        f"(100–1000 ps of each, {R['n_student']} snapshots in all). O atoms belong to maleic anhydride only (120 of the 1,320 atoms).")
    rows = [("UMA 1 ns run (test)", *dn["uma_prod"], "--uma"), ("UMA 105 ps run (training)", *dn["uma_teacher_105ps"], "--uma"),
            ("Student, run 1", *dn["student_r1"], "--stu"), ("Student, run 2", *dn["student_r2"], "--stu")]
    lo, hi = nice_range([v - e for _, v, e, _ in rows] + [v + e for _, v, e, _ in rows], 0.002, 0.0005)
    p["ANTMA_DENSITY"] = density_fig(rows, lo, hi, 0.001)
    smean = (dn["student_r1"][0] + dn["student_r2"][0]) / 2; u = dn["uma_prod"][0]
    p["ANTMA_DENSITY_CAP"] = (
        f"NPT at 400 K and 25 kbar; points are averages over 100–1000 ps (105 ps run: 20–105 ps), bars ± one standard error. "
        f"The two student runs differ only in their random starting velocities. The comparison is their mean against the independent 1 ns UMA run: "
        f"{smean:.4f} vs {u:.4f} g/cm³ ({fmt(100*(smean/u-1),2)}%), in line with the student's slightly high pressure above. "
        f"The 105 ps UMA run, which supplied training data, shows UMA's own run-to-run spread.")
    sv = float(np.mean(D["speed"]["student_1gpu"])); uv = D["speed"]["uma_8gpu"]
    p["ANTMA_SPEED"] = speed_fig([("UMA, 8 GPUs", uv, "--uma"), ("Student, 1 GPU", sv, "--stu")], 2 * np.ceil((max(sv, uv) + 0.6) / 2))
    p["ANTMA_SPEEDUP"] = f"{sv/uv:.1f}×"
    p["ANTMA_SAMEGPU"] = f"{STU_ANTMA_1GPU_SPS/UMA_CPD_1GPU_SPS:.1f}×"
    p["ANTMA_SPEED_CAP"] = (
        f"Production runs in LAMMPS on NVIDIA H200 GPUs (1,320 atoms); student: mean of its two runs. "
        f"The student on 1 GPU is {sv/uv:.1f}× faster than UMA on 8. On equal hardware the gap is larger: in a size benchmark "
        f"on 1 GPU, the student ran {STU_ANTMA_1GPU_SPS} steps/s; UMA on 1 GPU was benchmarked only on System 1 "
        f"({UMA_CPD_1GPU_SPS} steps/s at 1,360 atoms), so the student is about {STU_ANTMA_1GPU_SPS/UMA_CPD_1GPU_SPS:.1f}× faster.")
    p["ANTMA_DATAFIG"] = data_fig([
        ("UMA, 25 kbar", "1 ns", [(1.0, "test")], "Test only: forces and pressure (201 snapshots), structure, density"),
        ("UMA, 25 kbar", "105 ps", [(1.0, "train")], "Training: 2,000 snapshots + 2,000 perturbed copies"),
        ("UMA, 15 kbar", "25 ps", [(1.0, "train")], "Training: 501 + 500"),
        ("UMA, 35 kbar", "25 ps", [(1.0, "train")], "Training: 501 + 500"),
        ("UMA, shear 10¹⁰ s⁻¹", "70 ps", [(60/70, "train"), (10/70, "test")], "Training: 0–60 ps (1,201 + 1,200). Test: 60–70 ps (100 snapshots)"),
        ("Student MD, 25 kbar", "1 ns × 2", [(1.0, "stu")], "NPT, no shear; 2 runs, different starting velocities; vs the 1 ns UMA run"),
    ], "hatch-antma")
    box, ex, L, counts = system_pdbs(ANTMA_DATA, {1: "C", 2: "H", 3: "O"}, {"C": .76, "H": .31, "O": .66},
                                     lambda c: "MAN" if c["O"] else "ANT")
    assert counts == {"ANT": 40, "MAN": 40}, counts
    return p, {"key": "antma", "boxL": L, "box": box,
               "mols": [{"resn": "ANT", "color": "--ant", "pdb": ex["ANT"], "zoom": 1.2},
                        {"resn": "MAN", "color": "--man", "pdb": ex["MAN"], "zoom": 1.5}]}


# ---------------------------------------------------------------- Speed vs system size (1-GPU benchmarks)
def scaling_fig(series):
    """Log-log ns/day vs atoms. series: (label, [(atoms, ns/day)], colour var, dashed, marker 'o'|'s'|'oo' (hollow))."""
    W, H, L, T, Rr, B = 900, 400, 70, 14, 720, 350
    x0, x1, y0, y1 = np.log10(1000), np.log10(100000), np.log10(0.1), np.log10(10)
    X = lambda v: L + (np.log10(v) - x0) / (x1 - x0) * (Rr - L); Y = lambda v: B - (np.log10(v) - y0) / (y1 - y0) * (B - T)
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" style="min-width:640px" role="img" aria-label="Simulation speed against number of atoms, student and UMA">']
    xt = [1000, 3000, 10000, 30000, 100000]; yt = [0.1, 0.3, 1, 3, 10]
    for v in xt:
        o.append(f'<line x1="{X(v):.1f}" y1="{T}" x2="{X(v):.1f}" y2="{B}" stroke="var(--line)"/>')
        o.append(f'<text x="{X(v):.1f}" y="{B+16}" font-size="11.5" text-anchor="middle" fill="var(--muted)">{v:,}</text>')
    for v in yt:
        o.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{Rr}" y2="{Y(v):.1f}" stroke="var(--line)"/>')
        o.append(f'<text x="{L-6}" y="{Y(v)+4:.1f}" font-size="11.5" text-anchor="end" fill="var(--muted)">{v:g}</text>')
    o.append(f'<text x="{(L+Rr)/2:.1f}" y="{B+38}" font-size="12.5" text-anchor="middle" fill="var(--muted)">atoms in the box (log scale)</text>')
    o.append(f'<text transform="translate({L-44},{(T+B)/2:.1f}) rotate(-90)" font-size="12.5" text-anchor="middle" fill="var(--muted)">ns of MD per day (log scale)</text>')
    for lab, pts, c, dash, mk, (dx, dy, anc) in series:
        pl = " ".join(f"{X(n):.1f},{Y(v):.1f}" for n, v in pts); da = ' stroke-dasharray="6 4"' if dash else ""
        o.append(f'<polyline points="{pl}" fill="none" stroke="var({c})" stroke-width="2"{da} stroke-linejoin="round"/>')
        for n, v in pts:
            if mk == "s":
                o.append(f'<rect x="{X(n)-4.5:.1f}" y="{Y(v)-4.5:.1f}" width="9" height="9" fill="var({c})" stroke="var(--panel)" stroke-width="1.5"/>')
            else:
                fill = "var(--panel)" if mk == "oo" else f"var({c})"
                o.append(f'<circle cx="{X(n):.1f}" cy="{Y(v):.1f}" r="{5 if mk == "oo" else 4.5}" fill="{fill}" stroke="var({c})" stroke-width="{2 if mk == "oo" else 1.5}"/>')
        n, v = pts[-1]
        o.append(f'<text x="{X(n)+dx:.1f}" y="{Y(v)+dy:.1f}" font-size="12" text-anchor="{anc}" fill="var(--ink)">{lab}</text>')
    return o, X, Y


def scaling_parts(path=HERE / "data/scaling.json"):
    D = json.load(open(path)); reps = D["reps"]
    mult = [int(np.prod([int(k) for k in r.split("x")])) for r in reps]
    S1, S2, U = D["student"]["sys1"], D["student"]["sys2"], D["uma_sys1"]
    ns = lambda sps: sps * NS_PER_DAY

    def auto(S):   # production --nblist auto: minimage up to 4,000 atoms, cell above
        return [(S["base"] * m, S["minimage" if S["base"] * m <= 4000 else "cell"]["sps"][i]) for i, m in enumerate(mult)]
    a1, a2 = auto(S1), auto(S2)
    u1 = [(1360 * m, v) for m, v in zip(mult, U["gpu1"]) if v]; u8 = [(1360 * m, v) for m, v in zip(mult, U["gpu8"]) if v]
    o, X, Y = scaling_fig([
        ("UMA, 8 GPUs", [(n, ns(v)) for n, v in u8], "--uma", False, "s", (0, 22, "middle")),
        ("UMA, 1 GPU", [(n, ns(v)) for n, v in u1], "--uma", True, "s", (-14, 22, "middle")),
        ("Student, 1 GPU", [(n, ns(v)) for n, v in a2], "--stu", False, "o", (12, 4, "start")),
    ])
    for n, v in a1:   # System 1 student: hollow circles on top of System 2's line
        o.append(f'<circle cx="{X(n):.1f}" cy="{Y(ns(v)):.1f}" r="7" fill="none" stroke="var(--stu)" stroke-width="1.5"/>')
    n, v = u1[-1]; xo = X(1360 * mult[3]); yo = Y(ns(v))   # UMA on 1 GPU fails at the next size
    o.append(f'<line x1="{X(n):.1f}" y1="{yo:.1f}" x2="{xo - 6:.1f}" y2="{yo:.1f}" stroke="var(--uma)" stroke-width="1.5" stroke-dasharray="2 3"/>')
    o.append(f'<text x="{xo:.1f}" y="{yo + 5.5:.1f}" font-size="17" text-anchor="middle" fill="var(--uma)">×</text>')
    o.append(f'<text x="{xo:.1f}" y="{yo + 22:.1f}" font-size="11.5" text-anchor="middle" fill="var(--muted)">UMA, 1 GPU: out of memory at {1360 * mult[3]:,} atoms</text>')
    o.append('</svg>')
    p = {"SCALING_FIG": "\n".join(o)}
    p["SCALING_CAP"] = (
        "Student: the System 2 model, with the neighbour-list method production uses (all-pairs up to 4,000 atoms, cell list above). "
        "Hollow rings: the System 1 student, which lies on the same line. UMA: benchmarked on the System 1 box only. "
        "Each point is a 1.5 ps NPT run at the system's production temperature and pressure, timed after the first 0.25 ps (JIT compilation). "
        "Boxes are the 1 ns UMA run's last frame replicated 1×1×1, 3×1×1, 2×2×2, 3×3×3 and 4×4×4.")

    # table: System 2 student, both methods, vs UMA at the same replication
    rows = []
    days = lambda d: f"{d:.1f}" if d < 10 else f"{d:,.0f}"
    for i, m in enumerate(mult):
        n = S2["base"] * m
        mi, ce = S2["minimage"]["sps"][i], S2["cell"]["sps"][i]
        best = max(v for v in (mi, ce) if v); used = mi if n <= 4000 else ce
        mib = S2["cell"]["mib"][i] if n > 4000 else S2["minimage"]["mib"][i]
        cell = lambda v: (f"<b>{v:.1f}</b>" if v == best else f"{v:.1f}") if v else "—"
        r1 = f"{used / U['gpu1'][i]:.1f}×" if U["gpu1"][i] else ("out of memory" if i == 3 else "—")
        r8 = f"{used / U['gpu8'][i]:.1f}×" if U["gpu8"][i] else "—"
        rows.append(f"<tr><td>{n:,}</td><td>{reps[i].replace('x', '×')}</td><td>{cell(mi)}</td><td>{cell(ce)}</td>"
                    f"<td>{ns(used):.2f}</td><td>{days(20 / ns(used))}</td><td>{mib / 1024:.1f}</td><td>{r1}</td><td>{r8}</td></tr>")
    p["SCALING_TABLE"] = (
        '<table class="data"><thead><tr><th>Atoms</th><th>Box</th><th>All-pairs<br>steps/s</th><th>Cell list<br>steps/s</th>'
        '<th>ns/day</th><th>Days for<br>20 ns</th><th>GPU memory<br>(GB)</th><th>vs UMA<br>1 GPU</th><th>vs UMA<br>8 GPUs</th></tr></thead><tbody>'
        + "".join(rows) + "</tbody></table>")
    p["SCALING_TABLE_CAP"] = (
        "System 2 student on one H200. Bold: the faster neighbour-list method at each size; ns/day, days for 20 ns, memory and the UMA ratios use the "
        "method production picks (all-pairs up to 4,000 atoms, cell list above). The 4×4×4 all-pairs run was skipped: its all-pairs arrays would need about 250 GB. "
        "UMA ratios compare with UMA on the System 1 box at the same replication (1,360 atoms per copy, 3% more than System 2). "
        f"The System 1 student runs within 3% of these speeds at every size.")
    f2 = D["fit"]["sys2"]
    p["SCALING_EXP_CELL"] = f"{f2['cell_ge10k']:.2f}"; p["SCALING_EXP_MIN"] = f"{f2['minimage_ge10k']:.2f}"
    return p


# ---------------------------------------------------------------- System 1 size check: 1,360 vs 36,720 atoms
def line_fig(series, xr, yr, xt, yt, xdec, ydec, xlab, ylab, aria, hlines=(), shade_from=None):
    """series: (points, colour var, width, dash or None); hlines: (y, colour var, dash, label)."""
    W, H, L, T, Rr, B = 440, 330, 66, 14, 424, 278
    X = lambda v: L + (v - xr[0]) / (xr[1] - xr[0]) * (Rr - L); Y = lambda v: B - (v - yr[0]) / (yr[1] - yr[0]) * (B - T)
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" style="min-width:360px" role="img" aria-label="{aria}">']
    if shade_from is not None:
        o.append(f'<rect x="{X(shade_from):.1f}" y="{T}" width="{Rr - X(shade_from):.1f}" height="{B - T}" fill="var(--soft)"/>')
    axes(o, X, Y, xt, yt, xdec, ydec, xlab, ylab, L, T, Rr, B)
    for y, c, dash, lab in hlines:
        o.append(f'<line x1="{L}" y1="{Y(y):.1f}" x2="{Rr}" y2="{Y(y):.1f}" stroke="var({c})" stroke-width="1.5" stroke-dasharray="{dash}"/>')
    for pts, c, w, dash in series:
        pl = " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in pts); da = f' stroke-dasharray="{dash}"' if dash else ""
        o.append(f'<polyline points="{pl}" fill="none" stroke="var({c})" stroke-width="{w}"{da} stroke-linejoin="round"/>')
    o.append('</svg>'); return "\n".join(o)


def sizecheck_parts(path=HERE / "data/sizecheck.json"):
    D = json.load(open(path)); S = D["summary"]; npt, sh, sp, ref = S["npt"], S["shear"], S["speed"], S["shear_check_ref"]
    small, big = "--tmi", "--stu"
    p = {}
    p["SZ_NPT"] = line_fig(
        [(D["npt_trace"]["1x1x1"], small, 1.2, None), (D["npt_trace"]["3x3x3"], big, 2, None)],
        (0, 200), (1.330, 1.375), [0, 50, 100, 150, 200], [1.33, 1.34, 1.35, 1.36, 1.37], 0, 2,
        "time (ps)", "density (g/cm³)", "NPT density over time, 1,360 and 36,720 atoms",
        hlines=[(1.35716, "--uma", "5 3", "UMA, 1 ns run")])
    g1 = [(a, b) for a, b, _ in D["shear_bins"]["1x1x1"]]; g3 = [(a, b) for a, b, _ in D["shear_bins"]["3x3x3"]]
    p["SZ_SHEAR"] = line_fig(
        [(g1, small, 1.6, None), (g3, big, 2.2, None)],
        (0, 0.6), (0, 2000), [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [0, 500, 1000, 1500, 2000], 1, 0,
        "shear strain", "shear stress −Pxy (bar)", "Shear stress against strain at 1e9 per second, 1,360 and 36,720 atoms",
        hlines=[(ref["uma_mean_1e9"]["tau_bar"], "--uma", "5 3", "UMA, 1,360 atoms"),
                (ref["student_mean_1e9"]["tau_bar"], "--muted", "2 3", "student, earlier 1,360-atom runs")],
        shade_from=0.2)
    a, b = npt["1x1x1"], npt["3x3x3"]; s1, s3 = sh["1x1x1"], sh["3x3x3"]; u, st = ref["uma_mean_1e9"], ref["student_mean_1e9"]
    pct = lambda x, y, d=2: ("+" if y > x else "") + fmt(100 * (y / x - 1), d) + "%"
    z = (s3["tau_bar"] - s1["tau_bar"]) / np.hypot(s1["tau_sem"], s3["tau_sem"])
    zu = (s3["tau_bar"] - u["tau_bar"]) / np.hypot(u["tau_sem"], s3["tau_sem"])
    rows = [
        ("NPT density (g/cm³)", f"{a['density']:.4f} ± {a['density_sem']:.4f}", f"{b['density']:.4f} ± {b['density_sem']:.4f}", pct(a["density"], b["density"])),
        ("NPT pressure (bar)", f"{a['press_bar']:,.0f} ± {a['press_sem']:.0f}", f"{b['press_bar']:,.0f} ± {b['press_sem']:.0f}", "target 10,000"),
        ("Shear-stress noise, NPT (bar)", f"{a['offdiag_std_bar']:,.0f}", f"{b['offdiag_std_bar']:,.0f}", f"{npt['fluct_ratio']:.1f}× lower (5.2× if fully independent)"),
        ("Flow stress at 10⁹ s⁻¹ (bar)", f"{s1['tau_bar']:,.0f} ± {s1['tau_sem']:.0f}", f"{s3['tau_bar']:,.0f} ± {s3['tau_sem']:.0f}", f"{pct(s1['tau_bar'], s3['tau_bar'], 0)} ({abs(z):.1f}σ, within noise)"),
        ("Density under shear (g/cm³)", f"{s1['density']:.4f} ± {s1['density_sem']:.4f}", f"{s3['density']:.4f} ± {s3['density_sem']:.4f}", pct(s1["density"], s3["density"])),
        ("Speed, NPT / shear (ns/day)", f"{sp['npt_1x1x1']['ns_per_day']:.2f} / {sp['shear_1e9_1x1x1']['ns_per_day']:.2f}",
         f"{sp['npt_3x3x3']['ns_per_day']:.2f} / {sp['shear_1e9_3x3x3']['ns_per_day']:.2f}", f"{sp['npt_1x1x1']['ns_per_day'] / sp['npt_3x3x3']['ns_per_day']:.0f}× slower for 27× the atoms"),
    ]
    p["SZ_TABLE"] = ('<table class="data"><thead><tr><th>Quantity</th><th>1,360 atoms</th><th>36,720 atoms</th><th>36,720 vs 1,360</th></tr></thead><tbody>'
                     + "".join(f"<tr><td>{q}</td><td>{x}</td><td>{y}</td><td>{d}</td></tr>" for q, x, y, d in rows) + "</tbody></table>")
    p["SZ_TABLE_CAP"] = (
        "NPT: averages over 100–200 ps; ± one standard error from 5 blocks. Flow stress and density under shear: averages over strain 0.2–0.6. "
        "Shear-stress noise: the standard deviation of the three off-diagonal stresses. Averaging 27 independent copies would cut it by √27 = 5.2×; "
        f"the measured {npt['fluct_ratio']:.1f}× means the copies are close to independent. "
        f"For reference, UMA at 1,360 atoms gives {u['tau_bar']:,.0f} ± {u['tau_sem']:.0f} bar (2 runs) and the student's earlier 1,360-atom runs "
        f"{st['tau_bar']:,.0f} ± {st['tau_sem']:.0f} bar (3 runs); neither had the 200 ps NPT stage first.")
    p["SZ_FIG_CAP"] = (
        "Left: NPT at 300 K and 10 kbar after replicating the end of the UMA 10 kbar run, with new random velocities. "
        "Right: simple shear at 10⁹ s⁻¹ started from the end of the NPT run, averaged in strain bins of 0.025; the shaded region (strain ≥ 0.2) gives the flow stress. "
        "The large box starts as 27 identical copies of the small one; they decorrelate as the atoms move.")
    p["SZ_TAU_UMA_GAP"] = f"{100 * (1 - s3['tau_bar'] / u['tau_bar']):.0f}%"
    p["SZ_TAU_UMA_Z"] = f"{abs(zu):.1f}"
    return p


def main():
    s = (HERE / "template.html").read_text(encoding="utf-8")
    parts = {k: (HERE / f"svg/{k.lower()}.svg").read_text(encoding="utf-8") for k in ("DIAGRAM", "ARCH", "PAINN", "UMA")}
    antma_json, out = (Path(sys.argv[1]), Path(sys.argv[2])) if len(sys.argv) > 2 else (HERE / "data/antma.json", OUT)
    p1, sys1 = cpd_parts(); p2, sys2 = antma_parts(antma_json)
    parts.update(p1); parts.update(p2); parts.update(scaling_parts()); parts.update(sizecheck_parts())
    parts["SYSTEMS_JSON"] = json.dumps([sys1, sys2])
    for k, v in parts.items():
        assert s.count("{{" + k + "}}") >= 1, k
        s = s.replace("{{" + k + "}}", v)
    assert "{{" not in s, s[s.index("{{"):s.index("{{") + 40]
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(s)
    print(f"wrote {out} ({len(s):,} bytes)")


if __name__ == "__main__":
    main()
