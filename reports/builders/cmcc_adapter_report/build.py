"""Build reports/cmcc_adapter_force_modified.html from the adapter result files.

    python build.py OLD_DIR NEW_DIR [OUT_HTML]

OLD_DIR: pair_NN.extxyz of the first run (constant internal force, no shear projection).
NEW_DIR: pair_NN.extxyz of the rerun (shear / relative rotations / net force re-projected every step).
Each file holds: the annotated MD pair (environment_forces, lammps_forces, info), the forced
reactant and the forced TS (reference atom order, source_row = MD row).
"""
import html
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read

from MartiniFuncs.chemistry.anthracene_ma.build import reference_structure
from MartiniFuncs.reactions.force_modified import (forming_bonds, internal_values_and_derivatives,
                                                   pair_internal_coordinates)

KCAL = 23.060548
HERE = Path(__file__).resolve().parent
OLD, NEW = Path(sys.argv[1]), Path(sys.argv[2])
OUT = Path(sys.argv[3]) if len(sys.argv) > 3 else HERE.parents[1] / "cmcc_adapter_force_modified.html"

ts = reference_structure("transition_state")
roles = np.asarray(ts.arrays["pair_role"]).astype(str)
symbols = np.array(ts.get_chemical_symbols())
A, B = roles == "ANT", roles == "MA"
forming = forming_bonds(ts, role_labels=("ANT", "MA"))
ant_c = [p if roles[p] == "ANT" else q for p, q in forming]
ma_c = [q if roles[p] == "ANT" else p for p, q in forming]
ant_heavy = np.flatnonzero(A & (symbols == "C"))
specs = pair_internal_coordinates(ts, role_labels=("ANT", "MA"))
kind = np.array(["inter" if len(s) == 2 and roles[s[0]] != roles[s[1]] else {2: "bond", 3: "angle", 4: "dihedral"}[len(s)]
                 for s in specs])


def placement(x):
    """Height of MA's C=C above the anthracene plane and its lateral offset from the middle ring (A)."""
    c = x[ant_heavy]
    n = np.linalg.svd(c - c.mean(0))[2][2]
    d = x[ma_c].mean(0) - x[ant_c].mean(0)
    h = float(abs(d @ n))
    return h, float(np.linalg.norm(d - (d @ n) * n))


def relative(x, F, m):
    """Squeeze (along the line of centres; < 0 pushes together) and shear magnitude of F (eV/A)."""
    ma, mb = m[A].sum(), m[B].sum()
    ca = (m[A, None] * x[A]).sum(0) / ma
    cb = (m[B, None] * x[B]).sum(0) / mb
    u = (cb - ca) / np.linalg.norm(cb - ca)
    f = (ma * F[B].sum(0) - mb * F[A].sum(0)) / (ma + mb)
    s = float(f @ u)
    return s, float(np.linalg.norm(f - s * u)), float(np.linalg.norm(cb - ca))


def load(directory):
    out = {}
    for path in sorted(directory.glob("pair_[0-9][0-9].extxyz")):
        i = int(path.stem.split("_")[1])
        frame, reactant, tstate = read(path, index=":")
        order = np.asarray(reactant.arrays["source_row"])
        x_md = frame.positions[order]
        m = reactant.get_masses()
        F_ext = frame.arrays["environment_forces"][order]
        F_md = frame.arrays["lammps_forces"][order]
        info = frame.info
        sq, sh, rcom = relative(x_md, F_ext, m)
        sq_md = relative(x_md, F_md, m)[0]
        sq_int = relative(x_md, F_md - F_ext, m)[0]
        f_q = np.asarray(info["generalized_forces"], dtype=float)
        q_md = internal_values_and_derivatives(x_md, specs)[0]
        q_ts = internal_values_and_derivatives(tstate.positions, specs)[0]
        dq = q_ts - q_md
        dq[kind == "dihedral"] = (dq[kind == "dihedral"] + np.pi) % (2 * np.pi) - np.pi
        out[i] = dict(
            pair=i, frame=int(info.get("frame_index", -1)),
            plain=float(info["barrier_plain"]) * KCAL, forced=float(info["barrier_under_force"]) * KCAL,
            work=float(info["work_under_force"]) * KCAL,
            valid=bool(info.get("ts_valid")), nimag=int(info.get("ts_n_imaginary", -1)),
            lowest=float(info.get("ts_lowest_frequency", np.nan)),
            fmax_r=float(info["fmax_reactant_forced"]), fmax_ts=float(info["fmax_ts_forced"]),
            lat_md=placement(x_md)[1], lat_r=placement(reactant.positions)[1], h_r=placement(reactant.positions)[0],
            squeeze=sq, shear=sh, r_com=rcom, squeeze_md=sq_md, squeeze_int=sq_int,
            f_md_rms=float(np.sqrt((F_md ** 2).sum(1).mean())), f_ext_rms=float(np.sqrt((F_ext ** 2).sum(1).mean())),
            work_md_by_kind={k: float(f_q[kind == k] @ dq[kind == k]) * KCAL for k in ("inter", "bond", "angle", "dihedral")},
        )
    return out


old, new = load(OLD), load(NEW)
pairs = sorted(new)
dissociated = [i for i in pairs if new[i]["lat_r"] > 8 or new[i]["h_r"] > 6]
bound = [i for i in pairs if i not in dissociated]
old_slid = [i for i in pairs if i in old and old[i]["lat_r"] > old[i]["lat_md"] + 1.0]


def stats(values):
    v = np.asarray(values, dtype=float)
    return dict(mean=v.mean(), sd=v.std(), median=np.median(v), lo=v.min(), hi=v.max(), n=len(v))


S = {
    "new_plain": stats([new[i]["plain"] for i in bound]),
    "new_forced": stats([new[i]["forced"] for i in bound]),
    "new_work": stats([new[i]["work"] for i in bound]),
    "old_plain": stats([old[i]["plain"] for i in pairs if i in old]),
    "old_forced": stats([old[i]["forced"] for i in pairs if i in old]),
    "old_work": stats([old[i]["work"] for i in pairs if i in old]),
    "squeeze": stats([new[i]["squeeze"] for i in pairs]),
    "squeeze_md": stats([new[i]["squeeze_md"] for i in pairs]),
    "squeeze_int": stats([new[i]["squeeze_int"] for i in pairs]),
}
lowered = sum(new[i]["forced"] < new[i]["plain"] for i in bound)
n_valid_new = sum(new[i]["valid"] for i in pairs)
n_valid_old = sum(old[i]["valid"] for i in pairs if i in old)
inward = sum(new[i]["squeeze"] < 0 for i in pairs)
shear_s = stats([new[i]["shear"] for i in pairs])
fmd_s = stats([new[i]["f_md_rms"] for i in pairs])
fext_s = stats([new[i]["f_ext_rms"] for i in pairs])
corr = float(np.corrcoef([new[i]["squeeze"] for i in bound], [new[i]["forced"] - new[i]["plain"] for i in bound])[0, 1])
kinds = ("inter", "bond", "angle", "dihedral")
kind_label = {"inter": "ANT–MA distances (12)", "bond": "Bonds (35)", "angle": "Angles (55)", "dihedral": "Dihedrals (80)"}
work_kind = {k: stats([old[i]["work_md_by_kind"][k] for i in pairs if i in old]) for k in kinds}

# ---------------------------------------------------------------------------------------------------
# charts (inline SVG, marks placed from the data; tooltips from data-tip attributes)

W, H = 760, 300
ML, MR, MT, MB = 52, 16, 16, 40


def esc(s):
    return html.escape(str(s), quote=True)


def dot_chart(series, ymax, ylabel, ticks, clip_note, chart_id):
    """series: list of (label, css_var, {pair: value}); one column per pair."""
    pw, ph = W - ML - MR, H - MT - MB
    xs = {p: ML + (k + 0.5) * pw / len(pairs) for k, p in enumerate(pairs)}
    y = lambda v: MT + ph * (1 - min(v, ymax) / ymax)
    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="{chart_id}-t" class="chart" id="{chart_id}">']
    for t in ticks:
        parts.append(f'<line x1="{ML}" x2="{W - MR}" y1="{y(t):.1f}" y2="{y(t):.1f}" class="grid"/>'
                     f'<text x="{ML - 8}" y="{y(t) + 4:.1f}" class="tick" text-anchor="end">{t:g}</text>')
    parts.append(f'<text x="14" y="{MT + ph / 2:.0f}" class="axis-label" transform="rotate(-90 14 {MT + ph / 2:.0f})" '
                 f'text-anchor="middle">{esc(ylabel)}</text>')
    for p in pairs:
        if p % 5 == 0:
            parts.append(f'<text x="{xs[p]:.1f}" y="{H - MB + 16}" class="tick" text-anchor="middle">{p}</text>')
    parts.append(f'<text x="{ML + pw / 2:.0f}" y="{H - 6}" class="axis-label" text-anchor="middle">Pair</text>')
    for p in pairs:                                        # connector between the series of one pair
        vals = [d[p] for _, _, d in series if p in d and d[p] is not None]
        if len(vals) > 1:
            parts.append(f'<line x1="{xs[p]:.1f}" x2="{xs[p]:.1f}" y1="{y(min(vals)):.1f}" y2="{y(max(vals)):.1f}" class="conn"/>')
    for label, var, d in series:
        for p, v in d.items():
            if v is None:
                continue
            clipped = v > ymax
            tip = f"Pair {p} · {label}: {v:.2f}{' (off scale)' if clipped else ''}"
            if clipped:
                parts.append(f'<path d="M{xs[p] - 5:.1f},{MT + 7} L{xs[p]:.1f},{MT - 1} L{xs[p] + 5:.1f},{MT + 7} Z" '
                             f'style="fill:var({var})" class="mark" data-tip="{esc(tip)}"/>')
            else:
                parts.append(f'<circle cx="{xs[p]:.1f}" cy="{y(v):.1f}" r="4.5" style="fill:var({var})" class="mark" '
                             f'data-tip="{esc(tip)}"/>')
    parts.append("</svg>")
    legend = "".join(f'<span class="key"><span class="swatch" style="background:var({var})"></span>{esc(label)}</span>'
                     for label, var, _ in series)
    return f'<div class="legend">{legend}</div>' + "".join(parts) + f'<p class="caveat">{clip_note}</p>'


chart_barriers = dot_chart(
    [("Plain barrier", "--series-1", {p: new[p]["plain"] for p in bound}),
     ("Barrier under force", "--series-2", {p: new[p]["forced"] for p in bound})],
    32, "kcal/mol", [0, 8, 16, 24, 32],
    f"Rerun with re-projected force. Pairs {', '.join(map(str, dissociated))} are left out: their reactant "
    "dissociated under an outward squeeze (see below).", "barriers")

chart_slide = dot_chart(
    [("MD geometry", "--series-1", {p: new[p]["lat_md"] for p in pairs}),
     ("Forced reactant, first run", "--series-2", {p: old[p]["lat_r"] for p in pairs if p in old}),
     ("Forced reactant, rerun", "--series-3", {p: new[p]["lat_r"] for p in pairs})],
    8, "Å", [0, 2, 4, 6, 8],
    "Lateral offset of MA's C=C midpoint from the centre of anthracene's middle ring, in the anthracene plane. "
    "Triangles at the top are off scale (separated pairs; hover for the value).", "slide")

# ---------------------------------------------------------------------------------------------------
# tables


def fmt(v, d=1):
    return f"{v:.{d}f}"


rows = []
for p in pairs:
    n, o = new[p], old.get(p)
    flag = "dissociated" if p in dissociated else ""
    rows.append(
        f"<tr{' class=flag' if flag else ''}><td>{p}</td><td>{n['frame']}</td><td>{fmt(n['squeeze'], 2)}</td>"
        f"<td>{fmt(n['shear'], 2)}</td><td>{fmt(n['plain'])}</td><td>{fmt(n['forced'])}</td><td>{fmt(n['work'])}</td>"
        f"<td>{fmt(o['forced']) if o else '–'}</td><td>{fmt(n['lat_md'], 2)}</td>"
        f"<td>{fmt(o['lat_r'], 2) if o else '–'}</td><td>{fmt(n['lat_r'], 2)}</td>"
        f"<td>{'yes' if n['valid'] else 'no'} ({n['nimag']}, {n['lowest']:.0f})</td><td>{flag}</td></tr>")
pair_table = "\n".join(rows)

work_rows = "\n".join(
    f"<tr><td>{kind_label[k]}</td><td>{fmt(work_kind[k]['mean'])}</td><td>{fmt(work_kind[k]['sd'])}</td>"
    f"<td>{fmt(work_kind[k]['lo'])} to {fmt(work_kind[k]['hi'])}</td></tr>" for k in kinds)

bin_rows = []
for lo, hi, name in ((0, 3.6, "&lt; 3.6 Å"), (3.6, 4.4, "3.6–4.4 Å"), (4.4, 99, "&gt; 4.4 Å")):
    sel = [p for p in pairs if lo <= new[p]["r_com"] < hi]
    bin_rows.append(f"<tr><td>{name}</td><td>{len(sel)}</td>"
                    f"<td>{np.mean([new[p]['squeeze'] for p in sel]):+.2f}</td>"
                    f"<td>{sum(new[p]['squeeze'] > 0 for p in sel)}</td>"
                    f"<td>{np.mean([new[p]['squeeze_int'] for p in sel]):+.2f}</td></tr>")
bin_rows = "\n".join(bin_rows)

diss_rows = "\n".join(
    f"<tr><td>{p}</td><td>{new[p]['frame']}</td><td>{fmt(new[p]['squeeze'], 2)}</td><td>{fmt(new[p]['r_com'], 2)}</td>"
    f"<td>{fmt(new[p]['lat_r'], 1)}</td><td>{fmt(new[p]['forced'])}</td></tr>" for p in dissociated)


def srange(s, d=1):
    return f"{s['mean']:.{d}f} ± {s['sd']:.{d}f}"


page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Force-modified Diels–Alder barriers from MD (cmcc adapter)</title>
<style>
.viz-root {{
  color-scheme: light;
  --surface-1: #ffffff; --surface-2: #f6f6f4; --text-primary: #191919; --text-secondary: #666666;
  --grid: #e4e4e1; --rule: #d6d6d2; --flag: #fdf1e8;
  --series-1: #257de0; --series-2: #f47230; --series-3: #00b894;
}}
@media (prefers-color-scheme: dark) {{
  :root:where(:not([data-theme="light"])) .viz-root {{
    color-scheme: dark;
    --surface-1: #191919; --surface-2: #222220; --text-primary: #efefef; --text-secondary: #9c9c9c;
    --grid: #333331; --rule: #3c3c39; --flag: #3a2a20;
    --series-1: #338ced; --series-2: #e76624; --series-3: #00a888;
  }}
}}
:root[data-theme="dark"] .viz-root {{
  color-scheme: dark;
  --surface-1: #191919; --surface-2: #222220; --text-primary: #efefef; --text-secondary: #9c9c9c;
  --grid: #333331; --rule: #3c3c39; --flag: #3a2a20;
  --series-1: #338ced; --series-2: #e76624; --series-3: #00a888;
}}
body {{ margin: 0; }}
.viz-root {{ background: var(--surface-1); color: var(--text-primary);
  font: 15px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }}
main {{ max-width: 980px; margin: 0 auto; padding: 32px 24px 64px; }}
h1 {{ font-size: 1.6rem; margin: 0 0 4px; }}
h2 {{ font-size: 1.2rem; margin: 40px 0 8px; padding-top: 8px; border-top: 1px solid var(--rule); }}
h3 {{ font-size: 1rem; margin: 24px 0 6px; }}
p, li {{ max-width: 76ch; }}
.sub {{ color: var(--text-secondary); margin: 0 0 24px; }}
.tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 16px 0; }}
.tile {{ background: var(--surface-2); border-radius: 8px; padding: 12px 14px; }}
.tile .v {{ font-size: 1.6rem; font-weight: 600; }}
.tile .l {{ color: var(--text-secondary); font-size: 0.85rem; }}
table {{ border-collapse: collapse; width: 100%; font-size: 0.88rem; margin: 8px 0 16px; }}
th, td {{ text-align: right; padding: 4px 8px; border-bottom: 1px solid var(--grid); font-variant-numeric: tabular-nums; }}
th {{ color: var(--text-secondary); font-weight: 600; }}
th:first-child, td:first-child, .left {{ text-align: left; }}
tr.flag td {{ background: var(--flag); }}
.scroll {{ overflow-x: auto; }}
.chart {{ width: 100%; height: auto; display: block; }}
.chart .grid {{ stroke: var(--grid); stroke-width: 1; }}
.chart .tick, .chart .axis-label {{ fill: var(--text-secondary); font-size: 12px; }}
.chart .conn {{ stroke: var(--rule); stroke-width: 2; }}
.chart .mark {{ stroke: var(--surface-1); stroke-width: 2; cursor: default; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 16px; font-size: 0.88rem; color: var(--text-primary); margin: 8px 0 4px; }}
.key {{ display: inline-flex; align-items: center; gap: 6px; }}
.swatch {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; }}
.caveat {{ color: var(--text-secondary); font-size: 0.85rem; margin-top: 4px; }}
#tip {{ position: fixed; pointer-events: none; background: var(--text-primary); color: var(--surface-1);
  padding: 4px 8px; border-radius: 4px; font-size: 0.82rem; display: none; z-index: 10; }}
code {{ font-size: 0.9em; }}
ol li, ul li {{ margin: 4px 0; }}
</style>
</head>
<body class="viz-root">
<main>
<h1>Force-modified Diels–Alder barriers from MD</h1>
<p class="sub">Anthracene + maleic anhydride under 2.5 GPa: environment forces from UMA MD applied to each reacting pair
through the cmcc-reactions adapter. Status as of 11 December 2026.</p>

<div class="tiles">
  <div class="tile"><div class="v">{len(pairs)}</div><div class="l">MD pairs processed (last 5 frames)</div></div>
  <div class="tile"><div class="v">{n_valid_new}/{len(pairs)}</div><div class="l">TS with exactly one concerted imaginary mode</div></div>
  <div class="tile"><div class="v">{srange(S['new_forced'])}</div><div class="l">Barrier under force, kcal/mol ({len(bound)} bound pairs)</div></div>
  <div class="tile"><div class="v">{srange(S['new_plain'])}</div><div class="l">Plain barrier at the forced geometries, kcal/mol</div></div>
  <div class="tile"><div class="v">{lowered}/{len(bound)}</div><div class="l">Pairs whose barrier the environment lowers</div></div>
  <div class="tile"><div class="v">{len(dissociated)}</div><div class="l">Pairs whose reactant dissociated (outward squeeze)</div></div>
</div>

<h2>System and data</h2>
<ul>
  <li>20 anthracene (ANT) + 20 maleic anhydride (MA), 660 atoms; UMA <code>uma-s-1p2p1</code> (task omol, charge 0, spin 1).</li>
  <li>1 ns NPT at 400 K and 2.5 GPa on Vision (<code>ant20_ma20/in.npt_1ns</code>); the last 5 dumped frames
      (<code>last5.lammpstrj</code>) gave 47 ANT–MA pairs (no solvation shell).</li>
  <li>Reference TS: the gas-phase UMA transition state with its finite-difference Hessian.</li>
</ul>

<h2>Method</h2>
<ol>
  <li><b>F_total</b>: the MD forces on the pair's atoms (LAMMPS dump).</li>
  <li><b>F_int</b>: UMA single point on the isolated pair.</li>
  <li><b>F_ext = F_total − F_int</b>: the environment's force on the pair.</li>
  <li><b>Projection</b> (mass metric): of the two molecules' 12 rigid motions, only the <i>squeeze</i> (relative
      translation along the line of centres) keeps its force. The pair's net force and torque, the 2 shear directions
      and the 3 relative rotations are removed; forces within each molecule are unchanged. The relative motions come
      from McUtils <code>orientation_expansion</code>, as in cmcc's <code>remove_fragment_transrot</code> (which also
      removes the squeeze).</li>
  <li><b>Internal coordinates</b>: F_ext is cast onto 182 internal coordinates (bonds, angles, dihedrals within each
      molecule + the 12 shortest ANT–MA heavy-atom distances of the reference TS; rank 3N − 6) as generalized forces
      f<sub>q</sub> = pinv(Bᵀ) F_ext, so orientation does not matter.</li>
  <li><b>Optimization under the force</b> with cmcc <code>ForceOptimizer.reoptimize_with_force</code>: reactant by
      BFGS (fmax 0.01 eV/Å), TS by the ASE dimer method from the reference TS mapped onto the pair. The applied force
      is B(x)ᵀ f<sub>q</sub>, re-projected (step 4) at every geometry.</li>
  <li><b>Barrier under force</b> = E(TS) − E(R) − W, with W the work of the applied force along the straight path
      R → TS (the re-projected force is not the gradient of a potential, so W is a line integral).</li>
  <li><b>TS check</b>: force-modified Hessian (UMA Hessian minus the derivative of the applied force), rigid motions
      projected out; exactly one frequency below −50 cm⁻¹, along which both forming bonds shorten together.</li>
</ol>

<h2>Results: barriers per pair</h2>
{chart_barriers}
<p>Over the {len(bound)} bound pairs the plain barrier is {srange(S['new_plain'])} kcal/mol
(median {S['new_plain']['median']:.1f}) and the barrier under force {srange(S['new_forced'])} kcal/mol
(median {S['new_forced']['median']:.1f}, range {S['new_forced']['lo']:.1f} to {S['new_forced']['hi']:.1f});
the work of the environment force is {srange(S['new_work'])} kcal/mol. The environment lowers the barrier in
{lowered} of {len(bound)} pairs. Across those pairs the change (under force − plain) correlates with the squeeze at
r = {corr:.2f}: pairs pressed together harder tend to get a <i>higher</i> barrier under force, which is not explained yet.</p>

<h2>What went wrong in the first run, and the fix</h2>
<p>The first run applied the constant generalized force fitted at the MD geometry, with only the pair's net force and
torque removed (Euclidean projection). Its barriers under force were {srange(S['old_forced'])} kcal/mol
(range {S['old_forced']['lo']:.1f} to {S['old_forced']['hi']:.1f}).</p>
<ul>
  <li><b>F_ext itself is compressive.</b> Along the line of centres it pushes the molecules together in {inward} of
      {len(pairs)} pairs (mean {S['squeeze']['mean']:.2f} eV/Å); the pair's own contact repulsion (F_int, mean
      {S['squeeze_int']['mean']:+.2f} eV/Å) balances it, and the total MD force along that line averages
      {S['squeeze_md']['mean']:+.2f} eV/Å, as expected at 2.5 GPa.</li>
  <li><b>But it also carries shear.</b> The lateral component of F_ext between the molecules is {shear_s['lo']:.2f}–{shear_s['hi']:.2f} eV/Å, often
      as large as the squeeze. An isolated π-stacked pair has almost no lateral restoring force, so the reactant
      optimization slid MA off the middle ring in {len(old_slid)} of {len([p for p in pairs if p in old])} pairs, and the
      work of a constant force over that slide dominated the barrier.</li>
  <li><b>The Euclidean removal of the net force leaked</b> into the squeeze, by up to about 0.1 eV/Å: removing the
      pair's net force uniformly per atom instead of in proportion to mass shifts the relative force.</li>
  <li><b>Fix:</b> project in the mass metric, remove shear and relative rotations as well, and re-project at every
      geometry (step 4 above). Reactants now stay at their MD contact.</li>
</ul>
{chart_slide}

<h3>Work by coordinate type (first run, from the MD geometry to the TS)</h3>
<p>The work f<sub>q</sub>·Δq split by coordinate type, over the {len([p for p in pairs if p in old])} first-run pairs.
The ANT–MA distances and dihedrals carry the spread; bonds and angles hardly matter. (Pinned for later analysis; the
rerun's work is a line integral of the re-projected force and does not split this way.)</p>
<table><thead><tr><th class="left">Coordinates</th><th>Mean (kcal/mol)</th><th>SD</th><th>Range</th></tr></thead>
<tbody>{work_rows}</tbody></table>

<h2>Open: the {len(dissociated)} dissociated pairs</h2>
<p>In these pairs F_ext's squeeze points <i>outward</i>, so under a constant outward force the isolated pair has nothing
holding it together and the reactant separates; their barriers under force are meaningless. An outward push should not
happen on average at 2.5 GPa, and these four are suspicious.</p>
<p>What we checked: in a 3.5 Å solvation-shell export of the same pairs, no shell molecule sits in the gap between ANT
and MA in these four (nearest shell atom to the gap midpoint 3.0–3.4 Å, as for the other pairs). Instead, three of the
four are among the most loosely contacting pairs (centres of mass about 5 Å apart). There the pair's own repulsion is
nearly zero, so F_ext along the line of centres is essentially the instantaneous MD force, whose sign follows thermal
noise. The squeeze stays inward on average at every separation:</p>
<table><thead><tr><th class="left">Centre-of-mass distance</th><th>Pairs</th><th>Mean squeeze of F_ext (eV/Å)</th>
<th>Outward</th><th>Mean squeeze of F_int (eV/Å)</th></tr></thead><tbody>{bin_rows}</tbody></table>
<table><thead><tr><th class="left">Pair</th><th>Frame</th><th>Squeeze (eV/Å)</th><th>COM distance (Å)</th>
<th>Reactant lateral offset (Å)</th><th>Barrier under force</th></tr></thead><tbody>{diss_rows}</tbody></table>

<h2>Other caveats</h2>
<ul>
  <li><b>Single-frame F_ext.</b> The MD geometry is a hot snapshot: the total MD force per atom is {fmd_s['lo']:.1f}–{fmd_s['hi']:.1f} eV/Å RMS
      against {fext_s['lo']:.2f}–{fext_s['hi']:.2f} eV/Å for F_ext, and F_ext carries large thermal noise. Averaging F_ext (as generalized forces)
      over many frames per pair would separate the steady push from the noise.</li>
  <li><b>Straight-path work.</b> With the re-projected force the work depends on the path in principle; the straight
      line from reactant to TS is used.</li>
  <li>The reactant relaxes away from the MD geometry because F_total ≠ 0 there; "zero iterations" would
      need a time-averaged force at a time-averaged geometry.</li>
</ul>

<h2>Next</h2>
<ul>
  <li><b>Frozen-shell method.</b> Extract each pair with its solvation shell (both "first neighbours" by contact and a
      fixed cutoff), freeze the shell, optimize the reactant, and find the TS by scanning both forming distances
      followed by a saddle-point optimization; barrier = E(TS + shell) − E(R + shell). Compared pair by pair with the
      force method.</li>
  <li><b>Enhanced sampling.</b> The frozen-shell setup is the starting point for umbrella sampling / metadynamics on
      the forming distances (handed to the MartiniFuncs metadynamics thread).</li>
</ul>

<h2>Implementation notes</h2>
<ul>
  <li>Code: <code>MartiniFuncs/reactions/force_modified.py</code> (branch <code>claude_refactor</code>, commits 57ce46c,
      cbf94d2, 3d06af9, 29210fa) on the cmcc-reactions fork in <code>external/cmcc-reactions</code>
      (branch <code>martini-forces</code>: corrected trans/rot projector).</li>
  <li>Fixes along the way: Psience's ASE evaluator dropped charge/spin (per-call proxy calculator); McUtils'
      non-mass-weighted trans/rot "projector" was not a projector (fixed in the fork); cmcc's re-embedding is not
      rotation-covariant (replaced by internal coordinates); McUtils dihedral derivatives have the opposite sign to the
      dihedral values (checked by finite differences at import).</li>
  <li>Tests: 25 in <code>tests/test_force_modified.py</code> (mapping, charge/spin, internal force, shear projector,
      TS check).</li>
  <li>Cluster runs (Vision, 1 H200, 4 shards): job 1418118 (first run, <code>out/</code>), job 1421411 (rerun,
      <code>out_reprojected/</code>, 1 h 46 min, no failures).</li>
</ul>

<h2>All pairs (rerun)</h2>
<div class="scroll"><table>
<thead><tr><th class="left">Pair</th><th>Frame</th><th>Squeeze (eV/Å)</th><th>Shear (eV/Å)</th><th>Plain</th>
<th>Under force</th><th>Work</th><th>First-run under force</th><th>Lateral MD (Å)</th><th>Lateral R first run</th>
<th>Lateral R rerun</th><th>TS valid (n imag, lowest cm⁻¹)</th><th>Note</th></tr></thead>
<tbody>
{pair_table}
</tbody></table></div>
<p class="caveat">Energies in kcal/mol. Squeeze and shear are F_ext's relative force along and across the line of
centres at the MD geometry (squeeze &lt; 0 pushes together).</p>
</main>
<div id="tip" role="tooltip"></div>
<script>
const tip = document.getElementById('tip');
document.querySelectorAll('.mark').forEach(el => {{
  el.addEventListener('mousemove', e => {{
    tip.textContent = el.dataset.tip; tip.style.display = 'block';
    tip.style.left = (e.clientX + 12) + 'px'; tip.style.top = (e.clientY - 28) + 'px';
  }});
  el.addEventListener('mouseleave', () => {{ tip.style.display = 'none'; }});
}});
</script>
</body>
</html>
"""
OUT.write_text(page, encoding="utf-8")
(OUT.with_suffix(".json")).write_text(json.dumps({"old": old, "new": new, "dissociated": dissociated},
                                                 default=float, indent=1), encoding="utf-8")
print("wrote", OUT)
