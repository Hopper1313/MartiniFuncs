"""Build reports/cmcc_adapter_force_modified.html from the force-modified adapter result files.

    python build.py RESULTS_DIR OUT_HTML CORRECTED_DIR WORK_RESULTS_DIR FROZEN_DIR

RESULTS_DIR: pair_NN.extxyz of the run with the shear / relative rotations / net force re-projected at
every geometry. Each file holds the annotated MD pair (lammps_forces = F_MD, isolated_forces = F_int,
environment_forces = F_ext, info), the forced reactant and the forced TS (reference atom order,
source_row = MD row, superposed on the reference TS). A pair_NN.extxyz in CORRECTED_DIR replaces the one in
RESULTS_DIR (pair 26, rerun with corrected atom labels). WORK_RESULTS_DIR holds mean_force_run/ (barriers under the
force averaged over the 1 ns run) and environment_run/ (constant-force test), and shell_origin_K.jsonl (each frozen-shell
barrier split into pair, shell and contact, with closest contacts); FROZEN_DIR the frozen-shell summaries.

The headline sets two estimates of the barrier change side by side: the averaged force held constant, and the pair
optimized inside its frozen shell. The force method's change is plain - W - zero-force barrier, with two parts: the
strain (plain - zero force) and -W. W is recomputed here from the stored f_q and structures along the body path
(force_modified.ProjectedInternalForce.work), not read from the files, which hold the older straight-line value.
Means and standard errors are over distinct molecule pairs (the 47 entries are 12 pairs seen in 5 frames).

The page: summary, system, part 1 without the shell (method, averaged force, single-frame changes per molecule pair, their
distribution with and without the integral of F_ext.dx with a smoothed curve,
an interactive 3D viewer of every pair (MD geometry, forced reactant, forced TS; McUtils X3D scene
from chemistry.anthracene_ma.viewer, moved per structure) with optional F_MD / F_int / F_ext arrows,
the dissociated pairs, caveats and a table of all pairs. x3dom 1.8.3 (vendor/) is embedded, so the page is one
self-contained file that works offline.
"""
import html
import json
import re
import sys
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read

from MartiniFuncs.chemistry.anthracene_ma.build import reference_structure
from MartiniFuncs.chemistry.anthracene_ma.viewer import arrow_markup, forming_bond_markup, scene
from MartiniFuncs.reactions.force_modified import (InternalForce, ProjectedInternalForce, _aligned, forming_bonds,
                                                   pair_internal_coordinates)

KCAL = 23.060548
# UMA (uma-s-1p2p1) gas-phase zero-force barrier, E(TS) - E(reactant complex), from the package's reference
# structures (chemistry.anthracene_ma, the 2026-11-05 MLIP benchmark geometries); DFT (wB97M-D3BJ) gives 19.97.
UMA_ZERO_FORCE_KCAL = 21.05
HERE = Path(__file__).resolve().parent
RESULTS = Path(sys.argv[1])
OUT, CORRECTED, WORK, FROZEN = (Path(a) for a in sys.argv[2:6])

ts = reference_structure("transition_state")
roles = np.asarray(ts.arrays["pair_role"]).astype(str)
symbols = np.array(ts.get_chemical_symbols())
A, B = roles == "ANT", roles == "MA"
masses = ts.get_masses()
forming = forming_bonds(ts, role_labels=("ANT", "MA"))
specs = tuple(pair_internal_coordinates(ts, role_labels=("ANT", "MA")))
ant_c = [p if roles[p] == "ANT" else q for p, q in forming]
ma_c = [q if roles[p] == "ANT" else p for p, q in forming]
ant_heavy = np.flatnonzero(A & (symbols == "C"))


def placement(x):
    """Height of MA's C=C above the anthracene plane and its lateral offset from the middle ring (A)."""
    c = x[ant_heavy]
    n = np.linalg.svd(c - c.mean(0))[2][2]
    d = x[ma_c].mean(0) - x[ant_c].mean(0)
    return float(abs(d @ n)), float(np.linalg.norm(d - (d @ n) * n))


def relative(x, F):
    """Squeeze (along the line of centres; < 0 pushes together), shear magnitude (eV/A), COM distance (A)."""
    ma, mb = masses[A].sum(), masses[B].sum()
    ca = (masses[A, None] * x[A]).sum(0) / ma
    cb = (masses[B, None] * x[B]).sum(0) / mb
    u = (cb - ca) / np.linalg.norm(cb - ca)
    f = (ma * F[B].sum(0) - mb * F[A].sum(0)) / (ma + mb)
    s = float(f @ u)
    return s, float(np.linalg.norm(f - s * u)), float(np.linalg.norm(cb - ca))


def rms(F):
    return float(np.sqrt((F ** 2).sum(1).mean()))


rows, geometry = {}, {}
for path in sorted(RESULTS.glob("pair_[0-9][0-9].extxyz")):
    i = int(path.stem.split("_")[1])
    if (CORRECTED / path.name).exists():
        path = CORRECTED / path.name
        print("corrected:", path)
    frame, reactant, tstate = read(path, index=":")
    order = np.asarray(reactant.arrays["source_row"])
    x_md = frame.positions[order]
    F_md, F_int, F_ext = (np.asarray(frame.arrays[k], dtype=float)[order]
                          for k in ("lammps_forces", "isolated_forces", "environment_forces"))
    info = frame.info
    sq, sh, rcom = relative(x_md, F_ext)
    md_aligned, rotation = _aligned(x_md, ts.positions, masses)        # same frame as the stored R and TS
    force = ProjectedInternalForce(InternalForce(specs, np.asarray(info["generalized_forces"], dtype=float)), masses,
                                   np.flatnonzero(A), np.flatnonzero(B))
    plain = float(info["barrier_plain"]) * KCAL
    work = force.work(reactant.positions, tstate.positions) * KCAL
    index = np.asarray(frame.arrays["global_index"])[order]
    rows[i] = dict(
        pair=i, frame=int(info.get("frame_index", -1)), molecules=(int(index[A].min()), int(index[B].min())),
        plain=plain, work=work, strain=plain - UMA_ZERO_FORCE_KCAL, change=plain - work - UMA_ZERO_FORCE_KCAL,
        valid=bool(info.get("ts_valid")), nimag=int(info.get("ts_n_imaginary", -1)),
        lowest=float(info.get("ts_lowest_frequency", np.nan)),
        lat_md=placement(x_md)[1], lat_r=placement(reactant.positions)[1], h_r=placement(reactant.positions)[0],
        squeeze=sq, shear=sh, r_com=rcom, squeeze_md=relative(x_md, F_md)[0], squeeze_int=relative(x_md, F_int)[0],
        f_md_rms=rms(F_md), f_int_rms=rms(F_int), f_ext_rms=rms(F_ext),
    )
    geometry[i] = {
        "md": np.round(md_aligned, 4).tolist(), "reactant": np.round(reactant.positions, 4).tolist(),
        "ts": np.round(tstate.positions, 4).tolist(),
        "fmd": np.round(F_md @ rotation, 4).tolist(), "fint": np.round(F_int @ rotation, 4).tolist(),
        "fext": np.round(F_ext @ rotation, 4).tolist(),
    }

pairs = sorted(rows)
dissociated = [i for i in pairs if rows[i]["lat_r"] > 8 or rows[i]["h_r"] > 6]
bound = [i for i in pairs if i not in dissociated]


def stats(values):
    v = np.asarray(values, dtype=float)
    return dict(mean=v.mean(), sd=v.std(), median=np.median(v), lo=v.min(), hi=v.max(), n=len(v))


# the same two molecules in several frames are one molecule pair, lettered by their first entry
letters = {}
for i in pairs:
    letters.setdefault(rows[i]["molecules"], chr(ord("A") + len(letters)))
    rows[i]["group"] = letters[rows[i]["molecules"]]
groups = {g: [i for i in bound if rows[i]["group"] == g] for g in letters.values()}
groups = {g: members for g, members in groups.items() if members}


def over_molecule_pairs(key):
    """Mean over molecule pairs of each one's frame mean, its standard error, and the SD between frames of one pair."""
    means = np.array([np.mean([rows[i][key] for i in members]) for members in groups.values()])
    residuals = np.concatenate([[rows[i][key] - np.mean([rows[j][key] for j in members]) for i in members]
                                for members in groups.values()])
    return dict(mean=means.mean(), se=means.std(ddof=1) / np.sqrt(len(means)), n=len(means),
                within=np.sqrt((residuals ** 2).sum() / (len(residuals) - len(means))))


G = {key: over_molecule_pairs(key) for key in ("change", "strain", "work")}
G["minus_work"] = G["work"] | {"mean": -G["work"]["mean"]}
S = {key: stats([rows[i][key] for i in bound]) for key in ("plain", "change")}
S["squeeze"] = stats([rows[i]["squeeze"] for i in pairs])
S["squeeze_md"] = stats([rows[i]["squeeze_md"] for i in pairs])
S["squeeze_int"] = stats([rows[i]["squeeze_int"] for i in pairs])
lowered = sum(rows[i]["change"] < 0 for i in bound)
n_valid = sum(rows[i]["valid"] for i in pairs)
inward = sum(rows[i]["squeeze"] < 0 for i in pairs)
fmd_s, fext_s = stats([rows[i]["f_md_rms"] for i in pairs]), stats([rows[i]["f_ext_rms"] for i in pairs])


# ---- the averaged force, the constant-force test and the frozen shell

def records(directory):
    out = [json.loads(line) for path in sorted(directory.glob("summary_shard*.jsonl"))
           for line in path.read_text().splitlines() if line.strip()]
    failed = [r for r in out if "error" in r]
    if not out or failed:
        sys.exit(f"{directory}: {len(out)} records, failed {failed}")
    return out


def mean_se(values):
    v = np.asarray(values, dtype=float)
    return dict(mean=v.mean(), se=v.std(ddof=1) / np.sqrt(len(v)), sd=v.std(ddof=1), n=len(v))


averaged, excluded = {}, []
for r in sorted(records(WORK / "mean_force_run"), key=lambda r: r["molecule_pair"]):
    key = tuple(r["atoms"])
    letter = letters.setdefault(key, chr(ord("A") + len(letters)))
    if not r["label_fits"]:                                     # relaxed onto the wrong symmetry labelling: not comparable
        excluded.append(letter)
        continue
    averaged.setdefault(letter, {})[r["variant"]] = dict(
        change=r["barrier_under_force"] - UMA_ZERO_FORCE_KCAL, strain=r["barrier_plain"] - UMA_ZERO_FORCE_KCAL,
        minus_work=-r["work"], valid=r["ts_valid"])
excluded = sorted(set(excluded))
averaged = {g: v for g, v in sorted(averaged.items()) if "mean" in v and g not in excluded}
AV = {k: mean_se([v["mean"][k] for v in averaged.values()]) for k in ("change", "strain", "minus_work")}
half_gap = np.sqrt(np.mean([(v["first"]["change"] - v["second"]["change"]) ** 2 for v in averaged.values()
                            if "first" in v and "second" in v]))
environment = {r["pair"]: dict(constant=r["constant"], forward=r["forward"]["work"], backward=r["backward"]["work"],
                               projected=r["backward"]["projected_work"])
               for r in records(WORK / "environment_run") if r["pair"] in bound}
EN = {k: mean_se([v[k] for v in environment.values()]) for k in ("constant", "projected", "forward", "backward")}
correlation = {k: np.corrcoef([v["constant"] for v in environment.values()], [v[k] for v in environment.values()])[0, 1]
               for k in ("projected", "forward", "backward")}
pass_gap = np.median([abs(v["forward"] - v["backward"]) for v in environment.values()])
frozen = {r["pair"]: dict(barrier=r["matched_barrier_kcal"], change=r["matched_barrier_kcal"] - UMA_ZERO_FORCE_KCAL,
                          shell_rms=r["matched_shell_rms"], valid=r["ts_valid"])
          for r in records(FROZEN) if r["ts_valid"] and r["matched_is_reactant"]}
frozen_groups = {g: np.mean([frozen[i]["change"] for i in pairs if rows[i]["group"] == g and i in frozen])
                 for g in sorted({rows[i]["group"] for i in frozen})}
FR = mean_se(list(frozen_groups.values()))
STILL = 0.25
for path in sorted(WORK.glob("shell_origin_*.jsonl")):           # the barrier's parts, relative to the gas phase
    for r in map(json.loads, path.read_text().splitlines()):
        if r["pair"] in frozen:
            frozen[r["pair"]] |= dict(part_pair=r["d_pair"] - UMA_ZERO_FORCE_KCAL, part_shell=r["d_shell"],
                                      part_contact=r["d_int"], gaps=r["gaps"])
if not all("gaps" in v for v in frozen.values()):
    sys.exit("shell_origin files do not cover every frozen-shell entry")
still, moved = ([v["barrier"] for v in frozen.values() if (v["shell_rms"] < STILL) == flag] for flag in (True, False))
shell_correlation = np.corrcoef([v["shell_rms"] for v in frozen.values()], [v["barrier"] for v in frozen.values()])[0, 1]


WITHOUT, WITH = "Without \u222bF_ext\u00b7dx (strain only)", "With \u222bF_ext\u00b7dx (total change)"


def esc(s):
    return html.escape(str(s), quote=True)


def signed(v, d=1):
    """+1.2 / −1.2 with a true minus sign; no sign on zero."""
    text = f"{abs(v):.{d}f}"
    return text if float(text) == 0 else ("+" if v > 0 else "\u2212") + text


# ---------------------------------------------------------------------------------------------------
# per-pair dot plot (inline SVG; tooltips from data-tip; clicking a pair opens it in the viewer)

W, H = 760, 300
ML, MR, MT, MB = 52, 16, 16, 40


def ref_legend(reference):
    if reference is None:
        return ""
    return f'<span class="key"><span class="swatch-line"></span>{esc(reference[1])}</span>'


def group_chart(ymin, ymax, ticks):
    """Barrier change of every entry, in one column per molecule pair; a bar marks the pair's mean over its frames."""
    pw, ph = W - ML - MR, H - MT - MB
    y = lambda v: MT + ph * (1 - (v - ymin) / (ymax - ymin))
    slot = pw / len(groups)
    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" class="chart" id="barriers" '
             f'aria-label="Change of the barrier from zero force for each molecule pair">']
    for t in ticks:
        parts.append(f'<line x1="{ML}" x2="{W - MR}" y1="{y(t):.1f}" y2="{y(t):.1f}" class="{"ref" if t == 0 else "grid"}"/>'
                     f'<text x="{ML - 8}" y="{y(t) + 4:.1f}" class="tick" text-anchor="end">{signed(t, 0)}</text>')
    parts.append(f'<text x="14" y="{MT + ph / 2:.0f}" class="axis-label" transform="rotate(-90 14 {MT + ph / 2:.0f})" '
                 f'text-anchor="middle">Change from zero force (kcal/mol)</text>')
    for k, (g, members) in enumerate(groups.items()):
        cx = ML + (k + 0.5) * slot
        mean = np.mean([rows[i]["change"] for i in members])
        parts.append(f'<text x="{cx:.1f}" y="{H - MB + 16}" class="tick" text-anchor="middle">{g}</text>')
        tip = f"Molecule pair {g}: mean {signed(mean)} kcal/mol over {len(members)} frame{'s' if len(members) > 1 else ''}"
        parts.append(f'<rect x="{cx - 0.36 * slot:.1f}" y="{y(mean) - 1.5:.1f}" width="{0.72 * slot:.1f}" height="3" '
                     f'class="mark mean" data-tip="{esc(tip)}"/>')
        for n, i in enumerate(members):
            r = rows[i]
            dx = (n - (len(members) - 1) / 2) * 0.13 * slot
            tip = (f"Pair {i} (frame {r['frame']}): {signed(r['change'])} kcal/mol = strain {signed(r['strain'])}, "
                   f"\u2212\u222bF\u00b7dx {signed(-r['work'])}")
            parts.append(f'<circle cx="{cx + dx:.1f}" cy="{y(r["change"]):.1f}" r="4.5" style="fill:var(--series-1)" '
                         f'class="mark pick" data-pair="{i}" data-tip="{esc(tip)}"/>')
    parts.append(f'<text x="{ML + pw / 2:.0f}" y="{H - 6}" class="axis-label" text-anchor="middle">'
                 f'Molecule pair (click a dot to view it)</text></svg>')
    return ('<div class="legend"><span class="key"><span class="swatch" style="background:var(--series-1)"></span>'
            'One MD frame</span><span class="key"><span class="swatch-mean"></span>Mean of the dots</span>'
            '<span class="key"><span class="swatch-line"></span>Zero-force barrier</span></div>' + "".join(parts))


def averaged_chart(ymin, ymax, ticks):
    """Averaged force: each molecule pair's change without and with the integral of F_ext.dx, joined by a line."""
    pw, ph = W - ML - MR, H - MT - MB
    y = lambda v: MT + ph * (1 - (v - ymin) / (ymax - ymin))
    slot = pw / len(averaged)
    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" class="chart" id="averaged" '
             f'aria-label="Barrier change under the averaged force with and without the work of the surroundings">']
    for t in ticks:
        parts.append(f'<line x1="{ML}" x2="{W - MR}" y1="{y(t):.1f}" y2="{y(t):.1f}" class="{"ref" if t == 0 else "grid"}"/>'
                     f'<text x="{ML - 8}" y="{y(t) + 4:.1f}" class="tick" text-anchor="end">{signed(t, 0)}</text>')
    parts.append(f'<text x="14" y="{MT + ph / 2:.0f}" class="axis-label" transform="rotate(-90 14 {MT + ph / 2:.0f})" '
                 f'text-anchor="middle">Change from zero force (kcal/mol)</text>')
    for k, (g, v) in enumerate(averaged.items()):
        a, cx = v["mean"], ML + (k + 0.5) * slot
        tip = (f"Molecule pair {g}: without \u222bF\u00b7dx {signed(a['strain'])}, with {signed(a['change'])} kcal/mol "
               f"(\u2212\u222bF\u00b7dx {signed(a['minus_work'])})")
        parts.append(f'<text x="{cx:.1f}" y="{H - MB + 16}" class="tick" text-anchor="middle">{g}</text>'
                     f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{y(a["strain"]):.1f}" y2="{y(a["change"]):.1f}" class="conn"/>')
        for key, colour in (("strain", "--series-3"), ("change", "--series-1")):
            parts.append(f'<circle cx="{cx:.1f}" cy="{y(a[key]):.1f}" r="5" style="fill:var({colour})" class="mark" '
                         f'data-tip="{esc(tip)}"/>')
    parts.append(f'<text x="{ML + pw / 2:.0f}" y="{H - 6}" class="axis-label" text-anchor="middle">Molecule pair</text></svg>')
    return (f'<div class="legend"><span class="key"><span class="swatch" style="background:var(--series-3)"></span>{WITHOUT}'
            f'</span><span class="key"><span class="swatch" style="background:var(--series-1)"></span>{WITH}</span>'
            '<span class="key"><span class="swatch-line"></span>Zero-force barrier</span></div>' + "".join(parts))


def frozen_chart(ymin, ymax, ticks):
    """Frozen shell: every entry's change per molecule pair; a bar marks the mean of the dots."""
    pw, ph = W - ML - MR, H - MT - MB
    y = lambda v: MT + ph * (1 - (v - ymin) / (ymax - ymin))
    slot = pw / len(frozen_groups)
    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" class="chart" id="frozen" '
             f'aria-label="Barrier change in the frozen shell for each molecule pair">']
    for t in ticks:
        parts.append(f'<line x1="{ML}" x2="{W - MR}" y1="{y(t):.1f}" y2="{y(t):.1f}" class="{"ref" if t == 0 else "grid"}"/>'
                     f'<text x="{ML - 8}" y="{y(t) + 4:.1f}" class="tick" text-anchor="end">{signed(t, 0)}</text>')
    parts.append(f'<text x="14" y="{MT + ph / 2:.0f}" class="axis-label" transform="rotate(-90 14 {MT + ph / 2:.0f})" '
                 f'text-anchor="middle">Change from gas phase (kcal/mol)</text>')
    for k, (g, mean) in enumerate(frozen_groups.items()):
        cx, members = ML + (k + 0.5) * slot, [i for i in sorted(frozen) if rows[i]["group"] == g]
        tip = f"Molecule pair {g}: mean {signed(mean)} kcal/mol over {len(members)} frame{'s' if len(members) > 1 else ''}"
        parts.append(f'<text x="{cx:.1f}" y="{H - MB + 16}" class="tick" text-anchor="middle">{g}</text>'
                     f'<rect x="{cx - 0.36 * slot:.1f}" y="{y(mean) - 1.5:.1f}" width="{0.72 * slot:.1f}" height="3" '
                     f'class="mark mean" data-tip="{esc(tip)}"/>')
        for n, i in enumerate(members):
            v, dx = frozen[i], (n - (len(members) - 1) / 2) * 0.13 * slot
            tip = (f"Pair {i} (frame {rows[i]['frame']}): {signed(v['change'])} kcal/mol, barrier {v['barrier']:.1f}; shell moved "
                   f"{v['shell_rms']:.2f} \u00c5 between reactant and TS")
            parts.append(f'<circle cx="{cx + dx:.1f}" cy="{y(v["change"]):.1f}" r="4.5" style="fill:var(--series-2)" '
                         f'class="mark" data-tip="{esc(tip)}"/>')
    parts.append(f'<text x="{ML + pw / 2:.0f}" y="{H - 6}" class="axis-label" text-anchor="middle">Molecule pair</text></svg>')
    return ('<div class="legend"><span class="key"><span class="swatch" style="background:var(--series-2)"></span>'
            'One MD frame</span><span class="key"><span class="swatch-mean"></span>Mean of the dots</span>'
            '<span class="key"><span class="swatch-line"></span>Gas-phase barrier</span></div>' + "".join(parts))


def methods_chart():
    """One row per molecule pair with both results: its change without and with the shell, joined; the means on top."""
    names = sorted((g for g in frozen_groups if g in averaged), key=lambda g: frozen_groups[g])
    no_shell = {g: averaged[g]["mean"]["change"] for g in names}
    values = list(no_shell.values()) + [frozen_groups[g] for g in names]
    lo, hi = 5 * np.floor(min(values) / 5), 5 * np.ceil(max(values) / 5)
    left, top, row = 88, 34, 26
    height = top + row * (len(names) + 1) + 14 + MB
    bottom = height - MB
    x = lambda v: left + (W - left - MR) * (v - lo) / (hi - lo)
    parts = [f'<svg viewBox="0 0 {W} {height}" role="img" class="chart" id="methods" '
             f'aria-label="Barrier change of each molecule pair without and with the shell">']
    for t in np.arange(lo, hi + 1, 5):
        parts.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 8}" y2="{bottom}" class="{"ref" if t == 0 else "grid"}"/>'
                     f'<text x="{x(t):.1f}" y="{bottom + 16}" class="tick" text-anchor="middle">{signed(t, 0)}</text>')
    parts.append(f'<text x="{x(0) - 10:.1f}" y="14" class="axis-label" text-anchor="end">\u2190 barrier lowered</text>'
                 f'<text x="{x(0) + 10:.1f}" y="14" class="axis-label">barrier raised \u2192</text>')

    def line(label, y, a, b, tip, strong=False):
        size = 7 if strong else 5
        bold = ' style="font-weight:600;fill:var(--text-primary)"' if strong else ''
        parts.append(f'<text x="{left - 12}" y="{y + 4}" class="tick" text-anchor="end"'
                     f'{bold}>{label}</text>'
                     f'<line x1="{x(a):.1f}" x2="{x(b):.1f}" y1="{y}" y2="{y}" class="conn"/>')
        for v, colour in ((a, "--series-1"), (b, "--series-2")):
            parts.append(f'<circle cx="{x(v):.1f}" cy="{y}" r="{size}" style="fill:var({colour})" class="mark" '
                         f'data-tip="{esc(tip)}"/>')

    a, b = np.mean(list(no_shell.values())), np.mean([frozen_groups[g] for g in names])
    line("Mean", top + 6, a, b, f"Mean of these {len(names)} molecule pairs: without the shell {signed(a)}, with it {signed(b)} kcal/mol", True)
    parts.append(f'<line x1="{left}" x2="{W - MR}" y1="{top + 23}" y2="{top + 23}" class="axis"/>')
    for k, g in enumerate(names):
        line(f"Pair {g}", top + 14 + row * (k + 1), no_shell[g], frozen_groups[g],
             f"Molecule pair {g}: without the shell {signed(no_shell[g])}, with it {signed(frozen_groups[g])} kcal/mol")
    parts.append(f'<text x="{(left + W - MR) / 2:.0f}" y="{height - 6}" class="axis-label" text-anchor="middle">'
                 f'Change of the barrier from the gas phase (kcal/mol)</text></svg>')
    return ('<div class="legend"><span class="key"><span class="swatch" style="background:var(--series-1)"></span>'
            'Without the shell (averaged force)</span><span class="key"><span class="swatch" '
            'style="background:var(--series-2)"></span>With the shell</span></div>' + "".join(parts))


def constancy_chart():
    """Constant-force work against the surroundings' real work for every bound entry; a bar joins the two passes."""
    xs = [v["constant"] for v in environment.values()]
    ys = [v[k] for v in environment.values() for k in ("forward", "backward")]
    x0, x1 = 5 * np.floor(min(xs) / 5), 5 * np.ceil(max(xs) / 5)
    y0, y1 = 10 * np.floor(min(ys) / 10), 10 * np.ceil(max(ys) / 10)
    height = 360
    pw, ph = W - ML - MR, height - MT - MB
    x = lambda v: ML + pw * (v - x0) / (x1 - x0)
    y = lambda v: MT + ph * (1 - (v - y0) / (y1 - y0))
    parts = [f'<svg viewBox="0 0 {W} {height}" role="img" class="chart" id="constancy" '
             f'aria-label="Real work of the surroundings against the constant-force work">']
    for t in np.arange(y0, y1 + 1, 10):
        parts.append(f'<line x1="{ML}" x2="{W - MR}" y1="{y(t):.1f}" y2="{y(t):.1f}" class="grid"/>'
                     f'<text x="{ML - 8}" y="{y(t) + 4:.1f}" class="tick" text-anchor="end">{signed(t, 0)}</text>')
    for t in np.arange(x0, x1 + 1, 5):
        parts.append(f'<text x="{x(t):.1f}" y="{height - MB + 16}" class="tick" text-anchor="middle">{signed(t, 0)}</text>')
    a, b = max(x0, y0), min(x1, y1)
    parts.append(f'<line x1="{x(a):.1f}" y1="{y(a):.1f}" x2="{x(b):.1f}" y2="{y(b):.1f}" class="ref"/>')
    for i, v in sorted(environment.items()):
        middle = (v["forward"] + v["backward"]) / 2
        tip = (f"Pair {i}: constant force {signed(v['constant'])}, real {signed(v['forward'])} (reactant to TS) and "
               f"{signed(v['backward'])} (back) kcal/mol")
        parts.append(f'<line x1="{x(v["constant"]):.1f}" x2="{x(v["constant"]):.1f}" y1="{y(v["forward"]):.1f}" '
                     f'y2="{y(v["backward"]):.1f}" class="conn"/>'
                     f'<circle cx="{x(v["constant"]):.1f}" cy="{y(middle):.1f}" r="4.5" style="fill:var(--series-1)" '
                     f'class="mark pick" data-pair="{i}" data-tip="{esc(tip)}"/>')
    parts.append(f'<text x="14" y="{MT + ph / 2:.0f}" class="axis-label" transform="rotate(-90 14 {MT + ph / 2:.0f})" '
                 f'text-anchor="middle">Real work (kcal/mol)</text>'
                 f'<text x="{ML + pw / 2:.0f}" y="{height - 6}" class="axis-label" text-anchor="middle">'
                 f'\u222bF_ext\u00b7dx with the force held constant (kcal/mol)</text></svg>')
    return ('<div class="legend"><span class="key"><span class="swatch" style="background:var(--series-1)"></span>'
            'One bound entry, middle of its two passes (line: the passes)</span><span class="key"><span class="swatch-line">'
            '</span>Perfect agreement</span></div>' + "".join(parts))


# ---------------------------------------------------------------------------------------------------
# histogram (0.5-opacity bars, Gaussian kernel density on top, scaled to counts)

def histogram(series, width=1.0, reference=None):
    """Half-opacity bars + kernel density per series; reference = (value, label) as a dashed vertical line."""
    values = np.concatenate([np.asarray(v, float) for _, _, v in series]
                            + ([np.array([reference[0]])] if reference is not None else []))
    lo, hi = np.floor(values.min()) - 1, np.ceil(values.max()) + 1
    edges = np.arange(lo, hi + width / 2, width)
    counts = [np.histogram(v, bins=edges)[0] for _, _, v in series]
    grid = np.linspace(lo, hi, 300)
    curves = []
    for _, _, v in series:
        v = np.asarray(v, float)
        bw = 1.06 * v.std(ddof=1) * len(v) ** (-1 / 5)                       # Silverman's rule
        density = np.exp(-0.5 * ((grid[:, None] - v[None, :]) / bw) ** 2).sum(1) / (len(v) * bw * np.sqrt(2 * np.pi))
        curves.append(density * len(v) * width)                               # on the count scale
    ymax = max(max(c.max() for c in counts), max(c.max() for c in curves))
    ymax = float(np.ceil(ymax * 1.15 / 2) * 2)              # headroom above the tallest bar
    pw, ph = W - ML - MR, H - MT - MB
    x = lambda v: ML + pw * (v - lo) / (hi - lo)
    y = lambda v: MT + ph * (1 - v / ymax)
    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" class="chart" id="hist">']
    for t in np.arange(0, ymax + 0.1, 2 if ymax <= 12 else 4):
        parts.append(f'<line x1="{ML}" x2="{W - MR}" y1="{y(t):.1f}" y2="{y(t):.1f}" class="grid"/>'
                     f'<text x="{ML - 8}" y="{y(t) + 4:.1f}" class="tick" text-anchor="end">{t:g}</text>')
    for t in np.arange(np.ceil(lo / 2) * 2, hi + 0.1, 2):
        parts.append(f'<text x="{x(t):.1f}" y="{H - MB + 16}" class="tick" text-anchor="middle">{signed(t, 0)}</text>')
    parts.append(f'<text x="14" y="{MT + ph / 2:.0f}" class="axis-label" transform="rotate(-90 14 {MT + ph / 2:.0f})" '
                 f'text-anchor="middle">Entries</text>')
    parts.append(f'<text x="{ML + pw / 2:.0f}" y="{H - 6}" class="axis-label" text-anchor="middle">Change of the barrier from zero force (kcal/mol)</text>')
    for (label, var, _), c in zip(series, counts):
        for k, n in enumerate(c):
            if n == 0:
                continue
            tip = f"{label}, {edges[k]:.1f}–{edges[k + 1]:.1f} kcal/mol: {n} {'entries' if n != 1 else 'entry'}"
            parts.append(f'<rect x="{x(edges[k]) + 1:.1f}" y="{y(n):.1f}" width="{x(edges[k + 1]) - x(edges[k]) - 2:.1f}" '
                         f'height="{y(0) - y(n):.1f}" rx="2" style="fill:var({var})" fill-opacity="0.5" class="mark bar" '
                         f'data-tip="{esc(tip)}"/>')
    for (label, var, _), curve in zip(series, curves):
        d = " ".join(f"{'M' if k == 0 else 'L'}{x(g):.1f},{y(c):.1f}" for k, (g, c) in enumerate(zip(grid, curve)))
        parts.append(f'<path d="{d}" class="kde" style="stroke:var({var})"/>')
    if reference is not None:
        rx = x(reference[0])
        parts.append(f'<line x1="{rx:.1f}" x2="{rx:.1f}" y1="{MT:.1f}" y2="{y(0):.1f}" class="ref"/>'
                     f'<text x="{rx + 6:.1f}" y="{MT + 12:.1f}" class="ref-label">'
                     f'zero force</text>')
    parts.append(f'<line x1="{ML}" x2="{W - MR}" y1="{y(0):.1f}" y2="{y(0):.1f}" class="axis"/>')
    parts.append("</svg>")
    legend = "".join(f'<span class="key"><span class="swatch sq" style="background:var({var})"></span>{esc(label)}</span>'
                     for label, var, _ in series) + ref_legend(reference)
    return f'<div class="legend">{legend}</div>' + "".join(parts)


low, high = (5 * f(S["change"][k] / 5) for f, k in ((np.floor, "lo"), (np.ceil, "hi")))
chart_barriers = group_chart(low, high, np.arange(low, high + 1, 5))
chart_methods, chart_constancy = methods_chart(), constancy_chart()
spread = [v["mean"][k] for v in averaged.values() for k in ("strain", "change")]
low, high = 5 * np.floor(min(spread) / 5), 5 * np.ceil(max(spread) / 5)
chart_averaged = averaged_chart(low, high, np.arange(low, high + 1, 5))
spread = [v["change"] for v in frozen.values()]
low, high = 5 * np.floor(min(spread) / 5), 5 * np.ceil(max(spread) / 5)
chart_frozen = frozen_chart(low, high, np.arange(low, high + 1, 5))
chart_hist = histogram([(WITHOUT, "--series-3", [rows[p]["strain"] for p in bound]),
                        (WITH, "--series-1", [rows[p]["change"] for p in bound])], width=1.0,
                       reference=(0.0, "Zero-force barrier"))

# ---------------------------------------------------------------------------------------------------
# 3D viewer: one McUtils X3D scene per molecule (indices mapped back to reference rows), moved per structure


def member_scene(label, first_id):
    member_rows = np.flatnonzero(roles == label)
    atoms = Atoms(symbols[member_rows].tolist(), positions=ts.positions[member_rows])
    markup, spheres, cylinders = scene(atoms, 0)
    for s in spheres:
        s["atom"] = int(member_rows[s["atom"]])
    for c in cylinders:
        c["i"], c["j"] = int(member_rows[c["i"]]), int(member_rows[c["j"]])
        c["k"] = -1 if c["k"] < 0 else int(member_rows[c["k"]])
    return markup, spheres, cylinders, atoms


ant_markup, ant_spheres, ant_cylinders, ant_atoms = member_scene("ANT", 0)
ma_markup, ma_spheres, ma_cylinders, _ = member_scene("MA", 0)
centre = (masses[:, None] * ts.positions).sum(0) / masses.sum()
ARROWS = {"fmd": "0.145 0.490 0.878", "fint": "0.957 0.447 0.188", "fext": "0.000 0.722 0.580"}
viewer_scene = (ant_markup + ma_markup
                + forming_bond_markup(ant_markup, ant_cylinders, symbols.tolist())    # cylinder atoms are reference rows
                + "".join(arrow_markup(kind, len(ts), colour) for kind, colour in ARROWS.items()))
viewer_data = {
    "symbols": symbols.tolist(), "forming": [list(map(int, f)) for f in forming],
    "spheres": ant_spheres + ma_spheres, "cylinders": ant_cylinders + ma_cylinders,
    "pairs": {str(i): geometry[i] for i in pairs},
    "info": {str(i): {k: rows[i][k] for k in ("frame", "group", "change", "strain", "work", "valid", "nimag", "lowest", "squeeze",
                                                 "f_md_rms", "f_int_rms", "f_ext_rms", "r_com")} | {"dissociated": i in dissociated}
             for i in pairs},
}
def option_label(i):
    status = "dissociated" if i in dissociated else f"{signed(rows[i]['change'])} kcal/mol from zero force"
    return f"Pair {i} · molecules {rows[i]['group']} · frame {rows[i]['frame']} · {status}"


pair_options = "".join(f'<option value="{i}">{esc(option_label(i))}</option>' for i in pairs)

# ---------------------------------------------------------------------------------------------------
# tables


def fmt(v, d=1):
    return f"{v:.{d}f}"


pair_table = "\n".join(
    f"<tr{' class=flag' if p in dissociated else ''}><td>{p}</td><td>{rows[p]['group']}</td>"
    f"<td>{rows[p]['frame']}</td>"
    + ("<td>–</td><td>–</td><td>–</td>" if p in dissociated else
       f"<td><b>{signed(rows[p]['change'])}</b></td><td>{signed(rows[p]['strain'])}</td><td>{signed(-rows[p]['work'])}</td>")
    + f"<td>{fmt(rows[p]['squeeze'], 2)}</td><td>{fmt(rows[p]['shear'], 2)}</td>"
    f"<td>{fmt(rows[p]['lat_md'], 2)}</td>"
    f"<td>{fmt(rows[p]['lat_r'], 2)}</td><td>{'yes' if rows[p]['valid'] else 'no'} ({rows[p]['nimag']}, "
    f"{rows[p]['lowest']:.0f})</td><td>{'dissociated' if p in dissociated else ''}</td></tr>" for p in pairs)

frozen_table = "\n".join(
    f"<tr><td>{p}</td><td>{rows[p]['group']}</td><td>{rows[p]['frame']}</td><td>{fmt(v['barrier'])}</td>"
    f"<td><b>{signed(v['change'])}</b></td><td>{signed(v['part_pair'])}</td><td>{signed(v['part_shell'])}</td>"
    f"<td>{signed(v['part_contact'])}</td><td>{fmt(v['shell_rms'], 2)}</td></tr>" for p, v in sorted(frozen.items()))

PARTS = (("part_pair", "Pair itself"), ("part_shell", "Shell among itself"), ("part_contact", "Contact between pair and shell"),
         ("change", "<b>Total change of the barrier</b>"))
subsets = [list(frozen.values()), [v for v in frozen.values() if v["shell_rms"] < STILL],
           [v for v in frozen.values() if v["shell_rms"] >= STILL]]
part_rows = "".join(f"<tr><td>{name}</td>" + "".join(f"<td>{signed(np.mean([v[key] for v in group]))}</td>" for group in subsets)
                    + "</tr>" for key, name in PARTS)
gap_rows = "".join(f"<tr><td>{name}</td>" + "".join(f"<td>{signed(np.mean([v['gaps'][key][k] for v in frozen.values()]), 2)}</td>"
                                                    for k in (0, 1)) + "</tr>"
                   for key, name in (("pair_outer", "Pair to frozen molecules"), ("pair_inner", "Pair to touching molecules"),
                                     ("inner_outer", "Touching to frozen molecules")))

bin_rows = []
for lo_, hi_, name in ((0, 3.6, "&lt; 3.6 Å"), (3.6, 4.4, "3.6–4.4 Å"), (4.4, 99, "&gt; 4.4 Å")):
    sel = [p for p in pairs if lo_ <= rows[p]["r_com"] < hi_]
    bin_rows.append(f"<tr><td>{name}</td><td>{len(sel)}</td><td>{np.mean([rows[p]['squeeze'] for p in sel]):+.2f}</td>"
                    f"<td>{sum(rows[p]['squeeze'] > 0 for p in sel)}</td>"
                    f"<td>{np.mean([rows[p]['squeeze_int'] for p in sel]):+.2f}</td></tr>")
diss_rows = "\n".join(
    f"<tr><td>{p}</td><td>{rows[p]['frame']}</td><td>{fmt(rows[p]['squeeze'], 2)}</td><td>{fmt(rows[p]['r_com'], 2)}</td>"
    f"<td>{fmt(rows[p]['lat_r'], 1)}</td></tr>" for p in dissociated)


def with_error(g, d=1):
    return f"{signed(g['mean'], d)} ± {g['se']:.{d}f}"


def srange(s, d=1):
    return f"{s['mean']:.{d}f} ± {s['sd']:.{d}f}"


# ---------------------------------------------------------------------------------------------------

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Force-modified Diels–Alder barriers from MD</title>
<style>/* x3dom 1.8.3 (x3dom.org, MIT/GPL), embedded so the page works offline */
@@X3DOM_CSS@@</style>
<script>/* x3dom 1.8.3 build 7482, embedded */
@@X3DOM_JS@@</script>
<style>
.viz-root {
  color-scheme: light;
  --surface-1: #ffffff; --surface-2: #f6f6f4; --text-primary: #191919; --text-secondary: #666666;
  --grid: #e4e4e1; --rule: #d6d6d2; --flag: #fdf1e8;
  --series-1: #257de0; --series-2: #f47230; --series-3: #00b894;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) .viz-root {
    color-scheme: dark;
    --surface-1: #191919; --surface-2: #222220; --text-primary: #efefef; --text-secondary: #9c9c9c;
    --grid: #333331; --rule: #3c3c39; --flag: #3a2a20;
    --series-1: #338ced; --series-2: #e76624; --series-3: #00a888;
  }
}
:root[data-theme="dark"] .viz-root {
  color-scheme: dark;
  --surface-1: #191919; --surface-2: #222220; --text-primary: #efefef; --text-secondary: #9c9c9c;
  --grid: #333331; --rule: #3c3c39; --flag: #3a2a20;
  --series-1: #338ced; --series-2: #e76624; --series-3: #00a888;
}
body { margin: 0; }
.viz-root { background: var(--surface-1); color: var(--text-primary);
  font: 15px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1000px; margin: 0 auto; padding: 32px 24px 64px; }
h1 { font-size: 1.6rem; margin: 0 0 4px; }
h2.part { font-size: 1.4rem; margin-top: 56px; border-top: 3px solid var(--text-secondary); }
h3 { font-size: 1.05rem; margin: 28px 0 6px; }
.badge { display: inline-block; font-size: 0.75rem; font-weight: 600; padding: 1px 8px; border-radius: 10px;
  border: 1px solid var(--text-secondary); color: var(--text-secondary); vertical-align: middle; }
h2 { font-size: 1.2rem; margin: 40px 0 8px; padding-top: 8px; border-top: 1px solid var(--rule); }
p, li { max-width: 78ch; }
.sub { color: var(--text-secondary); margin: 0 0 24px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 16px 0; }
.tile { background: var(--surface-2); border-radius: 8px; padding: 12px 14px; }
.tile .v { font-size: 1.6rem; font-weight: 600; }
.tile .l { color: var(--text-secondary); font-size: 0.85rem; }
table { border-collapse: collapse; width: 100%; font-size: 0.88rem; margin: 8px 0 16px; }
th, td { text-align: right; padding: 4px 8px; border-bottom: 1px solid var(--grid); font-variant-numeric: tabular-nums; }
th { color: var(--text-secondary); font-weight: 600; }
th:first-child, td:first-child, .left { text-align: left; }
tr.flag td { background: var(--flag); }
.scroll { overflow-x: auto; }
.chart { width: 100%; height: auto; display: block; }
.chart .grid { stroke: var(--grid); stroke-width: 1; }
.chart .axis { stroke: var(--rule); stroke-width: 1; }
.chart .tick, .chart .axis-label { fill: var(--text-secondary); font-size: 12px; }
.chart .conn { stroke: var(--rule); stroke-width: 2; }
.chart circle.mark { stroke: var(--surface-1); stroke-width: 2; cursor: pointer; }
.chart .kde { fill: none; stroke-width: 2.5; }
.chart .ref { stroke: var(--text-secondary); stroke-width: 1.5; stroke-dasharray: 6 4; }
.chart .ref-label { fill: var(--text-secondary); font-size: 12px; }
.swatch-line { width: 18px; height: 0; border-top: 2px dashed var(--text-secondary); display: inline-block; }
.chart .mean { fill: var(--text-primary); }
.swatch-mean { width: 18px; height: 3px; background: var(--text-primary); display: inline-block; }
.legend { display: flex; flex-wrap: wrap; gap: 16px; font-size: 0.88rem; margin: 8px 0 4px; }
.key { display: inline-flex; align-items: center; gap: 6px; }
.swatch { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
.swatch.sq { border-radius: 2px; opacity: 0.7; }
.caveat { color: var(--text-secondary); font-size: 0.85rem; margin-top: 4px; }
#tip { position: fixed; pointer-events: none; background: var(--text-primary); color: var(--surface-1);
  padding: 4px 8px; border-radius: 4px; font-size: 0.82rem; display: none; z-index: 10; }
code { font-size: 0.9em; }
.viewer { display: grid; grid-template-columns: minmax(0, 1fr) 280px; gap: 16px; align-items: start; }
@media (max-width: 760px) { .viewer { grid-template-columns: 1fr; } }
.viewer x3d { width: 100%; height: 460px; border: 1px solid var(--rule); border-radius: 8px; display: block;
  background: #ffffff; }
.controls { display: flex; flex-direction: column; gap: 10px; font-size: 0.9rem; }
.controls fieldset { border: 1px solid var(--rule); border-radius: 6px; padding: 6px 10px; margin: 0; }
.controls legend { color: var(--text-secondary); font-size: 0.8rem; padding: 0 4px; }
.controls label { display: flex; align-items: center; gap: 6px; }
.controls select { width: 100%; padding: 4px; }
.arrow-key { width: 18px; height: 4px; border-radius: 2px; display: inline-block; }
#pair-info { font-size: 0.85rem; }
#pair-info td { padding: 2px 4px; }
.muted { color: var(--text-secondary); }
</style>
</head>
<body class="viz-root">
<main>
<h1>Force-modified Diels–Alder barriers from MD</h1>
<p class="sub">Anthracene + maleic anhydride at 2.5 GPa and 400 K: how the molecules around a reacting pair in UMA
molecular dynamics change its barrier, with and without those molecules present.</p>

<div class="tiles">
  <div class="tile"><div class="v">@@AV_CHANGE@@</div><div class="l"><span class="badge">No shell</span> Barrier change, kcal/mol: isolated pair under the environment force, averaged over 1 ns and held constant (@@AV_N@@ molecule pairs)</div></div>
  <div class="tile"><div class="v">@@FR_CHANGE@@</div><div class="l"><span class="badge">With shell</span> Barrier change, kcal/mol: pair optimized among its real neighbours, outer ones frozen (@@FR_N@@ molecule pairs)</div></div>
  <div class="tile"><div class="v">@@ZERO@@</div><div class="l">Zero-force barrier, gas phase (UMA), kcal/mol</div></div>
  <div class="tile"><div class="v">@@NPAIRS@@</div><div class="l">MD entries: @@NMOL@@ distinct molecule pairs in the last 5 frames of a 1 ns NPT run</div></div>
</div>
<p><b>Without the shell</b> (part 1) the surroundings act on the isolated pair only as a force. <b>With the shell</b> (part 2)
the neighbouring molecules are there.</p>
<p><b>The two estimates disagree in sign, so the effect of the surroundings on this barrier is not settled.</b> The
averaged force lowers it only if the push stays the same all the way to the TS, and a direct test finds that it does
not for individual pairs. The frozen shell raises it, but part of that may come from the neighbours settling differently
around the reactant and the TS. Errors are standard errors over molecule pairs.</p>

<h2>System</h2>
<ul>
  <li>20 anthracene (ANT) + 20 maleic anhydride (MA), 660 atoms, with the UMA model <code>uma-s-1p2p1</code>
      (task omol, charge 0, spin 1).</li>
  <li>1 ns NPT at 400 K and 2.5 GPa; ANT–MA pairs in reactive contact were taken from the last 5 dumped frames
      (@@NPAIRS@@ entries, @@NMOL@@ distinct molecule pairs; the frames are 0.5 ps apart).</li>
  <li>Reference: the gas-phase UMA transition state, used for the atom mapping, the starting point of each TS search
      and the forming bonds.</li>
</ul>

<h2 class="part">1. Without the shell: the pair under a force</h2>
<p>No neighbouring molecules are present in any calculation of this part. The surroundings enter only through the force
F<sub>ext</sub> they exerted on the pair in the MD.</p>
<h3>Method</h3>
<ol>
  <li><b>F_MD</b>: the MD force on each atom of the pair.</li>
  <li><b>F_int</b>: the force from the pair alone (UMA on the isolated pair).</li>
  <li><b>F_ext = F_MD − F_int</b>: the force the environment exerts on the pair.</li>
  <li><b>Projection</b>: of the two molecules' 12 rigid motions only the <i>squeeze</i> (moving them together or apart
      along the line between their centres of mass) keeps its force; the pair's net force and torque, the two shear
      directions and the three relative rotations are removed (mass-weighted), and the forces within each molecule
      are kept.</li>
  <li><b>Internal coordinates</b>: the projected F_ext is expressed as generalized forces on 182 internal coordinates
      (bonds, angles and dihedrals of each molecule plus 12 ANT–MA distances), so it does not depend on orientation.</li>
  <li><b>Optimization under the force</b> with cmcc-reactions (<code>ForceOptimizer.reoptimize_with_force</code>):
      the reactant by BFGS (residual force &lt; 0.01 eV/Å) and the TS by the dimer method from the mapped reference
      TS. The applied force is re-projected (step 4) at every geometry.</li>
  <li><b>Change of the barrier from zero force</b> = [E(TS) − E(R) − W] − E<sub>0</sub>, where E(TS) and
      E(R) are plain UMA energies of the structures optimized under the force and E<sub>0</sub> = @@ZERO@@ kcal/mol is the
      zero-force gas-phase UMA barrier (DFT ωB97M-D3BJ: 19.97). It has two parts:
      <ul>
        <li><b>Strain</b>, E(TS) − E(R) − E<sub>0</sub>: how the force's distortion of the two structures changes their
            energy difference. E(TS) − E(R) is the force-modified barrier of the preprint.</li>
        <li><b>Work of the surroundings</b>, −∫F<sub>ext</sub>·dx: the integral, called W, is the work the environment force
            does on the pair on the way from the reactant to the TS. W &gt; 0 helps the reaction, hence the minus
            sign. To first order in the force, it is the whole effect.</li>
      </ul>
      The split between the two depends on the geometries it is taken at; their sum is the meaningful number.</li>
  <li><b>Path for W</b>: each molecule moves as a body from the reactant to the TS: its centre on a straight line, its
      orientation turning at a constant rate, its small change of shape blended in.</li>
  <li><b>Averaged force</b>: steps 1–5 for every 4 ps of the 1 ns run in which the pair is in contact, averaged per
      molecule pair; steps 6–8 with that average.</li>
  <li><b>TS check</b>: Hessian of UMA plus the applied force; exactly one frequency below −50 cm⁻¹, along which both
      forming C–C bonds shorten together.</li>
</ol>

<h3>Averaged force</h3>
@@CHART_AVERAGED@@
<p><b>Averaged force, held constant: @@AV_CHANGE@@ kcal/mol</b> (@@AV_STRAIN@@ from strain, @@AV_MWORK@@ from
−∫F<sub>ext</sub>·dx); negative in @@AV_NEG@@ of @@AV_N@@ molecule pairs. Averaging removes most of the noise: the two
halves of the run differ by @@HALF_GAP@@ kcal/mol (RMS). Molecule pair @@EXCLUDED@@ is left out because its optimization ended in a
different symmetry-equivalent labelling of the atoms than its force was expressed in. Pairs @@EXTRA@@ are in contact
during the run but not in the last 5 frames, so they have no other results here.</p>
<h3>Single-frame forces, per molecule pair</h3>
@@CHART_BARRIERS@@
<p>Each dot is the change from zero force calculated with the force of one MD frame, and each bar is the mean of that
pair's dots (not a barrier from an averaged force, which is shown above). Over the @@NGROUPS@@ molecule pairs with a bound reactant, the change is
<b>@@CHANGE@@ kcal/mol</b>: @@STRAIN@@ from strain and @@MWORK@@ from −∫F<sub>ext</sub>·dx. It is
negative in @@LOWERED@@ entries.</p>
<p><b>Most of the scatter is thermal noise.</b> For the same two molecules the change varies by @@WITHIN@@ kcal/mol
(standard deviation) between frames 0.5 ps apart, because each entry uses the force of a single MD frame. The error is
therefore taken over molecule pairs, not over the @@NBOUND@@ entries. Pairs @@DISS_LIST@@ are left out: their reactant
dissociated (see below).</p>

<h3>Distribution of the single-frame changes, with and without ∫F<sub>ext</sub>·dx</h3>
@@CHART_HIST@@
<p>Without the integral the barrier drops in @@STRAIN_NEG@@ of @@NBOUND@@ entries and the mean change is
@@STRAIN_ENTRIES@@ kcal/mol (± SD); with it, in @@LOWERED@@, and the mean change is @@CHANGE_ENTRIES@@. Most of the frame-to-frame scatter comes from ∫F<sub>ext</sub>·dx.</p>
<p class="caveat">The @@NBOUND@@ bound entries in 1 kcal/mol bins; the curves are Gaussian kernel density estimates
(Silverman bandwidth) scaled to the counts. Means over entries, so they differ slightly from the means over molecule pairs
above.</p>

<h3>Structures and forces</h3>
<p>The reactant and TS shown here are those of the isolated pair under the force of its own MD frame. Every structure is superposed (mass-weighted) on the reference TS. Forces are those at the MD geometry, rotated
into the same frame; arrows show one force per atom, scaled by the slider. Drag to rotate, scroll to zoom; clicking a
pair in the barrier chart opens it here.</p>
<div class="viewer">
  <x3d id="pair-x3d" showStat="false" showLog="false">
    <scene>
      <viewpoint id="vp" position="@@VP_POS@@" centerOfRotation="@@VP_CENTRE@@" orientation="0 0 1 0" fieldOfView="0.7"></viewpoint>
      <background skyColor="1 1 1"></background>
      <shape><appearance><material emissiveColor="0.35 0.35 0.35"></material></appearance>
        <lineset vertexCount="2 2"><coordinate id="forming-coords" point="0 0 0 0 0 0 0 0 0 0 0 0"></coordinate></lineset></shape>
      @@SCENE@@
    </scene>
  </x3d>
  <div class="controls">
    <label><select id="pair-select">@@PAIR_OPTIONS@@</select></label>
    <fieldset><legend>Structure</legend>
      <label><input type="radio" name="structure" value="md" checked> MD geometry</label>
      <label><input type="radio" name="structure" value="reactant"> Reactant under force</label>
      <label><input type="radio" name="structure" value="ts"> TS under force</label>
    </fieldset>
    <fieldset id="force-box"><legend>Forces at the MD geometry</legend>
      <label><input type="checkbox" data-force="fmd"> <span class="arrow-key" style="background:var(--series-1)"></span> F_MD (total)</label>
      <label><input type="checkbox" data-force="fint"> <span class="arrow-key" style="background:var(--series-2)"></span> F_int (pair alone)</label>
      <label><input type="checkbox" data-force="fext"> <span class="arrow-key" style="background:var(--series-3)"></span> F_ext (environment)</label>
      <label class="muted">Scale <input type="range" id="arrow-scale" min="0.1" max="10" step="0.1" value="5">
        <span id="arrow-scale-value"></span></label>
      <div class="muted" id="force-note"></div>
    </fieldset>
    <div id="pair-info"></div>
  </div>
</div>

<h3>The @@NDISS@@ dissociated pairs</h3>
<p>In these pairs the environment's squeeze points <i>outward</i> in the analysed frame, so under a constant outward
force the isolated pair separates and no barrier can be defined. Three of the four are among the most loosely
contacting pairs (centres of mass about 5 Å apart), where the pair's own repulsion is nearly zero and F_ext along the
line of centres follows the instantaneous thermal force. No shell molecule sits in the gap between ANT and MA in
these pairs. The squeeze is inward on average at every separation:</p>
<table><thead><tr><th class="left">Centre-of-mass distance</th><th>Pairs</th><th>Mean squeeze of F_ext (eV/Å)</th>
<th>Outward</th><th>Mean squeeze of F_int (eV/Å)</th></tr></thead><tbody>@@BIN_ROWS@@</tbody></table>
<table><thead><tr><th class="left">Pair</th><th>Frame</th><th>Squeeze (eV/Å)</th><th>COM distance (Å)</th>
<th>Reactant MA offset from middle ring (Å)</th></tr></thead><tbody>@@DISS_ROWS@@</tbody></table>
<p>Across all pairs F_ext pushes the molecules together in @@INWARD@@ of @@NPAIRS@@ (mean squeeze
@@SQ_EXT@@ eV/Å); the pair's own contact repulsion (F_int, @@SQ_INT@@ eV/Å) balances it, and the total MD force along
the line of centres averages @@SQ_MD@@ eV/Å, as expected under pressure.</p>

<h3>All entries without the shell (single-frame forces)</h3>
<div class="scroll"><table>
<thead><tr><th class="left">Pair</th><th>Molecules</th><th>Frame</th><th>Change from zero force</th><th>Strain</th>
<th>−∫F·dx</th><th>Squeeze (eV/Å)</th><th>Shear (eV/Å)</th>
<th>MA offset, MD (Å)</th><th>MA offset, reactant (Å)</th>
<th>TS valid (n imag, lowest cm⁻¹)</th><th>Note</th></tr></thead>
<tbody>
@@PAIR_TABLE@@
</tbody></table></div>
<p class="caveat">Energies in kcal/mol. Squeeze and shear are F_ext's relative force along and across the line of
centres at the MD geometry (squeeze &lt; 0 pushes together). MA offset: lateral distance of MA's C=C midpoint from the
centre of anthracene's middle ring.</p>

<h2 class="part">2. With the shell: the pair among its neighbours</h2>
<p>The pair is cut out of the MD frame together with every molecule within 6 Å of it. No force is applied; the
neighbours act on the pair themselves, so there is no separate ∫F<sub>ext</sub>·dx term.</p>
<h3>Method</h3>
<ol>
  <li>The molecules touching the pair relax with it; the ones further out stay frozen at their MD positions.</li>
  <li>TS: scan of both forming C–C distances, then a saddle-point search (P-RFO); valid with exactly one imaginary
      frequency in which both bonds form together.</li>
  <li>Reactant: relaxed downhill from the TS, so that both start from one arrangement of the neighbours.</li>
  <li>Barrier = E(TS + shell) − E(R + shell), compared with the gas-phase @@ZERO@@ kcal/mol.</li>
</ol>
<h3>Barrier change per molecule pair</h3>
@@CHART_FROZEN@@
<p><b>Frozen shell: @@FR_CHANGE@@ kcal/mol.</b> Positive in @@FR_POS@@ of @@FR_N@@ molecule pairs. All @@FR_ENTRIES@@ entries gave a valid TS. The barrier grows with how far the shell moved
between reactant and TS (correlation @@SHELL_CORR@@): it averages @@STILL@@ kcal/mol in the @@N_STILL@@ entries
where the shell moved less than 0.25 Å, close to the gas-phase @@ZERO@@, and @@MOVED@@ in the other @@N_MOVED@@. Part of the increase
may therefore be the shell settling into another arrangement rather than the reaction.</p>

<h3>Where the change comes from</h3>
<p>Each barrier is split into the pair alone, the shell alone, and the contact between them, all at the geometries they have
together. The pair's part is given relative to the gas-phase barrier.</p>
<table><thead><tr><th class="left">Mean over entries, kcal/mol</th><th>All @@FR_ENTRIES@@</th><th>Shell moved &lt; 0.25 Å (@@N_STILL@@)</th>
<th>Shell moved more (@@N_MOVED@@)</th></tr></thead><tbody>@@PART_ROWS@@</tbody></table>
<p><b>The increase comes from the neighbours, not from strain in the pair.</b> At the TS the neighbours are less stable among
themselves and hold the pair less favourably, mainly where they rearranged between reactant and TS.</p>
<table><thead><tr><th class="left">Closest gap between van der Waals surfaces, mean (Å)</th><th>Reactant</th><th>TS</th></tr></thead>
<tbody>@@GAP_ROWS@@</tbody></table>
<p>On average the pair does not come closer to the frozen molecules at the TS, so a direct clash with them is not the main cause
(negative gaps are normal tight contacts). The frozen molecules may still act indirectly, by keeping the touching ones from
adjusting; this has not been tested. The means here are over entries, so the total differs slightly from the @@FR_CHANGE@@ over
molecule pairs.</p>

<h3>Is F<sub>ext</sub> constant along the reaction?</h3>
<p>A test of part 1 using the neighbours of part 2.</p>
<p>F<sub>ext</sub> is known only at the MD geometry, where the pair is still unreacted, and W assumes that it stays the
same up to the TS. To test this, each entry's path from reactant to TS was placed back among its MD neighbours in 11
steps, the neighbours touching the pair relaxed at every step, and the real work of the surroundings calculated. The path was
followed in both directions.</p>
@@CHART_CONSTANCY@@
<table><thead><tr><th class="left">Work of the surroundings, kcal/mol (&gt; 0 lowers the barrier)</th><th>Mean</th><th>SD</th>
<th>Correlation with the constant force</th></tr></thead><tbody>@@ENV_ROWS@@</tbody></table>
<p>For an individual entry the constant force does not predict the real work. The means agree for the motions the force
method keeps (squeeze and changes within each molecule), but the total depends on the direction the path is followed
(typically by @@PASS_GAP@@ kcal/mol) because the neighbours settle differently. The test used the single-frame forces, not the averaged ones, and
paths optimized without the neighbours.</p>

<h3>All entries with the shell</h3>
<div class="scroll"><table>
<thead><tr><th class="left">Pair</th><th>Molecules</th><th>Frame</th><th>Barrier</th><th>Change from gas phase</th>
<th>Pair</th><th>Shell</th><th>Contact</th><th>Shell movement, reactant to TS (Å, RMS)</th></tr></thead>
<tbody>
@@FROZEN_TABLE@@
</tbody></table></div>
<p class="caveat">Energies in kcal/mol. Pair, shell and contact are the parts of the change. Shell movement: that of the
relaxing neighbours.</p>

<h2 class="part">3. Without and with the shell compared</h2>
<p>Both methods estimate the same thing: how much the surroundings change the barrier of a given pair of molecules. If they
agreed, the two dots in each row would sit on top of each other. The longer the line between them, the more they disagree.</p>
@@CHART_METHODS@@
<p><b>They do not agree.</b> Without the shell, the barrier is lower than in the gas phase in @@NO_SHELL_NEG@@ of the
@@N_BOTH@@ molecule pairs (by almost nothing in pair A); with it, the barrier is higher in @@OPPOSITE@@ of them. Nor do they agree on which pairs are affected most (correlation @@METHOD_CORR@@). Rows
are sorted by the result with the shell; only pairs with both results are shown.</p>

<h2>Caveats</h2>
<ul>
  <li><b>Thermal noise.</b> Each MD geometry is a 400 K snapshot: the total MD force is @@FMD_RANGE@@ eV/Å per atom (RMS)
      against @@FEXT_RANGE@@ eV/Å for F_ext. Only the averaged force separates the steady push from that noise.</li>
  <li><b>Relaxation from the MD geometry.</b> The reactant relaxes away from the MD snapshot because the total force
      there is not zero (a thermal snapshot).</li>
  <li><b>Constant force.</b> W takes the force at the MD geometry as constant up to the TS, which the test above does not
      support for individual entries.</li>
  <li><b>One shell arrangement at a time.</b> The frozen shell finds the nearest minimum of the neighbours at 0 K, not
      their thermal average, and its outer molecules cannot give way.</li>
</ul>

<h2>Next</h2>
<ul>
  <li><b>Two-way shell check.</b> Reactant and TS searched again from each other's shell arrangement, to separate the
      shell's settling from the reaction.</li>
  <li><b>Loaded boundary</b> instead of a rigid outer shell: outer molecules free to move under their MD forces.</li>
  <li><b>Umbrella sampling</b>, which averages over the neighbours' arrangements and gives a free-energy barrier.</li>
  <li><b>Larger systems</b> (≥ 1,320 atoms) and more frames per pair.</li>
</ul>

</main>
<div id="tip" role="tooltip"></div>
<script type="application/json" id="viewer-data">@@DATA@@</script>
<script>
(function () {
  var tip = document.getElementById('tip');
  document.querySelectorAll('.mark').forEach(function (el) {
    el.addEventListener('mousemove', function (e) {
      tip.textContent = el.dataset.tip; tip.style.display = 'block';
      tip.style.left = (e.clientX + 12) + 'px'; tip.style.top = (e.clientY - 28) + 'px';
    });
    el.addEventListener('mouseleave', function () { tip.style.display = 'none'; });
  });

  var D = JSON.parse(document.getElementById('viewer-data').textContent);
  window.pickAtom = function () {};            // McUtils spheres call this on click
  function node(id) { return document.getElementById(id); }
  function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
  function scale(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
  function mid(a, b) { return scale(add(a, b), 0.5); }
  function norm(a) { return Math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
  function unit(a) { var n = norm(a); return n > 1e-12 ? scale(a, 1 / n) : [0, 0, 0]; }
  function vec(v) { return v.map(function (x) { return x.toFixed(5); }).join(' '); }
  function alignY(d) {
    var y = [0, 1, 0], axis = cross(y, d), s = norm(axis), c = dot(y, d);
    if (s < 1e-9) return c > 0 ? [1, 0, 0, 0] : [1, 0, 0, Math.PI];
    return [axis[0] / s, axis[1] / s, axis[2] / s, Math.atan2(s, c)];
  }
  // the builder page's per-atom placement (chemistry.anthracene_ma.viewer): spheres at atoms, bond cylinders between
  function showPerAtom(P) {
    D.spheres.forEach(function (s) { var e = node(s.id + '-transform'); if (e) e.setAttribute('translation', vec(P[s.atom])); });
    D.cylinders.forEach(function (c) {
      var pi = P[c.i], pj = P[c.j], bond = sub(pj, pi), length = norm(bond), e1 = unit(bond);
      var helper = c.k >= 0 ? sub(P[c.k], pi) : (Math.abs(e1[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0]);
      var e2 = unit(sub(helper, scale(e1, dot(helper, e1)))), e3 = cross(e1, e2);
      var centre = add(add(pi, scale(bond, c.t)), add(scale(e2, c.o2), scale(e3, c.o3)));
      var e = node(c.id + '-transform'), cyl = node(c.id);
      if (!e) return;
      e.setAttribute('translation', vec(centre));
      e.setAttribute('rotation', vec(alignY(e1)));
      if (cyl) cyl.setAttribute('height', (c.s * length).toFixed(5));
    });
  }
  function showForming(P) {         // a line for each forming C...C pair; a bond cylinder below 1.9 A
    var line = [];
    D.forming.forEach(function (pair, k) {
      var a = P[pair[0]], b = P[pair[1]], d = norm(sub(b, a)), bond = d < 1.9;
      line.push(a, bond ? a : b);
      var sw = node('forming-bond-switch-' + k), t = node('forming-bond-' + k);
      if (!sw || !t) return;
      sw.setAttribute('whichChoice', bond ? '0' : '-1');
      if (bond) {
        var r = t.getAttribute('scale').split(/\s+/)[0];
        t.setAttribute('translation', vec(mid(a, b)));
        t.setAttribute('rotation', vec(alignY(unit(sub(b, a)))));
        t.setAttribute('scale', r + ' ' + d.toFixed(5) + ' ' + r);
      }
    });
    node('forming-coords').setAttribute('point', line.map(vec).join(' '));
  }
  function setArrow(kind, i, origin, v) {
    var sw = node(kind + '-arrow-switch-' + i), length = norm(v);
    if (!sw) return;
    if (length < 0.03) { sw.setAttribute('whichChoice', '-1'); return; }
    var head = Math.min(0.3, 0.45 * length), shaft = length - head;
    node(kind + '-arrow-' + i).setAttribute('translation', vec(origin));
    node(kind + '-arrow-' + i).setAttribute('rotation', vec(alignY(unit(v))));
    node(kind + '-arrow-' + i + '-shaft').setAttribute('translation', '0 ' + (shaft / 2).toFixed(4) + ' 0');
    node(kind + '-arrow-' + i + '-shaft').setAttribute('scale', '0.045 ' + Math.max(shaft, 1e-4).toFixed(4) + ' 0.045');
    node(kind + '-arrow-' + i + '-head').setAttribute('translation', '0 ' + (shaft + head / 2).toFixed(4) + ' 0');
    node(kind + '-arrow-' + i + '-head').setAttribute('scale', '1 ' + (head / 0.3).toFixed(4) + ' 1');
    sw.setAttribute('whichChoice', '0');
  }
  function hideArrows(kind) {
    for (var i = 0; i < D.symbols.length; i++) { var sw = node(kind + '-arrow-switch-' + i); if (sw) sw.setAttribute('whichChoice', '-1'); }
  }
  var select = node('pair-select'), scaleInput = node('arrow-scale');
  function structure() { return document.querySelector('input[name=structure]:checked').value; }
  function fmt(v, d) { return Number(v).toFixed(d); }
  function signed(v) { return (v < 0 ? '\u2212' : '+') + Math.abs(v).toFixed(1); }
  function render() {
    var p = D.pairs[select.value], info = D.info[select.value], s = structure(), P = p[s], k = parseFloat(scaleInput.value);
    showPerAtom(P);
    showForming(P);
    node('arrow-scale-value').textContent = k.toFixed(2) + ' Å per eV/Å';
    var forcesOn = s === 'md';
    document.querySelectorAll('[data-force]').forEach(function (box) {
      box.disabled = !forcesOn;
      var kind = box.dataset.force;
      if (forcesOn && box.checked) {
        p[kind].forEach(function (f, i) { setArrow(kind, i, P[i], scale(f, k)); });
      } else { hideArrows(kind); }
    });
    node('force-note').textContent = forcesOn ? '' : 'Forces are defined at the MD geometry; select it to show them.';
    var d = D.forming.map(function (pair) { return norm(sub(P[pair[1]], P[pair[0]])); });
    node('pair-info').innerHTML = '<table>' +
      '<tr><td class="left">Frame</td><td>' + info.frame + '</td></tr>' +
      '<tr><td class="left">Forming C…C (Å)</td><td>' + fmt(d[0], 2) + ', ' + fmt(d[1], 2) + '</td></tr>' +
      '<tr><td class="left">Molecule pair</td><td>' + info.group + '</td></tr>' +
      '<tr><td class="left">Barrier change from zero force</td><td>' + (info.dissociated ? 'dissociated' : signed(info.change) + ' kcal/mol') + '</td></tr>' +
      (info.dissociated ? '' : '<tr><td class="left">Strain / −∫F·dx</td><td>' + signed(info.strain) + ' / ' + signed(-info.work) + '</td></tr>') +
      '<tr><td class="left">TS check</td><td>' + (info.valid ? 'valid' : 'not valid') + ', ' + fmt(info.lowest, 0) + ' cm⁻¹</td></tr>' +
      '<tr><td class="left">Squeeze of F_ext</td><td>' + fmt(info.squeeze, 2) + ' eV/Å</td></tr>' +
      '<tr><td class="left">RMS F_MD / F_int / F_ext</td><td>' + fmt(info.f_md_rms, 2) + ' / ' + fmt(info.f_int_rms, 2) +
      ' / ' + fmt(info.f_ext_rms, 2) + ' eV/Å</td></tr></table>';
  }
  select.addEventListener('change', render);
  scaleInput.addEventListener('input', render);
  document.querySelectorAll('input[name=structure], [data-force]').forEach(function (el) { el.addEventListener('change', render); });
  document.querySelectorAll('.pick').forEach(function (el) {
    el.addEventListener('click', function () {
      select.value = el.dataset.pair; render();
      node('pair-x3d').scrollIntoView({behavior: 'smooth', block: 'center'});
    });
  });
  function start() { render(); }
  if (window.x3dom && x3dom.runtime) { document.addEventListener('DOMContentLoaded', start); window.addEventListener('load', start); }
  else { window.addEventListener('load', start); }
})();
</script>
</body>
</html>
"""

VENDOR = HERE / "vendor"
X3DOM_JS = (VENDOR / "x3dom-full-1.8.3.js").read_text(encoding="utf-8").replace("</script", "<\\/script")
X3DOM_CSS = (VENDOR / "x3dom-1.8.3.css").read_text(encoding="utf-8")
env_names = {"constant": "∫F<sub>ext</sub>·dx with the force held constant", "projected": "Real, only the motions the force method keeps (backward)",
             "forward": "Real, all motions, reactant to TS", "backward": "Real, all motions, TS back to reactant"}
both = [g for g in frozen_groups if g in averaged]
method_correlation = np.corrcoef([averaged[g]["mean"]["change"] for g in both], [frozen_groups[g] for g in both])[0, 1]


def entries(key):
    v = np.array([rows[i][key] for i in bound])
    return f"{signed(v.mean())} ± {v.std(ddof=1):.1f}"


replacements = {
    "@@PART_ROWS@@": part_rows, "@@GAP_ROWS@@": gap_rows, "@@CHART_AVERAGED@@": chart_averaged, "@@CHART_FROZEN@@": chart_frozen, "@@FROZEN_TABLE@@": frozen_table,
    "@@FR_POS@@": str(sum(v > 0 for v in frozen_groups.values())), "@@N_BOTH@@": str(len(both)),
    "@@NO_SHELL_NEG@@": str(sum(averaged[g]["mean"]["change"] < 0 for g in both)),
    "@@OPPOSITE@@": str(sum(averaged[g]["mean"]["change"] < 0 < frozen_groups[g] for g in both)),
    "@@METHOD_CORR@@": f"{method_correlation:.2f}", "@@STRAIN_ENTRIES@@": entries("strain"),
    "@@CHANGE_ENTRIES@@": entries("change"), "@@STRAIN_NEG@@": str(sum(rows[i]["strain"] < 0 for i in bound)),
    "@@AV_CHANGE@@": with_error(AV["change"]), "@@AV_STRAIN@@": with_error(AV["strain"]),
    "@@AV_MWORK@@": with_error(AV["minus_work"]), "@@AV_N@@": str(AV["change"]["n"]),
    "@@AV_NEG@@": str(sum(v["mean"]["change"] < 0 for v in averaged.values())), "@@HALF_GAP@@": f"{half_gap:.1f}",
    "@@EXTRA@@": " and ".join(sorted(set(letters.values()) - {r["group"] for r in rows.values()})),
    "@@EXCLUDED@@": ", ".join(excluded), "@@FR_CHANGE@@": with_error(FR), "@@FR_N@@": str(FR["n"]),
    "@@FR_ENTRIES@@": str(len(frozen)), "@@SHELL_CORR@@": f"{shell_correlation:.2f}", "@@STILL@@": f"{np.mean(still):.1f}",
    "@@N_STILL@@": str(len(still)), "@@MOVED@@": f"{np.mean(moved):.1f}", "@@N_MOVED@@": str(len(moved)),
    "@@PASS_GAP@@": f"{pass_gap:.1f}", "@@CHART_METHODS@@": chart_methods, "@@CHART_CONSTANCY@@": chart_constancy,
    "@@ENV_ROWS@@": "".join(f"<tr><td>{name}</td><td>{signed(EN[k]['mean'])}</td><td>{EN[k]['sd']:.1f}</td>"
                            f"<td>{'–' if k == 'constant' else signed(correlation[k], 2)}</td></tr>" for k, name in env_names.items()),
    "@@NPAIRS@@": str(len(pairs)), "@@NVALID@@": f"{n_valid}/{len(pairs)}", "@@NBOUND@@": str(len(bound)),
    "@@NDISS@@": str(len(dissociated)), "@@CHANGE@@": with_error(G["change"]),
    "@@STRAIN@@": with_error(G["strain"]), "@@MWORK@@": with_error(G["minus_work"]), "@@NGROUPS@@": str(len(groups)),
    "@@NMOL@@": str(len({r["group"] for r in rows.values()})), "@@WITHIN@@": f"{G['change']['within']:.1f}",
    "@@DISS_LIST@@": ", ".join(map(str, dissociated)),
    "@@LOWERED@@": f"{lowered}/{len(bound)}",
    "@@ZERO@@": f"{UMA_ZERO_FORCE_KCAL:.2f}",
    "@@INWARD@@": str(inward), "@@SQ_EXT@@": f"{S['squeeze']['mean']:+.2f}",
    "@@SQ_INT@@": f"{S['squeeze_int']['mean']:+.2f}", "@@SQ_MD@@": f"{S['squeeze_md']['mean']:+.2f}",
    "@@FMD_RANGE@@": f"{fmd_s['lo']:.1f}–{fmd_s['hi']:.1f}", "@@FEXT_RANGE@@": f"{fext_s['lo']:.2f}–{fext_s['hi']:.2f}",
    "@@CHART_BARRIERS@@": chart_barriers, "@@CHART_HIST@@": chart_hist,
    "@@VP_POS@@": " ".join(f"{v:.3f}" for v in centre + np.array([0.0, 0.0, 24.0])),
    "@@VP_CENTRE@@": " ".join(f"{v:.3f}" for v in centre),
    "@@SCENE@@": viewer_scene, "@@PAIR_OPTIONS@@": pair_options,
    "@@BIN_ROWS@@": "\n".join(bin_rows), "@@DISS_ROWS@@": diss_rows, "@@PAIR_TABLE@@": pair_table,
    "@@DATA@@": json.dumps(viewer_data).replace("</", "<\\/"),
}
page = PAGE
for key, value in replacements.items():
    page = page.replace(key, value)
page = page.replace("@@X3DOM_CSS@@", X3DOM_CSS).replace("@@X3DOM_JS@@", X3DOM_JS)
OUT.write_text(page, encoding="utf-8")
OUT.with_suffix(".json").write_text(json.dumps({"pairs": rows, "dissociated": dissociated, "molecule_pair_means": G,
                                                "zero_force_barrier": UMA_ZERO_FORCE_KCAL,
                                                "averaged_force": averaged, "averaged_force_means": AV,
                                                "averaged_force_excluded": excluded, "constant_force_test": environment,
                                                "constant_force_test_means": EN, "frozen_shell": frozen,
                                                "frozen_shell_mean": FR, "letters": {g: k for k, g in letters.items()}}, default=float, indent=1),
                                    encoding="utf-8")
left = sorted(set(re.findall(r"@@[A-Z_]+@@", page)))
if left:
    sys.exit(f"unfilled placeholders: {left}")
print("wrote", OUT, f"({OUT.stat().st_size / 1e6:.2f} MB)")
