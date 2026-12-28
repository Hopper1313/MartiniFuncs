"""Figures for the 2-page UMA -> PaiNN distillation report (System 1: CPD + N4T; System 2: anthracene + MA).

    python make_figures.py   ->  fig1_speed.pdf, fig2_accuracy.pdf, fig3_products_shear.pdf (+ .png previews)

Inputs: plot-ready JSON in MartiniFuncs/reports/builders/uma_distillation_summary/data (acc.json = System 1 exp02
student; antma.json = System 2 exp02-recipe student) and numbers copied from the two facts files in this folder
(ant_ma_facts.md, cpd_n4t_facts.md), which cite the logs/results they come from.
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
DATA = Path(r"C:\Users\nicho\Documents\Martini collab\MartiniFuncs\reports\builders\uma_distillation_summary\data")
acc = json.load(open(DATA / "acc.json"))          # System 1, exp02
antma = json.load(open(DATA / "antma.json"))      # System 2, exp02 recipe ("base")
scal = json.load(open(DATA / "scaling.json"))

NS_DAY = 0.5e-6 * 86400            # steps/s -> ns/day at 0.5 fs
INK, INK2, MUTED, GRID = "#191919", "#4d4d4d", "#8a8a8a", "#e6e6e6"
S1, S2 = "#257de0", "#f47230"                      # systems
MODEL = {"UMA": ("#3d3d3d", "o"), "exp01": ("#ee7fac", "v"), "exp02": ("#6a4ce2", "s"),
         "A": ("#008a17", "D"), "B": ("#f2a600", "^")}

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.3, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 1.4, "lines.markersize": 4,
})
FULL = 7.2        # inches, two-column text width


def tag(ax, letter):
    ax.text(-0.2, 1.06, letter, transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom")


def grid(ax, axis="both"):
    ax.grid(True, axis=axis, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(HERE / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    print("wrote", name)


# ------------------------------------------------------------------ Fig. 1: speed
def fig1():
    fc226 = {1360: {1: 24.424, 8: 51.527, 16: 43.551, 32: 38.443},
             4080: {1: 9.300, 8: 40.670, 16: 41.902, 32: 36.814},
             10880: {1: 3.570, 8: 20.509, 16: 27.285, 32: 30.049},
             36720: {8: 6.488, 16: 9.985, 32: 13.247}}
    # System-1 student, best of min-image / cell list, 1 H200 (cpd_n4t_facts 2.5)
    s1_atoms = np.array([1360, 2720, 4080, 5440, 8160, 10880, 12240, 16320, 24480, 36720, 87040])
    s1_sps = np.array([166.7, 99.9, 71.9, 59.1, 40.8, 31.4, 29.0, 21.8, 15.2, 10.1, 4.2])
    st = scal["student"]["sys2"]
    s2_atoms = np.array([1320, 3960, 10560, 35640, 84480])
    s2_sps = np.array([np.nanmax([a if a is not None else np.nan, b if b is not None else np.nan])
                       for a, b in zip(st["minimage"]["sps"], st["cell"]["sps"])])

    fig, axs = plt.subplots(1, 3, figsize=(FULL, 1.8), gridspec_kw={"wspace": 0.42})
    # (a) UMA strong scaling
    ax = axs[0]
    ramp = ["#9cc4f2", "#5a9be6", "#1f6fd0", "#0b3f80"]           # one hue, light -> dark = size
    label_dy = {1360: 1.12, 4080: 0.92, 10880: 0.82, 36720: 1.0}     # nudge the two labels that meet at 32 GPUs
    for (n, d), c in zip(fc226.items(), ramp):
        g = sorted(d)
        y = [d[k] * NS_DAY for k in g]
        ax.plot(g, y, color=c, marker="o", ms=3.5, mec="white", mew=0.6, zorder=3)
        ax.text(g[-1] * 1.12, y[-1] * label_dy[n], f"{n:,}", va="center", fontsize=6.3, color=INK2)
    ax.axvspan(12, 40, color="#f2f2f2", zorder=0, lw=0)
    ax.text(13.5, 0.115, "multi-node", fontsize=6, color=MUTED)
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks([1, 8, 16, 32], ["1", "8", "16", "32"]); ax.minorticks_off()
    ax.set_yticks([0.1, 0.3, 1, 3], ["0.1", "0.3", "1", "3"])
    ax.set_xlim(0.8, 60); ax.set_ylim(0.1, 4)
    ax.set_xlabel("H200 GPUs"); ax.set_ylabel("ns/day (UMA, 0.5 fs)")
    ax.set_title("UMA-S-1.2.1 strong scaling", loc="left")
    ax.text(0.99, 0.86, "atoms", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.3, color=MUTED)
    grid(ax); tag(ax, "a")

    # (b) throughput vs size: student on 1 GPU vs UMA
    ax = axs[1]
    uma_best = {n: max(d.values()) for n, d in fc226.items()}
    uma_1 = {n: d[1] for n, d in fc226.items() if 1 in d}
    ax.plot(list(uma_best), [v * NS_DAY for v in uma_best.values()], color=MODEL["UMA"][0], marker="o",
            ms=3.5, mec="white", mew=0.6, label="UMA, best of 1–32 GPUs", zorder=3)
    ax.plot(list(uma_1), [v * NS_DAY for v in uma_1.values()], color=MODEL["UMA"][0], ls=(0, (2, 2)),
            marker="o", ms=3, mfc="white", mew=0.8, label="UMA, 1 GPU", zorder=3)
    ax.plot(s1_atoms, s1_sps * NS_DAY, color=S1, marker="s", ms=3.2, mec="white", mew=0.5,
            label="student, 1 GPU (Sys. 1)", zorder=4)
    ax.plot(s2_atoms, s2_sps * NS_DAY, color=S2, marker="^", ms=3.6, mec="white", mew=0.5,
            label="student, 1 GPU (Sys. 2)", zorder=4)
    ax.text(1100, 0.104, "UMA 1 GPU: out of memory at 36,720", fontsize=5.8, color=MUTED, va="bottom")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1000, 1.2e5); ax.set_ylim(0.1, 12)
    ax.set_yticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
    ax.set_xlabel("atoms"); ax.set_ylabel("ns/day (0.5 fs)")
    ax.set_title("Throughput vs system size", loc="left")
    ax.legend(loc="upper right", handlelength=2.2)
    grid(ax); tag(ax, "b")

    # (c) cost per atom-step
    ax = axs[2]
    ax.plot(s1_atoms, 1e6 / (s1_sps * s1_atoms), color=S1, marker="s", ms=3.2, mec="white", mew=0.5,
            label="student (Sys. 1)")
    ax.plot(s2_atoms, 1e6 / (s2_sps * s2_atoms), color=S2, marker="^", ms=3.6, mec="white", mew=0.5,
            label="student (Sys. 2)")
    n = np.array(list(uma_1)); ax.plot(n, 1e6 / (np.array(list(uma_1.values())) * n), color=MODEL["UMA"][0],
                                        ls=(0, (2, 2)), marker="o", ms=3, mfc="white", mew=0.8, label="UMA, 1 GPU")
    ax.axhline(2.7, color=MUTED, lw=0.6, ls=":")
    ax.text(1.05e5, 2.35, "≈2.7 µs", ha="right", va="top", fontsize=6, color=MUTED)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1000, 1.2e5); ax.set_ylim(1.5, 60)
    ax.set_yticks([2, 5, 10, 20, 50], ["2", "5", "10", "20", "50"]); ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xlabel("atoms"); ax.set_ylabel("µs per atom per step (1 GPU)")
    ax.set_title("Cost per atom", loc="left")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.55))
    grid(ax); tag(ax, "c")
    save(fig, "fig1_speed")


# ------------------------------------------------------------------ Fig. 2: accuracy
def fig2():
    fig, axs = plt.subplots(1, 4, figsize=(FULL, 1.55), gridspec_kw={"wspace": 0.55,
                                                                   "width_ratios": [1, 1, 1, 1.55]})
    sys = [("Sys. 1", S1, acc["ind"], acc["shear"], "s"), ("Sys. 2", S2, antma["ind"], antma["shear"], "^")]

    def parity(ax, lim, ticks, unit, title, getter, letter, note):
        ax.plot(lim, lim, color=MUTED, lw=0.6, zorder=1)
        for name, c, ind, sh, mk in sys:
            p = np.asarray(getter(ind, sh))
            ax.scatter(p[:, 0], p[:, 1], s=2.2, color=c, alpha=0.45, lw=0, zorder=2, rasterized=True)
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
        ax.set_xticks(ticks); ax.set_yticks(ticks)
        ax.set_xlabel(f"UMA {unit}"); ax.set_ylabel(f"student {unit}")
        ax.set_title(title, loc="left")
        ax.text(0.04, 0.97, note, transform=ax.transAxes, va="top", fontsize=5.9, linespacing=1.35)
        grid(ax); tag(ax, letter)

    parity(axs[0], (-6.5, 6.5), [-6, -3, 0, 3, 6], "force (eV/Å)", "Forces",
           lambda i, s: i["force"], "a",
           f"MAE  {acc['ind']['force_mae_meV']:.1f} | {antma['ind']['force_mae_meV']:.1f} meV/Å")
    parity(axs[1], (0, 34), [0, 10, 20, 30], "P (kbar)", "Pressure",
           lambda i, s: np.asarray(i["pressure"]) / 1000, "b",
           f"bias  {acc['ind']['p_bias']:+.0f} | {antma['ind']['p_bias']:+.0f} bar")
    parity(axs[2], (-7, 2), [-6, -4, -2, 0, 2], r"$P_{xy}$ (kbar)", "Sheared, held out",
           lambda i, s: np.c_[s["uma"], s["student"]] / 1000, "c",
           f"r  {acc['shear']['corr']:.4f} | {antma['shear']['corr']:.4f}")
    # legend for systems on (a)
    for name, c, *_ in sys:
        axs[0].scatter([], [], s=10, color=c, label=name)
    axs[0].legend(loc="lower right", handletextpad=0.1, borderaxespad=0.1)

    # (d) density error vs UMA, all boxes
    ax = axs[3]
    cats = ["0", "25", "100", "0", "25", "100"]       # % conversion to adduct
    dev = {  # percent vs UMA (facts files); None = not measured
        "exp01": [-0.28, None, None, None, None, None],
        "exp02": [-0.05, None, None, -0.09, +0.20, +1.11],
        "A":     [+0.02, +0.15, +0.01, None, -0.11, -0.01],
        "B":     [None, None, None, None, -0.04, +0.05],
    }
    off = {"exp01": -0.24, "exp02": -0.08, "A": 0.08, "B": 0.24}
    x = np.array([0, 1, 2, 3.6, 4.6, 5.6])
    ax.axhline(0, color=INK2, lw=0.6)
    ax.axvspan(3.0, 6.2, color="#f5f5f5", zorder=0, lw=0)
    for m, vals in dev.items():
        c, mk = MODEL[m]
        xs = [xi + off[m] for xi, v in zip(x, vals) if v is not None]
        ys = [v for v in vals if v is not None]
        ax.scatter(xs, ys, s=14, color=c, marker=mk, edgecolor="white", lw=0.4, zorder=3,
                   label={"exp02": "exp02 / base"}.get(m, m))
    ax.text(5.6 - 0.08 - 0.15, 1.11, "+1.11%", ha="right", va="center", fontsize=5.8, color=INK2)
    ax.set_xticks(x, cats, fontsize=6)
    ax.text(1, -0.16, "Sys. 1", ha="center", va="top", fontsize=6.3, color=INK2, transform=ax.get_xaxis_transform())
    ax.text(4.6, -0.16, "Sys. 2", ha="center", va="top", fontsize=6.3, color=INK2, transform=ax.get_xaxis_transform())
    ax.text(6.3, -0.10, "% adduct", ha="left", va="top", fontsize=5.8, color=MUTED, clip_on=False, transform=ax.get_xaxis_transform())
    ax.set_xlim(-0.5, 6.2); ax.set_ylim(-0.4, 1.25)
    ax.set_ylabel("NPT density vs UMA (%)")
    ax.set_title("Density vs UMA", loc="left")
    ax.legend(loc="upper left", ncol=1, handletextpad=0.1, borderaxespad=0.1, labelspacing=0.3)
    grid(ax, "y"); tag(ax, "d")
    save(fig, "fig2_accuracy")


# ------------------------------------------------------------------ Fig. 3: adducts, flow, stiffness
def fig3():
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 1.85), gridspec_kw={"wspace": 0.42, "width_ratios": [1.6, 1, 1]})
    # (a) flow stress at 1e9 /s: replicas + mean +/- SEM (SEMs as reported in the facts files)
    ax = axs[0]
    flow = [("Sys. 1", [("UMA", [1371, 1407, 1575, 1579], 55), ("exp02", [965, 1285, 1012], 100),
                        ("A", [1278, 1283, 1205, 1687, 1269, 1489, 1269, 1062], 67)]),
            ("Sys. 2", [("UMA", [1694, 2118], 212), ("exp02", [1750, 1752, 2108, 1483, 1996, 1695, 1817, 1942], 69),
                        ("A", [1871, 1485, 1816, 2126, 2056, 1680, 1650, 1784], 75),
                        ("B", [1795, 1760, 1810, 1505, 1467, 1709, 1634, 2052], 66)])]
    rng = np.random.default_rng(3)
    xpos, xlab = 0.0, []
    for gi, (sysname, models) in enumerate(flow):
        x0 = xpos
        uma_mean = np.mean(models[0][1])
        for m, vals, sem in models:
            c, mk = MODEL[m]
            jit = rng.uniform(-0.13, 0.13, len(vals))
            ax.scatter(xpos + jit, vals, s=7, color=c, marker=mk, alpha=0.55, lw=0, zorder=2)
            mu = np.mean(vals)
            ax.errorbar(xpos + 0.3, mu, yerr=sem, fmt=mk, color=c, ms=4.2, mec="white", mew=0.5,
                        elinewidth=1.0, capsize=1.8, zorder=3)
            if m != "UMA":
                ax.text(xpos + 0.3, mu - sem - 70, f"{100 * (mu / uma_mean - 1):+.0f}%", ha="center", va="top",
                        fontsize=5.8, color=INK2)
            xlab.append((xpos + 0.15, {"exp02": "exp02" if gi == 0 else "base"}.get(m, m)))
            xpos += 1
        ax.text((x0 + xpos - 1) / 2 + 0.15, 2380, sysname,
                ha="center", fontsize=6.3, color=INK2)
        xpos += 0.6
    ax.set_xticks([p for p, _ in xlab], [l for _, l in xlab], fontsize=6.3)
    ax.set_xlim(-0.5, xpos - 0.6 + 0.2); ax.set_ylim(800, 2480)
    ax.axvline(2.95, color=GRID, lw=0.8)
    ax.set_ylabel(r"flow stress $\tau=-\langle P_{xy}\rangle$ (bar)")
    ax.set_title(r"Shear flow at $10^9$ s$^{-1}$ (replicas, mean ± SEM)", loc="left")
    grid(ax, "y"); tag(ax, "a")

    # (b) adduct boxes, held-out NPT frames: force MAE, reactant-only student vs candidate A (log)
    ax = axs[1]
    sets = ["25%", "100%", "25%", "100%"]
    e02 = [135.7, 493.2, 176.9, 644.2]; eA = [12.7, 12.1, 15.5, 14.6]     # Sys. 1, Sys. 2 (job 1579492)
    x = np.array([0, 1, 2.4, 3.4]); w = 0.34
    for xs, vals, m in ((x - w / 2 - 0.02, e02, "exp02"), (x + w / 2 + 0.02, eA, "A")):
        ax.bar(xs, vals, w, color=MODEL[m][0], zorder=2, label={"exp02": "reactants only (exp02 / base)",
                                                               "A": "candidate A (+ adducts, flow)"}[m])
    for xi, v in zip(x, e02):
        ax.text(xi - w / 2 - 0.02, v * 1.12, f"{v:.0f}", ha="center", fontsize=5.6, color=INK2)
    for xi, v in zip(x, eA):
        ax.text(xi + w / 2 + 0.02, v * 1.12, f"{v:.0f}", ha="center", fontsize=5.6, color=INK2)
    ax.set_yscale("log"); ax.set_ylim(5, 5000)
    ax.set_yticks([10, 30, 100, 300, 1000], ["10", "30", "100", "300", "1000"]); ax.minorticks_off()
    ax.set_xticks(x, sets, fontsize=6.3)
    for xc, lab in ((0.5, "Sys. 1"), (2.9, "Sys. 2")):
        ax.text(xc, -0.15, lab + " adduct", ha="center", va="top", fontsize=6.3, color=INK2, transform=ax.get_xaxis_transform())
    ax.set_ylabel("force MAE vs UMA (meV/Å)")
    ax.set_title("Adduct boxes, held out", loc="left")
    ax.legend(loc="upper left", borderaxespad=0.1)
    grid(ax, "y"); tag(ax, "b")

    # (c) rigid-molecule elastic constants: student / UMA - 1
    ax = axs[2]
    consts = [r"$C_{11}$", r"$C_{12}$", r"$C_{44}$", r"$B$"]
    rows = [("Sys. 1 exp02", "exp02", [0.983, 1.020, 0.966, 0.996], [0.001, 0.002, 0.002, 0.001], S1),
            ("Sys. 1 A", "A", [0.987, 1.013, 0.974, 0.996], None, S1),      # job 1579494 (cpd_n4t correction)
            ("Sys. 2 base", "exp02", [0.985, 1.011, 0.972, 0.996], [0.002, 0.003, 0.002, 0.002], S2),
            ("Sys. 2 A", "A", [0.990, 1.005, 0.979, 0.996], [0.001, 0.002, 0.002, 0.001], S2),      # job 1579492
            ("Sys. 2 B", "B", [0.991, 1.004, 0.982, 0.996], [0.001, 0.003, 0.002, 0.002], S2)]
    x = np.arange(4)
    offs = [-0.3, -0.15, 0.0, 0.15, 0.3]
    ax.axhline(0, color=INK2, lw=0.6)
    for (lab, m, r, e, sc), o in zip(rows, offs):
        c, mk = MODEL[m]
        y = (np.array(r) - 1) * 100
        ax.errorbar(x + o, y, yerr=None if e is None else np.array(e) * 100, fmt=mk, color=c,
                    mfc=c if sc == S1 else "white", mec=c, mew=0.9, ms=4.2, elinewidth=0.8, capsize=1.5,
                    lw=0, zorder=3, label=lab)
    ax.set_xticks(x, consts)
    ax.set_ylim(-4.5, 5); ax.set_xlim(-0.5, 3.5)
    ax.set_ylabel("student vs UMA (%)")
    ax.set_title("Intermolecular stiffness (rigid molecules)", loc="left")
    ax.legend(loc="upper right", handletextpad=0.1, borderaxespad=0.1, labelspacing=0.25)
    grid(ax, "y"); tag(ax, "c")
    save(fig, "fig3_products_shear")


if __name__ == "__main__":
    fig1(); fig2(); fig3()
