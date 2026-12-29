"""Poster figures for the GPU MLIP benchmarks (UMA vs the distilled student), from the data behind the
UMA distillation summary page.

    python reports/builders/mlip_gpu_poster/make_figures.py

Writes PNG (300 dpi) and SVG of each figure to reports/poster_figures/.
Timing: LAMMPS on NVIDIA H200, 0.5 fs steps (3,000 steps = 1.5 ps per size benchmark).
Accuracy: student vs UMA on held-out MD frames (UMA is the reference; no QM reference here).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "uma_distillation_summary" / "data"
OUT = HERE.parents[1] / "poster_figures"
OUT.mkdir(exist_ok=True)

# reference categorical palette (slots 1-2), text inks, recessive grid
UMA, STU = "#257de0", "#f47230"
INK, INK2, GRID, SURF = "#191919", "#666666", "#e3e3e3", "#ffffff"
DT_FS = 0.5
NS_DAY = DT_FS * 1e-6 * 86400            # steps/s -> ns/day

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 15, "axes.titlesize": 18, "axes.labelsize": 16,
    "xtick.labelsize": 14, "ytick.labelsize": 14, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1.0,
    "axes.axisbelow": True, "figure.facecolor": SURF, "axes.facecolor": SURF, "svg.fonttype": "none",
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 14,
})

S = json.loads((DATA / "scaling.json").read_text())
A = json.loads((DATA / "acc.json").read_text())
B = json.loads((DATA / "antma.json").read_text())
MULT = [1, 3, 8, 27, 64]


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


# ---------------------------------------------------------------- 1. speed against system size
def fig_scaling():
    base = S["student"]["sys1"]["base"]
    st = S["student"]["sys1"]
    stu = [max(v for v in (a, b) if v) for a, b in zip(st["minimage"]["sps"], st["cell"]["sps"])]   # faster neighbor mode per size
    n = np.array([base * m for m in MULT])
    u1 = [(x, v) for x, v in zip(n, S["uma_sys1"]["gpu1"]) if v]
    u8 = [(x, v) for x, v in zip(n, S["uma_sys1"]["gpu8"]) if v]

    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.plot(n, np.array(stu) * NS_DAY, "-o", color=STU, lw=2.5, ms=9, mec=SURF, mew=2, zorder=3)
    ax.plot(*zip(*[(x, v * NS_DAY) for x, v in u8]), "-s", color=UMA, lw=2.5, ms=9, mec=SURF, mew=2, zorder=3)
    ax.plot(*zip(*[(x, v * NS_DAY) for x, v in u1]), "--s", color=UMA, lw=2.5, ms=9, mfc=SURF, mew=2, zorder=3)
    # direct labels, centered over / under each line's first point
    lab = dict(textcoords="offset points", ha="center", fontsize=15, fontweight="bold", color=INK)
    ax.annotate("Student, 1 GPU", (n[0], stu[0] * NS_DAY), xytext=(0, 16), **lab)
    ax.annotate("UMA, 8 GPUs", (u8[0][0], u8[0][1] * NS_DAY), xytext=(0, 16), **lab)
    ax.annotate("UMA, 1 GPU", (u1[0][0], u1[0][1] * NS_DAY), xytext=(-30, -88), **dict(lab, ha="left"))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([1e3, 3e3, 1e4, 3e4, 1e5]); ax.set_xticklabels(["1k", "3k", "10k", "30k", "100k"])
    ax.set_yticks([0.1, 0.3, 1, 3, 10]); ax.set_yticklabels(["0.1", "0.3", "1", "3", "10"])
    ax.set_xlim(650, 1.3e5); ax.set_ylim(0.1, 16)
    ax.minorticks_off()
    ax.set_xlabel("atoms"); ax.set_ylabel("simulation speed (ns/day)")
    ax.set_title("Speed against system size")
    ax.text(0, -0.2, "LAMMPS on NVIDIA H200 GPUs, 0.5 fs steps", transform=ax.transAxes, fontsize=12, color=INK2)
    save(fig, "1_speed_vs_size")


def scaling_series():
    base = S["student"]["sys1"]["base"]
    st = S["student"]["sys1"]
    n = np.array([base * m for m in MULT])
    stu = [(x, max(v for v in (a, b) if v)) for x, a, b in zip(n, st["minimage"]["sps"], st["cell"]["sps"])]
    u8 = [(x, v) for x, v in zip(n, S["uma_sys1"]["gpu8"]) if v]
    u1 = [(x, v) for x, v in zip(n, S["uma_sys1"]["gpu1"]) if v]
    return stu, u8, u1


def lines(ax, series, f):
    """Draw the three series with y = f(atoms, steps/s)."""
    stu, u8, u1 = series
    pts = lambda s: list(zip(*[(x, f(x, v)) for x, v in s]))
    ax.plot(*pts(stu), "-o", color=STU, lw=2.5, ms=9, mec=SURF, mew=2, zorder=3)
    ax.plot(*pts(u8), "-s", color=UMA, lw=2.5, ms=9, mec=SURF, mew=2, zorder=3)
    ax.plot(*pts(u1), "--s", color=UMA, lw=2.5, ms=9, mfc=SURF, mew=2, zorder=3)
    return pts(stu), pts(u8), pts(u1)


def size_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks([1e3, 3e3, 1e4, 3e4, 1e5]); ax.set_xticklabels(["1k", "3k", "10k", "30k", "100k"])
    ax.set_xlim(650, 1.3e5)
    ax.set_xlabel("atoms")


# ---------------------------------------------------------------- 1b. steps per second against size
def fig_steps():
    fig, ax = plt.subplots(figsize=(8.5, 6))
    s, u8, u1 = lines(ax, scaling_series(), lambda x, v: v)
    lab = dict(textcoords="offset points", ha="center", fontsize=15, fontweight="bold", color=INK)
    ax.annotate("Student, 1 GPU", (s[0][0], s[1][0]), xytext=(0, 16), **lab)
    ax.annotate("UMA, 8 GPUs", (u8[0][0], u8[1][0]), xytext=(0, 16), **lab)
    ax.annotate("UMA, 1 GPU", (u1[0][0], u1[1][0]), xytext=(-30, -88), **dict(lab, ha="left"))
    size_axis(ax); ax.set_yscale("log"); ax.minorticks_off()
    ax.set_yticks([3, 10, 30, 100, 300]); ax.set_yticklabels(["3", "10", "30", "100", "300"])
    ax.set_ylim(2.3, 370)
    ax.set_ylabel("MD steps per second")
    ax.set_title("Steps per second against system size")
    ax.text(0, -0.2, "LAMMPS on NVIDIA H200 GPUs", transform=ax.transAxes, fontsize=12, color=INK2)
    save(fig, "1b_steps_per_s_vs_size")


# ---------------------------------------------------------------- 1c. throughput: atom-steps per second
def fig_throughput():
    """Atoms x steps / s: how much work per second the hardware delivers. Flat = perfect scaling with size;
    a rising curve means the GPU is under-used at small sizes."""
    fig, ax = plt.subplots(figsize=(8.5, 6))
    s, u8, u1 = lines(ax, scaling_series(), lambda x, v: x * v / 1e6)
    lab = dict(textcoords="offset points", fontsize=15, fontweight="bold", color=INK)
    ax.annotate("Student, 1 GPU", (s[0][-1], s[1][-1]), xytext=(0, 16), ha="center", **lab)
    ax.annotate("UMA, 8 GPUs", (u8[0][-1], u8[1][-1]), xytext=(0, -34), ha="center", **lab)
    ax.annotate("UMA, 1 GPU", (u1[0][-1], u1[1][-1]), xytext=(14, -6), ha="left", **lab)
    size_axis(ax); ax.minorticks_off()
    ax.set_ylim(0, 0.43)
    ax.set_ylabel("million atom-steps per second")
    ax.set_title("Throughput: atoms × steps per second")
    ax.text(0, -0.2, "LAMMPS on NVIDIA H200 GPUs. Higher is better; flat means cost grows linearly with size.",
            transform=ax.transAxes, fontsize=12, color=INK2)
    save(fig, "1c_throughput_vs_size")


# ---------------------------------------------------------------- 1d. cost: wall time per atom per step
def fig_cost():
    """Wall-clock microseconds per atom per MD step (the inverse of 1c). Lower is better."""
    fig, ax = plt.subplots(figsize=(8.5, 6))
    s, u8, u1 = lines(ax, scaling_series(), lambda x, v: 1e6 / (x * v))
    lab = dict(textcoords="offset points", fontsize=15, fontweight="bold", color=INK)
    ax.annotate("Student, 1 GPU", (s[0][-1], s[1][-1]), xytext=(0, -34), ha="center", **lab)
    ax.annotate("UMA, 8 GPUs", (u8[0][-1], u8[1][-1]), xytext=(0, 16), ha="center", **lab)
    ax.annotate("UMA, 1 GPU", (u1[0][-1], u1[1][-1]), xytext=(14, -6), ha="left", **lab)
    size_axis(ax); ax.set_yscale("log"); ax.minorticks_off()
    ax.set_yticks([2, 5, 10, 20, 50]); ax.set_yticklabels(["2", "5", "10", "20", "50"])
    ax.set_ylim(1.6, 45)
    ax.set_ylabel("µs per atom per step")
    ax.set_title("Cost per atom per MD step")
    ax.text(0, -0.2, "Wall-clock time, LAMMPS on NVIDIA H200 GPUs. Lower is better.",
            transform=ax.transAxes, fontsize=12, color=INK2)
    save(fig, "1d_cost_per_atom_step")


# ---------------------------------------------------------------- 2. production speed, both systems
def fig_production():
    sys = ["System 1\n1,360 atoms", "System 2\n1,320 atoms"]
    uma8 = [2.45, B["speed"]["uma_8gpu"]]
    stu1 = [5.80, float(np.mean(B["speed"]["student_1gpu"]))]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    y = np.arange(2)[::-1] * 1.0
    h = 0.34
    ax.barh(y + h / 2 + 0.01, uma8, h, color=UMA, edgecolor=SURF, linewidth=2)
    ax.barh(y - h / 2 - 0.01, stu1, h, color=STU, edgecolor=SURF, linewidth=2)
    for yy, u, s in zip(y, uma8, stu1):
        ax.text(u + 0.12, yy + h / 2, f"UMA, 8 GPUs   {u:.1f}", va="center", fontsize=14, color=INK)
        ax.text(s + 0.12, yy - h / 2, f"Student, 1 GPU   {s:.1f}", va="center", fontsize=14, color=INK, fontweight="bold")
        ax.text(max(u, s) + 4.3, yy, f"{s / u:.1f}×", va="center", fontsize=24, fontweight="bold", color=INK)
    ax.set_yticks(y); ax.set_yticklabels(sys, fontsize=15, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 13.2); ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("ns/day (production MD)")
    ax.set_title("1 GPU of student vs 8 GPUs of UMA")
    save(fig, "2_production_speed")


# ---------------------------------------------------------------- 3. same hardware: 1 GPU each
def fig_same_gpu():
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    vals = [S["uma_sys1"]["gpu1"][0] * NS_DAY, S["student"]["sys1"]["minimage"]["sps"][0] * NS_DAY]
    ax.bar([0, 1], vals, 0.6, color=[UMA, STU], edgecolor=SURF, linewidth=2)
    for x, v in zip([0, 1], vals):
        ax.text(x, v + 0.15, f"{v:.1f}", ha="center", fontsize=16, fontweight="bold")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["UMA", "Student"], fontsize=16, color=INK)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("ns/day on one H200"); ax.set_ylim(0, 9)
    ax.grid(axis="x", visible=False)
    ax.set_title(f"{vals[1] / vals[0]:.1f}× faster on the same GPU")
    ax.text(0, -0.16, "1,360 atoms, LAMMPS, size benchmark", transform=ax.transAxes, fontsize=12, color=INK2)
    save(fig, "3_same_gpu_speed")


# ---------------------------------------------------------------- 4. accuracy against UMA
def fig_accuracy():
    f = np.array(A["force"]); p = np.array(A["pressure"]) / 1000.0
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.6), gridspec_kw={"wspace": 0.35})
    ax = axs[0]
    lim = 4.5
    ax.plot([-lim, lim], [-lim, lim], color=INK2, lw=1.2, zorder=1)
    ax.scatter(f[:, 0], f[:, 1], s=14, color=STU, alpha=0.45, edgecolors="none", zorder=2)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xlabel("UMA force (eV/Å)"); ax.set_ylabel("student force (eV/Å)")
    mae = A["force_mae_meV"]
    ax.set_title("Forces")
    ax.text(0.04, 0.95, f"MAE {mae:.1f} meV/Å\n{100 * mae / 1000 / A['force_rms_true']:.1f}% of RMS force",
            transform=ax.transAxes, va="top", fontsize=14, color=INK)
    ax = axs[1]
    lo, hi = -2.5, 11.5
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=1.2, zorder=1)
    ax.scatter(p[:, 0], p[:, 1], s=26, color=STU, alpha=0.6, edgecolors=SURF, linewidths=0.6, zorder=2)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_xlabel("UMA pressure (kbar)"); ax.set_ylabel("student pressure (kbar)")
    ax.set_title("Pressure")
    ax.text(0.04, 0.95, f"MAE {A['p_mae']:.0f} bar\nbias {A['p_bias']:+.0f} bar", transform=ax.transAxes, va="top", fontsize=14)
    fig.suptitle(f"Student reproduces UMA on {A['md_frames']} held-out MD frames", x=0.01, ha="left", fontsize=19,
                 fontweight="bold", y=1.03)
    fig.text(0.01, -0.04, f"Force panel: {len(f):,} sampled components. Reference is UMA, not QM.", fontsize=12, color=INK2)
    save(fig, "4_accuracy_vs_uma")


# ---------------------------------------------------------------- 5. GPU memory (student)
def fig_memory():
    base = S["student"]["sys1"]["base"]
    st = S["student"]["sys1"]
    n = np.array([base * m for m in MULT])
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    cap = S["gpu_mib_total"] / 1024
    ax.axhline(cap, color=INK2, lw=1.5, ls="--")
    ax.text(n[0], cap * 1.12, f"memory of one H200: {cap:.0f} GiB", fontsize=13, color=INK2)
    m = [(x, v / 1024) for x, v in zip(n, st["cell"]["mib"]) if v]      # cell lists: the mode that reaches 87k atoms
    ax.plot(*zip(*m), "-o", color=STU, lw=2.5, ms=9, mec=SURF, mew=2)
    ax.annotate("Student, 1 GPU", m[1], xytext=(14, -44), textcoords="offset points", ha="left", fontsize=15,
                fontweight="bold")
    ax.annotate(f"{m[-1][1]:.0f} GiB", m[-1], xytext=(0, -28), textcoords="offset points", ha="center", fontsize=13,
                color=INK2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([1e3, 3e3, 1e4, 3e4, 1e5]); ax.set_xticklabels(["1k", "3k", "10k", "30k", "100k"])
    ax.set_yticks([1, 3, 10, 30, 100]); ax.set_yticklabels(["1", "3", "10", "30", "100"])
    ax.minorticks_off(); ax.set_xlim(900, 1.3e5); ax.set_ylim(1, 300)
    ax.set_xlabel("atoms"); ax.set_ylabel("GPU memory (GiB)")
    ax.set_title("The student fits 87k atoms on one GPU")
    save(fig, "5_gpu_memory")


if __name__ == "__main__":
    fig_scaling(); fig_steps(); fig_throughput(); fig_cost(); fig_production(); fig_same_gpu(); fig_accuracy(); fig_memory()
