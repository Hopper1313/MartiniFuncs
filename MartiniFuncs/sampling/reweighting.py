"""Unbias umbrella-sampling windows: COLVAR reading, WHAM, MBAR (pymbar), free-energy profiles, barriers.

Energies are in eV and lengths in Angstrom (the PLUMED UNITS of
sampling.umbrella). Windows are sampling.umbrella.Window restraints; a
window's samples are its restrained coordinates: xi for "mean" windows,
(d1, d2) for "pair" and "skew" windows, and for any mixture (window_samples).

Both estimators give dimensionless window free energies f_k (in kT, f_0 = 0)
and a log weight per pooled sample for the unbiased ensemble,
log w_n = -log sum_k N_k exp(f_k - beta w_k(x_n)). Any free-energy profile,
including one along a coordinate that was not restrained (e.g. xi from 2D
windows, or the ring dihedral), is then a weighted histogram of the samples
(free_energy_profile). WHAM gets f_k self-consistently from binned
histograms on the restrained coordinates; MBAR from the samples
themselves, without binning. Both assume samples are independent: thin
correlated COLVAR rows (window_samples stride) or treat errors with
block_bootstrap.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from MartiniFuncs.sampling.umbrella import KB_EV_PER_K

H_EV_S = 4.135667696e-15


def _logsumexp(a, axis=None):
    a = np.asarray(a, dtype=float)
    top = np.max(a, axis=axis, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)
    out = np.log(np.sum(np.exp(a - top), axis=axis, keepdims=True)) + top
    return np.squeeze(out, axis=axis) if axis is not None else float(out.squeeze())


def read_colvar(path):
    """PLUMED COLVAR as {field: array}. Uses the last '#! FIELDS' header; '#!' SET lines are skipped.

    Restarted runs that rewrote the header keep only rows after the last header.
    """
    fields, rows = None, []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("#! FIELDS"):
            fields, rows = line.split()[2:], []
        elif line.startswith("#") or not line.strip():
            continue
        else:
            rows.append(line.split())
    if fields is None:
        raise ValueError(f"{path}: no '#! FIELDS' header")
    data = np.array(rows, dtype=float).reshape(-1, len(fields))
    return {name: data[:, i] for i, name in enumerate(fields)}


def window_samples(colvar, window, *, discard_ps=0.0, stride=1, distances=False):
    """A window's samples from its COLVAR: (n,) xi for "mean" windows, else (n, 2) (d1, d2).

    distances=True returns (d1, d2) for every kind, which is needed to combine
    "mean" windows with "pair" or "skew" ones, or to profile the asymmetry.

    discard_ps drops the start (equilibration after leaving the pull snapshot);
    stride thins correlated rows.
    """
    keep = np.asarray(colvar["time"]) >= colvar["time"][0] + discard_ps
    if window.cv == "mean" and not distances:
        values = np.asarray(colvar["xi"])[keep]
    else:
        values = np.column_stack([np.asarray(colvar["d1"])[keep], np.asarray(colvar["d2"])[keep]])
    return values[::int(stride)]


def _pool(samples, windows):
    if len(samples) != len(windows) or not windows:
        raise ValueError("Need one sample array per window")
    two = [np.ndim(s) == 2 and np.shape(s)[1] == 2 for s in samples]
    if not all(two) and (any(two) or any(w.cv != "mean" for w in windows)):
        raise ValueError("Windows of different kinds need (d1, d2) samples (window_samples distances=True)")
    width = 2 if all(two) else 1
    arrays = [np.asarray(s, dtype=float).reshape(-1, width) for s in samples]
    if any(len(a) == 0 for a in arrays):
        raise ValueError("Every window needs samples")
    return np.vstack(arrays), np.array([len(a) for a in arrays])


def _log_weights(x, windows, counts, f, beta):
    reduced = np.array([beta * w.bias(x) for w in windows])                     # (K, N)
    return -_logsumexp(np.log(counts)[:, None] + f[:, None] - reduced, axis=0)


def wham(samples, windows, temperature_K, edges, *, tol=1e-8, max_iter=100000):
    """Binned WHAM on the restrained coordinates (1D or 2D histograms).

    edges: one array of bin edges for 1D, or a pair of arrays for 2D. Samples
    outside the edges are left out of the WHAM equations. Returns f (window
    free energies, kT, f_0 = 0), log_weights (one per pooled sample, in
    window order, unbinned, using f), samples (the pooled array), the
    bin centers and free_energy_eV on the bins (minimum 0, NaN where empty),
    and iterations.

    free_energy_eV evaluates each bias at the bin center, which is a
    discretization error where the bias changes much across a bin (stiff
    restraints, wide bins). For reported profiles prefer
    free_energy_profile(samples, log_weights, ...), which uses every sample's
    exact bias; in the tests it is about three times closer to the exact answer.
    """
    beta = 1.0 / (KB_EV_PER_K * temperature_K)
    x, counts = _pool(samples, windows)
    edge_list = [np.asarray(edges, dtype=float)] if np.ndim(edges[0]) == 0 else [np.asarray(e) for e in edges]
    if len(edge_list) != x.shape[1]:
        raise ValueError("Give one edge array per restrained coordinate")
    owner = np.repeat(np.arange(len(windows)), counts)
    hist = np.array([np.histogramdd(x[owner == k], bins=edge_list)[0] for k in range(len(windows))])
    total = hist.sum(axis=0)
    inside = hist.reshape(len(windows), -1).sum(axis=1)
    if np.any(inside == 0):
        raise ValueError("A window has no samples inside the bin edges")
    centers = [0.5 * (e[1:] + e[:-1]) for e in edge_list]
    grid = np.stack(np.meshgrid(*centers, indexing="ij"), axis=-1).reshape(-1, len(centers))
    reduced = np.array([beta * w.bias(grid) for w in windows])                    # (K, B)
    occupied = total.reshape(-1) > 0
    log_m = np.log(total.reshape(-1)[occupied])
    reduced_occ = reduced[:, occupied]
    log_n = np.log(inside)
    f = np.zeros(len(windows))
    for iteration in range(1, int(max_iter) + 1):
        log_p = log_m - _logsumexp(log_n[:, None] + f[:, None] - reduced_occ, axis=0)
        new = -_logsumexp(log_p[None, :] - reduced_occ, axis=1)
        new -= new[0]
        if np.max(np.abs(new - f)) < tol:
            f = new
            break
        f = new
    else:
        raise RuntimeError("WHAM did not converge; check window overlap")
    log_p = log_m - _logsumexp(log_n[:, None] + f[:, None] - reduced_occ, axis=0)
    free = np.full(occupied.shape, np.nan)
    free[occupied] = -log_p / beta
    free -= np.nanmin(free)
    return {"f": f, "log_weights": _log_weights(x, windows, counts, f, beta), "samples": x,
            "centers": centers[0] if len(centers) == 1 else centers,
            "free_energy_eV": free.reshape(total.shape), "iterations": iteration}


def mbar(samples, windows, temperature_K, *, solver="auto", **mbar_options):
    """MBAR window free energies (kT, f_0 = 0) and per-sample log weights; no binning. Returns as wham does.

    solver "pymbar" uses the pymbar package; "scipy" minimizes the same convex
    MBAR objective (Shirts & Chodera 2008) directly, its gradient being
    N_k - sum_n p_k(x_n); "auto" takes pymbar when installed.
    """
    if solver not in {"auto", "pymbar", "scipy"}:
        raise ValueError('solver must be "auto", "pymbar" or "scipy"')
    beta = 1.0 / (KB_EV_PER_K * temperature_K)
    x, counts = _pool(samples, windows)
    u_kn = np.array([beta * w.bias(x) for w in windows])
    if solver != "scipy":
        try:
            from pymbar import MBAR
        except ImportError as exc:
            if solver == "pymbar":
                raise ImportError('solver="pymbar" needs pymbar (pip install pymbar)') from exc
            solver = "scipy"
    if solver == "scipy":
        f = _solve_mbar(u_kn, counts)
    else:
        f = np.asarray(MBAR(u_kn, counts, **mbar_options).f_k, dtype=float)
    f = f - f[0]
    return {"f": f, "log_weights": _log_weights(x, windows, counts, f, beta), "samples": x}


def _solve_mbar(u_kn, counts, tol=1e-7, max_iter=200):
    """f_k (kT) by damped Newton steps on the MBAR equations, started from thermodynamic integration."""
    owner = np.repeat(np.arange(len(counts)), counts)
    f = np.zeros(len(counts))
    for k in range(1, len(counts)):                        # average of the two one-sided estimates, window to window
        step = u_kn[k] - u_kn[k - 1]
        f[k] = f[k - 1] + 0.5 * (step[owner == k - 1].mean() + step[owner == k].mean())
    n = counts.astype(float)

    def terms(f):
        log_p = np.log(n)[:, None] + f[:, None] - u_kn
        denominator = _logsumexp(log_p, axis=0)
        return (denominator.sum() - n @ f) / n.sum(), np.exp(log_p - denominator)

    value, p = terms(f)
    for _ in range(max_iter):
        gradient = p.sum(axis=1) - n
        if np.max(np.abs(gradient) / n) < tol:
            return f
        hessian = np.diag(p.sum(axis=1)) - p @ p.T
        direction = np.zeros_like(f)
        direction[1:] = -np.linalg.lstsq(hessian[1:, 1:], gradient[1:], rcond=1e-12)[0]      # f_0 fixed
        scale = min(1.0, 5.0 / max(np.max(np.abs(direction)), 1e-300))
        for _ in range(40):
            new_value, new_p = terms(f + scale * direction)
            if new_value <= value + 1e-12:
                break
            scale /= 2
        f, value, p = f + scale * direction, new_value, new_p
    raise RuntimeError("MBAR did not converge; check window overlap")


def free_energy_profile(values, log_weights, edges, temperature_K):
    """Free energy (eV, minimum 0, NaN in empty bins) of any per-sample coordinate(s) from unbiased log weights.

    values: (n,) or (n, d), e.g. the pooled samples, xi = mean of (d1, d2),
    or the ring dihedral from the same COLVAR rows. edges as numpy.histogramdd.
    Returns (bin centers, free energy).
    """
    v = np.asarray(values, dtype=float)
    v = v.reshape(len(v), -1)
    lw = np.asarray(log_weights, dtype=float)
    if len(lw) != len(v):
        raise ValueError("One log weight per sample")
    edge_list = [np.asarray(edges, dtype=float)] if np.ndim(edges[0]) == 0 else [np.asarray(e) for e in edges]
    weights = np.exp(lw - lw.max())
    hist = np.histogramdd(v, bins=edge_list, weights=weights)[0]
    with np.errstate(divide="ignore"):
        free = -KB_EV_PER_K * temperature_K * np.log(hist)
    free[~np.isfinite(free)] = np.nan
    free -= np.nanmin(free)
    centers = [0.5 * (e[1:] + e[:-1]) for e in edge_list]
    return (centers[0] if len(centers) == 1 else centers), free


def barrier_1d(centers, free_energy, *, reactant_range, product_range):
    """Barrier from a 1D profile: minima in the reactant and product ranges and the highest point between.

    Returns reactant/product/transition-state positions and free energies, the
    barrier F(TS) - F(reactant) and reaction free energy F(product) - F(reactant), eV.
    """
    x, f = np.asarray(centers, dtype=float), np.asarray(free_energy, dtype=float)

    def minimum(bounds):
        mask = (x >= min(bounds)) & (x <= max(bounds)) & np.isfinite(f)
        if not mask.any():
            raise ValueError(f"No finite free energy in range {bounds}")
        index = np.flatnonzero(mask)[np.nanargmin(f[mask])]
        return int(index)

    r, p = minimum(reactant_range), minimum(product_range)
    between = np.arange(min(r, p), max(r, p) + 1)
    between = between[np.isfinite(f[between])]
    ts = int(between[np.argmax(f[between])])
    return {"reactant": float(x[r]), "product": float(x[p]), "transition_state": float(x[ts]),
            "barrier_eV": float(f[ts] - f[r]), "reaction_eV": float(f[p] - f[r])}


def tst_rate(barrier_eV, temperature_K):
    """Eyring estimate (k_B T / h) exp(-barrier / k_B T), in 1/s.

    The prefactor ignores recrossing and the curvature of the free energy along
    the coordinate; use it to compare conditions, not as an absolute rate.
    """
    kt = KB_EV_PER_K * temperature_K
    return kt / H_EV_S * np.exp(-barrier_eV / kt)


def block_bootstrap(samples, windows, temperature_K, edges, *, blocks=10, resamples=100, seed=1234,
                    estimator="wham", profile_values=None, profile_edges=None):
    """Free-energy profiles from block-bootstrap resamples (each window's series cut into blocks, drawn with replacement).

    estimator "wham" or "mbar". profile_values, if given, is one per-sample
    coordinate array per window to profile (default: the restrained
    coordinates) over profile_edges (default: edges). Returns (centers,
    array of profiles, resamples x bins); use nanstd over axis 0 as the error.
    """
    rng = np.random.default_rng(seed)
    values = samples if profile_values is None else profile_values
    out_edges = edges if profile_edges is None else profile_edges
    profiles, centers = [], None
    for _ in range(int(resamples)):
        drawn, drawn_values = [], []
        for s, v in zip(samples, values):
            s, v = np.asarray(s), np.asarray(v)
            cut = np.array_split(np.arange(len(s)), int(blocks))
            rows = np.concatenate([cut[i] for i in rng.integers(0, len(cut), len(cut))])
            drawn.append(s[rows])
            drawn_values.append(v[rows])
        fit = wham(drawn, windows, temperature_K, edges) if estimator == "wham" else mbar(drawn, windows, temperature_K)
        pooled = np.concatenate([np.asarray(v).reshape(len(v), -1) for v in drawn_values])
        centers, free = free_energy_profile(pooled, fit["log_weights"], out_edges, temperature_K)
        profiles.append(free)
    return centers, np.array(profiles)
