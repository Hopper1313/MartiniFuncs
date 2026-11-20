"""Elastic moduli from a stiffness matrix, and the elastic energy of straining a slab.

Conventions: C and S = C^-1 are 6x6 in Voigt order (xx, yy, zz, yz, xz, xy) with ENGINEERING shear
strains (gamma_yz = 2 e_yz), in GPa and 1/GPa, in the Cartesian frame of the crystal's cell
(ase Atoms.cell). This is the matrix bulk.elastic_constants returns, and the one a finite-element
code takes for a linear anisotropic solid (check that code's Voigt order for shear: some use
xy, yz, xz).

moduli(C)                      Voigt/Reuss/Hill bulk, shear and Young's moduli, Poisson ratio, the
                               universal anisotropy index, eigenvalues (Born stability)
directional_youngs(C, n)       Young's modulus along unit vector n:      1/E(n) = n n : S : n n
linear_compressibility(C, n)   beta(n) = n n : S : I                     (1/GPa)
shear_modulus(C, n, m)         shear in the plane of n, m (n . m = 0):   1/G = 4 n m : S : n m
poisson_ratio(C, n, m)         -(transverse strain along m) / (axial strain along n)
rotate_stiffness(C, R)         C in a rotated frame (rows of R are the new axes)
slab_rotation(crystal, slab)   crystal frame -> the slab's frame (x along its first in-plane vector,
                               z along the surface normal), as build_slab sets it up
inplane_stiffness(C_slab)      Q (3x3, xx yy xy): stiffness of a slab strained in plane with its
                               faces free (sigma_zz = sigma_yz = sigma_xz = 0, out-of-plane strain
                               relaxes), Q = C_pp - C_po C_oo^-1 C_op
biaxial_modulus(Q)             M = (Q11 + Q22 + 2 Q12) / 2: energy density M e^2 for equal biaxial
                               strain e; E / (1 - nu) for an isotropic solid
strain_energy_density(Q, eps)  w = 1/2 e.Q.e for a 2x2 in-plane strain tensor (J/m^3)

For the mismatch strain of an interface (build_interface's info["strain_a"] / ["strain_b"], each in
its own slab's frame), the elastic energy is w times the slab volume: per unit area w * thickness,
per molecule w * V_molecule. That is linear elasticity of the bulk, with rigid-free relaxation
along the normal; it misses surface stress and nonlinearity, which a direct calculation of the
strained slab includes.
"""
from __future__ import annotations

import numpy as np

from .slabs import _surface_frame

VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
GPA_TO_J_M3 = 1e9


def _index():
    m = np.zeros((3, 3), int)
    for k, (i, j) in enumerate(VOIGT):
        m[i, j] = m[j, i] = k
    return m


_M = _index()


def compliance_tensor(C):
    """4th-order compliance s_ijkl (1/GPa) from the Voigt stiffness (engineering shear)."""
    S = np.linalg.inv(np.asarray(C, float))
    s = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    a, b = _M[i, j], _M[k, l]
                    f = (0.5 if a >= 3 else 1.0) * (0.5 if b >= 3 else 1.0)
                    s[i, j, k, l] = f * S[a, b]
    return s


def stiffness_tensor(C):
    """4th-order stiffness c_ijkl (GPa) from the Voigt stiffness."""
    C = np.asarray(C, float)
    c = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    c[i, j, k, l] = C[_M[i, j], _M[k, l]]
    return c


def voigt_from_tensor(c):
    C = np.zeros((6, 6))
    for a, (i, j) in enumerate(VOIGT):
        for b, (k, l) in enumerate(VOIGT):
            C[a, b] = c[i, j, k, l]
    return C


def rotate_stiffness(C, R):
    """C expressed in the frame whose axes are the rows of R (x' = R x)."""
    R = np.asarray(R, float)
    c = np.einsum("ia,jb,kc,ld,abcd->ijkl", R, R, R, R, stiffness_tensor(C))
    return voigt_from_tensor(c)


def point_group_rotations(atoms, symprec=0.01):
    """Cartesian rotation matrices of the crystal's point group (spglib), orthogonalized."""
    import spglib
    cell = np.asarray(atoms.cell.array, float)
    sym = spglib.get_symmetry((cell, atoms.get_scaled_positions(), atoms.numbers), symprec=symprec)
    if sym is None:
        raise ValueError(f"spglib found no symmetry at symprec={symprec}")
    out = []
    for W in sym["rotations"]:
        # fractional f' = W f with r = L^T f (rows of L = cell vectors)  ->  Cartesian R = L^T W L^-T
        R = cell.T @ W @ np.linalg.inv(cell.T)
        u, _, vt = np.linalg.svd(R)                     # nearest orthogonal matrix (symprec noise)
        R = u @ vt
        if not any(np.allclose(R, Q, atol=1e-6) for Q in out):
            out.append(R)
    return out


def symmetrize_stiffness(C, atoms, symprec=0.01):
    """C averaged over the crystal's point group (as the Materials Project does), plus C = C^T.

    Entries the symmetry forces to zero or equal become exactly so; for a perfect calculation the
    average leaves C unchanged, so the size of the change measures the numerical noise.
    """
    C = np.asarray(C, float)
    C = (C + C.T) / 2
    ops = point_group_rotations(atoms, symprec)
    return sum(rotate_stiffness(C, R) for R in ops) / len(ops)


def moduli(C):
    """Polycrystal averages and stability of a Voigt stiffness matrix (GPa)."""
    C = np.asarray(C, float)
    S = np.linalg.inv(C)
    kv = (C[0, 0] + C[1, 1] + C[2, 2] + 2 * (C[0, 1] + C[1, 2] + C[0, 2])) / 9
    gv = (C[0, 0] + C[1, 1] + C[2, 2] - C[0, 1] - C[1, 2] - C[0, 2] + 3 * (C[3, 3] + C[4, 4] + C[5, 5])) / 15
    kr = 1 / (S[0, 0] + S[1, 1] + S[2, 2] + 2 * (S[0, 1] + S[1, 2] + S[0, 2]))
    gr = 15 / (4 * (S[0, 0] + S[1, 1] + S[2, 2]) - 4 * (S[0, 1] + S[1, 2] + S[0, 2]) + 3 * (S[3, 3] + S[4, 4] + S[5, 5]))
    out = {"C_GPa": C.tolist(), "S_per_GPa": S.tolist(), "eigenvalues_GPa": np.linalg.eigvalsh(C).tolist()}
    out["mechanically_stable"] = bool(min(out["eigenvalues_GPa"]) > 0)
    for tag, k, g in (("voigt", kv, gv), ("reuss", kr, gr), ("hill", (kv + kr) / 2, (gv + gr) / 2)):
        out[f"bulk_modulus_{tag}"] = float(k)
        out[f"shear_modulus_{tag}"] = float(g)
        out[f"youngs_modulus_{tag}"] = float(9 * k * g / (3 * k + g))
        out[f"poisson_ratio_{tag}"] = float((3 * k - 2 * g) / (2 * (3 * k + g)))
    out["universal_anisotropy"] = float(5 * gv / gr + kv / kr - 6)     # 0 for an isotropic solid
    return out


def _unit(n):
    n = np.asarray(n, float)
    return n / np.linalg.norm(n)


def directional_youngs(C, n):
    n = _unit(n)
    return float(1 / np.einsum("i,j,k,l,ijkl->", n, n, n, n, compliance_tensor(C)))


def linear_compressibility(C, n):
    n = _unit(n)
    return float(np.einsum("i,j,ijkk->", n, n, compliance_tensor(C)))


def shear_modulus(C, n, m):
    n, m = _unit(n), _unit(m)
    if abs(n @ m) > 1e-8:
        raise ValueError("n and m must be perpendicular")
    return float(1 / (4 * np.einsum("i,j,k,l,ijkl->", n, m, n, m, compliance_tensor(C))))


def poisson_ratio(C, n, m):
    n, m = _unit(n), _unit(m)
    s = compliance_tensor(C)
    return float(-np.einsum("i,j,k,l,ijkl->", m, m, n, n, s) / np.einsum("i,j,k,l,ijkl->", n, n, n, n, s))


def slab_rotation(crystal, slab):
    """Rotation (rows = slab axes) from the crystal's Cartesian frame to the slab's, as build_slab uses."""
    uv = np.asarray(slab.P, float)[:2] @ crystal.atoms.cell.array
    A = np.asarray(slab.inplane, float) @ uv
    return _surface_frame(A[0], A[1])


P_IDX, O_IDX = [0, 1, 5], [2, 3, 4]


def inplane_stiffness(C_slab):
    """Q (GPa, 3x3 over xx, yy, xy with engineering shear) for in-plane strain with free faces."""
    C = np.asarray(C_slab, float)
    Cpp, Cpo, Coo = C[np.ix_(P_IDX, P_IDX)], C[np.ix_(P_IDX, O_IDX)], C[np.ix_(O_IDX, O_IDX)]
    return Cpp - Cpo @ np.linalg.solve(Coo, Cpo.T)


def biaxial_modulus(Q):
    Q = np.asarray(Q, float)
    return float((Q[0, 0] + Q[1, 1] + 2 * Q[0, 1]) / 2)


def strain_energy_density(Q, eps):
    """w (J/m^3) for a 2x2 in-plane strain tensor eps (symmetric, small)."""
    eps = np.asarray(eps, float)
    e = np.array([eps[0, 0], eps[1, 1], eps[0, 1] + eps[1, 0]])
    return float(0.5 * e @ np.asarray(Q, float) @ e * GPA_TO_J_M3)


def slab_strain_energy(crystal, slab, C, eps, *, volume_per_molecule=None):
    """Elastic energy of straining a slab in plane by eps (its own frame), from the bulk stiffness.

    Returns w (J/m^3), energy per unit area of the slab (mJ/m^2, using layers * d_hkl as the
    thickness) and per molecule (kJ/mol, using the bulk volume per molecule).
    """
    Q = inplane_stiffness(rotate_stiffness(C, slab_rotation(crystal, slab)))
    w = strain_energy_density(Q, eps)
    vmol = volume_per_molecule or crystal.atoms.get_volume() / crystal.n_molecules
    return {"w_J_m3": w, "mJ_m2": w * slab.thickness * 1e-10 * 1e3,
            "kJ_mol": w * vmol * 1e-30 * 6.02214076e23 / 1e3, "Q_GPa": Q.tolist(), "biaxial_modulus_GPa": biaxial_modulus(Q)}
