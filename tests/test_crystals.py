"""Organic-crystal tools: CIF reading, whole molecules, slabs, lattice matching, interfaces, workflow.

The crystal is a synthetic P2_1/c benzene (Z = 4) written as a CIF here, so the
tests need no CSD files. ToyMolecularCalculator (harmonic bonds within
molecules + Lennard-Jones between molecules, with stress) keeps molecules
intact so the MLIP code paths can be exercised in seconds; its numbers mean
nothing physically.
"""
import json
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
from ase.build import molecule
from ase.calculators.calculator import Calculator, all_changes
from ase.data import covalent_radii
from ase.geometry import cellpar_to_cell
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation

from MartiniFuncs.crystals import cif, interfaces, morphology, slabs, surfaces, bulk
from MartiniFuncs.structure.graph import periodic_pairs

CELLPAR = [7.4, 9.4, 6.9, 90, 97, 90]
QUAT = [0.9517853796263588, -0.2201987726392127, -0.15091832274011197, -0.15113157022609086]
COM = [0.44781996433148946, 0.15888707060765578, 0.4105887073806304]
OPS = ["x,y,z", "-x,y+1/2,-z+1/2", "-x,-y,-z", "x,-y+1/2,z+1/2"]


def benzene_cif(extra_sites=(), banner=False, ops=OPS):
    cell = cellpar_to_cell(CELLPAR)
    mol = molecule("C6H6")
    pos = Rotation.from_quat(QUAT).apply(mol.positions - mol.positions.mean(0)) + np.array(COM) @ cell
    frac = np.linalg.solve(cell.T, pos.T).T
    lines = (["# exported by some program", "#"] if banner else []) + [
        "data_benzene_test",
        *(f"_cell_{k} {v}" for k, v in zip(("length_a", "length_b", "length_c", "angle_alpha", "angle_beta",
                                             "angle_gamma"), CELLPAR)),
        "_symmetry_space_group_name_H-M 'P 21/c'",
        "loop_", "_symmetry_equiv_pos_as_xyz", *(f"'{op}'" for op in ops),
        "loop_", "_atom_site_label", "_atom_site_type_symbol", "_atom_site_fract_x", "_atom_site_fract_y",
        "_atom_site_fract_z", "_atom_site_occupancy", "_atom_site_disorder_group"]
    for k, (s, f) in enumerate(zip(mol.get_chemical_symbols(), frac)):
        lines.append(f"{s}{k + 1} {s} {f[0]:.6f} {f[1]:.6f} {f[2]:.6f} 1.0 .")
    lines.extend(extra_sites)
    return "\n".join(lines) + "\n"


def write_cif_text(text, directory):
    path = Path(directory) / "benzene.cif"
    path.write_text(text)
    return path


class ToyMolecularCalculator(Calculator):
    """Harmonic bonds (to covalent-radius sums) within molecules, LJ between molecules; energy, forces, stress."""

    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(self, k=10.0, epsilon=0.004, sigma=2.6, cutoff=7.0, **kwargs):
        super().__init__(**kwargs)
        self.k, self.epsilon, self.sigma, self.cutoff = k, epsilon, sigma, cutoff

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        pos, cell, pbc = self.atoms.positions, self.atoms.cell.array, self.atoms.pbc
        mol = self.atoms.arrays.get("mol_id", np.zeros(len(pos), int))
        radii = covalent_radii[self.atoms.numbers]
        i, j, S, d = periodic_pairs(pos, cell, pbc, self.cutoff)
        keep = i < j
        i, j, S, d = i[keep], j[keep], S[keep], d[keep]
        vec = pos[j] + S @ cell - pos[i]
        same = mol[i] == mol[j]
        r0 = radii[i] + radii[j]
        bonded = same & (d < 1.3 * r0)
        lj = ~same
        energy = np.sum(self.k * (d[bonded] - r0[bonded]) ** 2)
        dEdr = np.zeros(len(d))
        dEdr[bonded] = 2 * self.k * (d[bonded] - r0[bonded])
        sr6 = (self.sigma / d[lj]) ** 6
        shift = (self.sigma / self.cutoff) ** 6
        energy += np.sum(4 * self.epsilon * (sr6 ** 2 - sr6) - 4 * self.epsilon * (shift ** 2 - shift))
        dEdr[lj] = 4 * self.epsilon * (-12 * sr6 ** 2 + 6 * sr6) / d[lj]
        pair_force = (dEdr / np.where(d > 0, d, 1))[:, None] * vec        # force on i is +, on j is -
        forces = np.zeros_like(pos)
        np.add.at(forces, i, pair_force)
        np.add.at(forces, j, -pair_force)
        self.results["energy"] = self.results["free_energy"] = float(energy)
        self.results["forces"] = forces
        if pbc.all():
            virial = np.einsum("p,pa,pb->ab", dEdr / np.where(d > 0, d, 1), vec, vec)
            sigma = virial / self.atoms.get_volume()
            self.results["stress"] = sigma.ravel()[[0, 4, 8, 5, 2, 1]]
        else:
            self.results["stress"] = np.zeros(6)


def intramolecular_signatures(atoms):
    mol = atoms.arrays["mol_id"]
    return sorted(tuple(np.round(np.sort(pdist(atoms.positions[mol == m])), 3)) for m in np.unique(mol))


class CifTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.crystal = cif.read_cif(write_cif_text(benzene_cif(), self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_symmetry_expansion_and_molecules(self):
        c = self.crystal
        self.assertEqual(len(c.atoms), 48)
        self.assertEqual(c.n_molecules, 4)
        self.assertEqual(c.composition, {"C6H6": 4})
        self.assertAlmostEqual(c.z_prime, 1.0)
        self.assertTrue(c.symmetry.centrosymmetric)
        com = c.centers_of_mass @ np.linalg.inv(c.atoms.cell.array)
        self.assertTrue(np.all((com >= -1e-9) & (com < 1)))
        ref = tuple(np.round(np.sort(pdist(molecule("C6H6").positions)), 3))
        self.assertTrue(all(sig == ref for sig in intramolecular_signatures(c.atoms)))

    def test_banner_before_data_block(self):
        crystal = cif.read_cif(write_cif_text(benzene_cif(banner=True), self.tmp.name))
        self.assertEqual(crystal.n_molecules, 4)

    def test_disorder_policies(self):
        extra = ["X1 C 0.95 0.95 0.95 0.3 2"]
        path = write_cif_text(benzene_cif(extra_sites=extra), self.tmp.name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.assertEqual(len(cif.read_cif(path).atoms), 48)
        with self.assertRaisesRegex(ValueError, "disordered"):
            cif.read_cif(path, disorder="error")

    def test_wrapped_molecules_are_made_whole(self):
        atoms = self.crystal.atoms.copy()
        atoms.positions += [3.1, 4.7, 2.2]
        atoms.wrap()
        whole = cif.make_molecules_whole(atoms)
        self.assertEqual(intramolecular_signatures(whole), intramolecular_signatures(self.crystal.atoms))

    def test_network_is_rejected(self):
        from ase import Atoms
        chain = Atoms("C", positions=[[0, 0, 0]], cell=[1.4, 10, 10], pbc=True).repeat((2, 1, 1))
        with self.assertRaisesRegex(ValueError, "framework or polymer"):
            cif.make_molecules_whole(chain)


class SlabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            cls.crystal = cif.read_cif(write_cif_text(benzene_cif(), tmp))

    def test_miller_basis_properties(self):
        cell = cellpar_to_cell([6.1, 7.3, 8.2, 81, 95, 103])
        for hkl in [(1, 0, 0), (0, 1, 1), (1, -1, 2), (2, 1, 3), (3, 2, -1)]:
            P = slabs.miller_basis(cell, hkl)
            self.assertEqual(round(np.linalg.det(P)), 1)
            self.assertEqual(P[0] @ hkl, 0)
            self.assertEqual(P[1] @ hkl, 0)
            self.assertEqual(P[2] @ hkl, 1)
            uv = P[:2] @ cell
            area = np.linalg.norm(np.cross(*uv))
            self.assertAlmostEqual(np.linalg.det(cell) / area, slabs.d_spacing(cell, hkl), places=8)

    def test_slab_keeps_molecules_and_stoichiometry(self):
        ref = intramolecular_signatures(self.crystal.atoms)[0]
        for hkl in [(0, 0, 1), (1, 1, 0), (1, 0, -1), (2, 1, 1)]:
            for term in slabs.terminations(self.crystal, hkl)[:2]:
                s = slabs.build_slab(self.crystal, hkl, layers=3, termination=term, min_lengths=12)
                self.assertEqual(s.n_molecules, 4 * 3 * round(np.linalg.det(s.inplane)))
                self.assertEqual(s.composition, {"C6H6": s.n_molecules})
                self.assertTrue(all(sig == ref for sig in intramolecular_signatures(s.atoms)))
                self.assertGreaterEqual(np.linalg.norm(s.atoms.cell[0]), 12 - 1e-6)
                self.assertGreaterEqual(np.linalg.norm(s.atoms.cell[1]), 12 - 1e-6)
                self.assertTrue(np.allclose(s.atoms.cell[2, :2], 0) and np.allclose(s.atoms.cell[:2, 2], 0))
                # layers: COM heights increase with the layer index and stay inside the slab
                z = s.atoms.positions[:, 2]
                self.assertGreater(z.min(), 0)
                self.assertLess(z.max(), s.atoms.cell[2, 2])
                self.assertEqual(sorted(set(s.atoms.arrays["layer"])), [0, 1, 2])
                d = periodic_pairs(s.atoms.positions, s.atoms.cell.array, s.atoms.pbc, 1.5)[3]
                self.assertEqual(len(d) // 2, s.n_molecules * 12)        # only the C-C and C-H bonds

    def test_layers_hold_their_molecules(self):
        # Molecule 0 moved onto the origin: its COM height is 0 up to round-off, the case
        # (inversion centres, e.g. anthracene) where np.mod(-1e-17, 1) = 1 put it a layer too high.
        atoms = self.crystal.atoms.copy()
        atoms.positions -= self.crystal.centers_of_mass[0]
        shifted = cif.crystal_from_atoms(atoms)
        for crystal in (self.crystal, shifted):
            for hkl in [(0, 0, 1), (1, 0, 0), (0, 1, 1), (1, 1, -1)]:
                bulk = slabs.orient(crystal, hkl)
                self.assertTrue(np.all((bulk.com_heights >= 0) & (bulk.com_heights < 1)))
                for term in slabs.terminations(bulk):
                    s = slabs.build_slab(crystal, hkl, layers=3, termination=term)
                    a = s.atoms
                    m, mol, layer = a.get_masses(), a.arrays["mol_id"], a.arrays["layer"]
                    z = np.array([m[mol == k] @ a.positions[mol == k, 2] / m[mol == k].sum() for k in range(s.n_molecules)])
                    lay = np.array([layer[mol == k][0] for k in range(s.n_molecules)])
                    # COMs of layer k lie within one d_hkl band above the band of layer k - 1
                    bottom = z[lay == 0].min()
                    band = np.floor((z - bottom) / s.d_spacing + 1e-6)
                    self.assertTrue(np.array_equal(band, lay), (hkl, term.index, band, lay))

    def test_thickness_and_size_limits(self):
        s = slabs.build_slab(self.crystal, (0, 1, 0), min_thickness=20)
        self.assertGreaterEqual(s.thickness, 20)
        self.assertLess(s.thickness - s.d_spacing, 20)
        with self.assertRaisesRegex(ValueError, "max_atoms"):
            slabs.build_slab(self.crystal, (0, 1, 0), layers=4, max_atoms=100)

    def test_flip(self):
        s = slabs.build_slab(self.crystal, (1, 1, 0), layers=2)
        f = slabs.flip_slab(s)
        self.assertEqual(f.hkl, (-1, -1, 0))
        self.assertGreater(np.linalg.det(f.atoms.cell.array), 0)
        self.assertEqual(intramolecular_signatures(f.atoms), intramolecular_signatures(s.atoms))

    def test_bfdh_extinctions(self):
        faces = {f["hkl"]: f for f in morphology.bfdh(self.crystal, 1)}
        self.assertEqual(faces[(0, 1, 0)]["multiple"], 2)     # 2_1 along b: 0k0, k odd absent
        self.assertEqual(faces[(0, 0, 1)]["multiple"], 2)     # c glide: h0l, l odd absent
        self.assertEqual(faces[(1, 0, 0)]["multiple"], 1)
        self.assertAlmostEqual(sum(f["area_fraction"] for f in faces.values()), 1.0, places=6)


class InterfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            cls.crystal = cif.read_cif(write_cif_text(benzene_cif(), tmp))
        cls.slab = slabs.build_slab(cls.crystal, (0, 0, 1), layers=2)

    def test_self_match_is_strain_free(self):
        best = interfaces.match_lattices(self.slab, self.slab, max_area=200)[0]
        self.assertAlmostEqual(best.area, self.slab.area, places=6)
        self.assertLess(best.max_strain, 1e-9)

    def test_strained_match_and_rigid_interface(self):
        other = slabs.build_slab(self.crystal, (0, 0, 1), layers=2)
        other.atoms.set_cell(other.atoms.cell.array * [[1.02], [1.02], [1]], scale_atoms=False)
        match = interfaces.match_lattices(self.slab, other, max_area=200, max_length_tol=0.05)[0]
        self.assertAlmostEqual(match.max_strain, abs(1 / 1.02 - 1), places=6)
        it = interfaces.build_interface(self.slab, other, match, gap=2.5, vacuum=10)
        a, b = it.arrays["slab"] == 0, it.arrays["slab"] == 1
        self.assertAlmostEqual(it.positions[b, 2].min() - it.positions[a, 2].max(), 2.5, places=6)
        self.assertEqual(intramolecular_signatures(it[b]), intramolecular_signatures(other.atoms))
        v = interfaces.set_collision_velocities(it, 1000.0, temperature_K=300, seed=3)
        m = it.get_masses()
        from ase import units
        vz = [(m[s] @ v[s, 2]) / m[s].sum() * units.fs * 1e5 for s in (a, b)]
        self.assertAlmostEqual(vz[0], 500.0, places=6)
        self.assertAlmostEqual(vz[1], -500.0, places=6)


    def test_strained_and_unstrained_interfaces(self):
        other = slabs.build_slab(self.crystal, (0, 0, 1), layers=2)
        other.atoms.set_cell(other.atoms.cell.array * [[1.02], [1.01], [1]], scale_atoms=True)
        match = interfaces.match_lattices(self.slab, other, max_area=200, max_length_tol=0.05)[0]
        B0 = slabs.repeat_inplane(other.atoms, match.matrix_b)

        def coms(atoms):
            mol, w = atoms.arrays["mol_id"], atoms.get_masses()
            return np.array([w[mol == k] @ atoms.positions[mol == k] / w[mol == k].sum() for k in np.unique(mol)])

        # strained (all strain in B): B's centre-of-mass spacing changes, its molecules do not
        it = interfaces.build_interface(self.slab, other, match, strain_fraction=1.0)
        self.assertTrue(it.info["strained"])
        self.assertGreater(np.abs(np.linalg.eigvalsh(it.info["strain_b"])).max(), 0.005)
        b = it[it.arrays["slab"] == 1]
        self.assertGreater(abs(pdist(coms(b)[:, :2]).mean() / pdist(coms(B0)[:, :2]).mean() - 1), 1e-3)
        self.assertEqual(intramolecular_signatures(b), intramolecular_signatures(B0))

        # unstrained: A's cell, B only rotated, every B molecule a lattice translate (of A's cell) of its
        # rotated original, and the seam equals A's cell vectors minus B's own rotated ones
        un = interfaces.build_interface(self.slab, other, match, strain_fraction=None)
        self.assertFalse(un.info["strained"])
        np.testing.assert_allclose(un.info["strain_a"], 0, atol=1e-12)
        np.testing.assert_allclose(un.info["strain_b"], 0, atol=1e-12)
        a_cell = slabs.repeat_inplane(self.slab.atoms, match.matrix_a).cell.array[:2, :2]
        np.testing.assert_allclose(un.cell.array[:2, :2], a_cell, atol=1e-9)
        _, R, _ = interfaces.deformation(B0.cell.array[:2, :2], a_cell)
        rotated = coms(B0)[:, :2] @ R.T
        shift = coms(un[un.arrays["slab"] == 1])[:, :2] - rotated
        frac = shift @ np.linalg.inv(a_cell)
        np.testing.assert_allclose(frac, np.round(frac), atol=1e-6)
        expected = np.linalg.norm(a_cell - B0.cell.array[:2, :2] @ R.T, axis=1)
        np.testing.assert_allclose(un.info["seam_misfit_A"], expected, atol=1e-9)
        self.assertGreater(min(un.info["seam_misfit_A"]), 0.01)
        self.assertEqual(intramolecular_signatures(un[un.arrays["slab"] == 1]), intramolecular_signatures(B0))
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            interfaces.build_interface(self.slab, other, match, strain_fraction=1.5)


    def test_repeat_keeps_strain_and_scales_cell(self):
        other = slabs.build_slab(self.crystal, (0, 0, 1), layers=2)
        other.atoms.set_cell(other.atoms.cell.array * [[1.02], [1.01], [1]], scale_atoms=True)
        match = interfaces.match_lattices(self.slab, other, max_area=200, max_length_tol=0.05)[0]
        one = interfaces.build_interface(self.slab, other, match, strain_fraction=0.5)
        two = interfaces.build_interface(self.slab, other, match, strain_fraction=0.5, repeat=(2, 1))
        self.assertEqual(len(two), 2 * len(one))
        np.testing.assert_allclose(two.cell.array[0, :2], 2 * one.cell.array[0, :2], atol=1e-9)
        np.testing.assert_allclose(two.cell.array[1, :2], one.cell.array[1, :2], atol=1e-9)
        np.testing.assert_allclose(two.info["strain_b"], one.info["strain_b"], atol=1e-12)
        seam1 = interfaces.build_interface(self.slab, other, match, strain_fraction=None).info["seam_misfit_A"]
        seam2 = interfaces.build_interface(self.slab, other, match, strain_fraction=None,
                                           repeat=2).info["seam_misfit_A"]
        np.testing.assert_allclose(seam2, 2 * np.asarray(seam1), rtol=1e-9)
        with self.assertRaisesRegex(ValueError, "repeat"):
            interfaces.build_interface(self.slab, other, match, repeat=0)

    def test_registry_shift_moves_only_b(self):
        other = slabs.build_slab(self.crystal, (0, 0, 1), layers=2)
        other.atoms.set_cell(other.atoms.cell.array * [[1.02], [1.01], [1]], scale_atoms=True)
        match = interfaces.match_lattices(self.slab, other, max_area=200, max_length_tol=0.05)[0]
        base = interfaces.build_interface(self.slab, other, match, strain_fraction=0.5)
        moved = interfaces.build_interface(self.slab, other, match, strain_fraction=0.5, shift=(0.25, 0.4))
        a = base.arrays["slab"] == 0
        np.testing.assert_allclose(moved.positions[a], base.positions[a], atol=1e-9)        # A untouched
        cell2 = base.cell.array[:2, :2]

        def coms(atoms, sel):
            mol, w = atoms.arrays["mol_id"], atoms.get_masses()
            return np.array([w[mol == k] @ atoms.positions[mol == k] / w[mol == k].sum()
                             for k in np.unique(mol[sel])])
        d = coms(moved, ~a)[:, :2] - coms(base, ~a)[:, :2] - np.array([0.25, 0.4]) @ cell2
        frac = d @ np.linalg.inv(cell2)                     # every B molecule moved by the shift, mod the cell
        np.testing.assert_allclose(frac, np.round(frac), atol=1e-6)
        np.testing.assert_allclose(moved.positions[~a, 2], base.positions[~a, 2], atol=1e-9)
        self.assertEqual(moved.info["registry_shift"], [0.25, 0.4])
        self.assertEqual(intramolecular_signatures(moved[~a]), intramolecular_signatures(base[~a]))

    def test_interface_options_predict_real_builds(self):
        # second crystal: the same benzene cell stretched 3 %, so the two faces need a coincident cell
        stretched = cif.crystal_from_atoms(self.crystal.atoms.copy())
        stretched.atoms.set_cell(stretched.atoms.cell.array * 1.03, scale_atoms=True)
        stretched = cif.crystal_from_atoms(stretched.atoms)
        opts = interfaces.interface_options(self.crystal, (0, 0, 1), stretched, (0, 0, 1), thicknesses=(8.0, (8.0, 14.0)),
                                            repeats=((1, 1), (2, 1)), max_area=600, max_strain=0.05,
                                            max_length_tol=0.06, max_angle_tol=0.06)
        self.assertTrue(opts)
        self.assertEqual([o.n_atoms for o in opts], sorted(o.n_atoms for o in opts))
        self.assertTrue(all(o.max_strain <= 0.05 for o in opts))
        for o in (opts[0], opts[-1]):
            built = o.build(strain_fraction=0.5)
            self.assertEqual(len(built), o.n_atoms)
            np.testing.assert_allclose(np.linalg.norm(built.cell.array[:2, :2], axis=1),
                                       o.cell_lengths, rtol=0.06)
            seam = o.build(strain_fraction=None).info["seam_misfit_A"]
            np.testing.assert_allclose(seam, o.seam_misfit, atol=1e-6)
        capped = interfaces.interface_options(self.crystal, (0, 0, 1), stretched, (0, 0, 1), thicknesses=(8.0,),
                                              max_area=600, max_strain=0.05, max_length_tol=0.06, max_angle_tol=0.06,
                                              max_atoms=opts[0].n_atoms)
        self.assertTrue(all(o.n_atoms <= opts[0].n_atoms for o in capped))


class AlignmentTests(unittest.TestCase):
    """Diels-Alder contact alignment on a hand-built two-molecule contact with a known answer."""

    @staticmethod
    def flat(smiles, kind):
        from ase import Atoms
        from MartiniFuncs.chemistry.anthracene_ma.sites import anhydride_sites, anthracene_sites
        from MartiniFuncs.structure.graph import build_bond_graph
        from MartiniFuncs.structure.molecules import atoms_from_smiles
        m = atoms_from_smiles(smiles)
        g = build_bond_graph(m, periodic=False, index_array=None)
        els = dict(enumerate(m.get_chemical_symbols()))
        ids = list(range(len(m)))
        pair = anthracene_sites(g, els, ids)[0] if kind == "ant" else anhydride_sites(g, els, ids)[0]
        x = m.positions - m.positions.mean(axis=0)
        normal = np.linalg.svd(x)[2][2]
        axis = x[pair[1]] - x[pair[0]]
        axis -= (axis @ normal) * normal
        e1 = axis / np.linalg.norm(axis)
        frame = np.array([e1, np.cross(normal, e1), normal])     # reacting axis -> x, molecular plane -> xy
        return Atoms(m.get_chemical_symbols(), positions=x @ frame.T)

    def contact(self, ma_angle_deg):
        ant = self.flat("c1ccc2cc3ccccc3cc2c1", "ant")
        ma = self.flat("O=C1OC(=O)C=C1", "ma")
        c, s_ = np.cos(np.radians(ma_angle_deg)), np.sin(np.radians(ma_angle_deg))
        ma.positions = ma.positions @ np.array([[c, s_, 0], [-s_, c, 0], [0, 0, 1]])
        ant.positions += [4.0, 5.0, 10.0]
        ma.positions += [10.0, 9.0, 14.0]
        both = ant + ma
        both.set_cell([18.0, 15.0, 30.0])
        both.pbc = (True, True, False)
        both.arrays["mol_id"] = np.array([0] * len(ant) + [1] * len(ma))
        both.arrays["slab"] = np.array([0] * len(ant) + [1] * len(ma))
        both.arrays["layer"] = np.zeros(len(both), int)
        return both

    def test_aligned_contact_lines_up_at_the_right_shift(self):
        from MartiniFuncs.chemistry.anthracene_ma import contact
        it = self.contact(0.0)
        here = contact.alignment(it)
        self.assertEqual((here["n_sites"], here["orientation_compatible"], here["lined_up"]), (1, 1, 0))
        best = contact.best_registry(it, grid=60)
        self.assertEqual(best["lined_up"], 1)
        # the C=C midpoint must move onto the C9/C10 midpoint: (4 - 10) / 18 and (5 - 9) / 15, mod 1
        want = np.array([(4 - 10) / 18 % 1, (5 - 9) / 15 % 1])
        d = np.array(best["shift"]) - want
        d -= np.round(d)
        self.assertLess(np.abs(d * [18, 15]).max(), 1.5)
        moved = contact.alignment(it, shift=best["shift"])
        self.assertEqual(moved["lined_up"], 1)
        self.assertLess(moved["mean_offset"], 1.5)

    def test_crossed_contact_never_lines_up(self):
        from MartiniFuncs.chemistry.anthracene_ma import contact
        it = self.contact(80.0)
        best = contact.best_registry(it, grid=60)
        self.assertEqual((best["orientation_compatible"], best["lined_up"]), (0, 0))
        scored = contact.contact_alignment(it, grid=40)
        self.assertEqual(scored["lined_up_best"], 0)
        self.assertLess(scored["score"], 0.01)


class ScorerTests(unittest.TestCase):
    def test_interface_options_scorer_sort_keep_and_callable_shift(self):
        with tempfile.TemporaryDirectory() as tmp:
            crystal = cif.read_cif(write_cif_text(benzene_cif(), tmp))
        stretched = cif.crystal_from_atoms(crystal.atoms.copy())
        stretched.atoms.set_cell(stretched.atoms.cell.array * 1.03, scale_atoms=True)
        stretched = cif.crystal_from_atoms(stretched.atoms)
        calls = []

        def scorer(it):
            calls.append(len(it))
            return {"score": -float(np.linalg.det(it.cell.array[:2, :2])), "area": float(np.linalg.det(it.cell.array[:2, :2]))}

        kw = dict(thicknesses=(8.0,), repeats=((1, 1), (2, 1)), max_area=600, max_strain=0.05,
                  max_length_tol=0.06, max_angle_tol=0.06, all_cells=True)
        opts = interfaces.interface_options(crystal, (0, 0, 1), stretched, (0, 0, 1), scorer=scorer, sort="score", **kw)
        self.assertTrue(opts and all("score" in o.scores for o in opts))
        scores = [o.scores["score"] for o in opts]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(2 * len(calls), len(opts))                  # once per coincident cell: 2 repeats x 1 thickness
        cut = sorted({o.scores["area"] for o in opts})[0]
        kept = interfaces.interface_options(crystal, (0, 0, 1), stretched, (0, 0, 1), scorer=scorer,
                                            keep=lambda sc: sc["area"] <= cut + 1e-6, **kw)
        self.assertTrue(kept and all(o.scores["area"] <= cut + 1e-6 for o in kept))
        built = opts[0].build(strain_fraction=0.5, shift=lambda it: (0.25, 0.4))
        self.assertEqual(built.info["registry_shift"], [0.25, 0.4])
        with self.assertRaisesRegex(ValueError, "sort"):
            interfaces.interface_options(crystal, (0, 0, 1), stretched, (0, 0, 1), sort="size", **kw)


class MechanicsTests(unittest.TestCase):
    @staticmethod
    def isotropic(E=10.0, nu=0.3):
        lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
        C = np.zeros((6, 6))
        C[:3, :3] = lam
        C[np.arange(3), np.arange(3)] = lam + 2 * mu
        C[np.arange(3, 6), np.arange(3, 6)] = mu
        return C

    def test_point_group_average(self):
        from ase.build import bulk
        from MartiniFuncs.crystals import mechanics
        cu = bulk("Cu", "fcc", a=3.6, cubic=True)
        ops = mechanics.point_group_rotations(cu)
        self.assertEqual(len(ops), 48)
        rng = np.random.default_rng(3)
        A = rng.normal(size=(6, 6))
        C = A @ A.T + 6 * np.eye(6)                      # arbitrary, positive definite, no symmetry
        Cs = mechanics.symmetrize_stiffness(C, cu)
        for R in ops:                                    # invariant under every operation
            np.testing.assert_allclose(mechanics.rotate_stiffness(Cs, R), Cs, atol=1e-9)
        self.assertAlmostEqual(Cs[0, 0], Cs[1, 1], places=9)   # cubic form
        self.assertAlmostEqual(Cs[0, 0], Cs[2, 2], places=9)
        self.assertAlmostEqual(Cs[3, 3], Cs[5, 5], places=9)
        self.assertAlmostEqual(Cs[0, 1], Cs[1, 2], places=9)
        self.assertAlmostEqual(Cs[0, 3], 0.0, places=9)
        iso = self.isotropic()                           # an isotropic tensor is left unchanged
        np.testing.assert_allclose(mechanics.symmetrize_stiffness(iso, cu), iso, atol=1e-9)

    def test_isotropic_moduli_and_directions(self):
        from MartiniFuncs.crystals import mechanics
        E, nu = 10.0, 0.3
        C = self.isotropic(E, nu)
        m = mechanics.moduli(C)
        for tag in ("voigt", "reuss", "hill"):
            self.assertAlmostEqual(m[f"youngs_modulus_{tag}"], E, places=8)
            self.assertAlmostEqual(m[f"poisson_ratio_{tag}"], nu, places=8)
        self.assertAlmostEqual(m["bulk_modulus_hill"], E / (3 * (1 - 2 * nu)), places=8)
        self.assertAlmostEqual(m["universal_anisotropy"], 0.0, places=8)
        rng = np.random.default_rng(1)
        for _ in range(5):
            n = rng.normal(size=3)
            m_ = np.cross(n, rng.normal(size=3))
            self.assertAlmostEqual(mechanics.directional_youngs(C, n), E, places=8)
            self.assertAlmostEqual(mechanics.shear_modulus(C, n, m_), E / (2 * (1 + nu)), places=8)
            self.assertAlmostEqual(mechanics.poisson_ratio(C, n, m_), nu, places=8)
            self.assertAlmostEqual(mechanics.linear_compressibility(C, n), (1 - 2 * nu) / E, places=10)
        Q = mechanics.inplane_stiffness(C)
        np.testing.assert_allclose(Q, E / (1 - nu ** 2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]]), atol=1e-10)
        self.assertAlmostEqual(mechanics.biaxial_modulus(Q), E / (1 - nu), places=8)

    def test_rotation_is_consistent(self):
        from MartiniFuncs.crystals import mechanics
        rng = np.random.default_rng(2)
        A = rng.normal(size=(6, 6))
        C = A @ A.T + 6 * np.eye(6)                      # a generic stable anisotropic stiffness
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        R = q * np.sign(np.linalg.det(q))
        Cr = mechanics.rotate_stiffness(C, R)
        np.testing.assert_allclose(mechanics.rotate_stiffness(Cr, R.T), C, atol=1e-9)
        n = rng.normal(size=3)
        self.assertAlmostEqual(mechanics.directional_youngs(C, n), mechanics.directional_youngs(Cr, R @ n), places=8)
        # (Voigt eigenvalues are not rotation invariant with engineering shear; positive-definiteness is)
        self.assertEqual(np.linalg.eigvalsh(Cr).min() > 0, np.linalg.eigvalsh(C).min() > 0)

    def test_free_face_strain_energy_matches_a_direct_calculation(self):
        """End to end, exactly at second order: bulk C -> slab frame -> free-face in-plane stiffness Q.

        The bulk crystal is rotated into the (1 0 1) slab frame, strained in plane by eps, and its
        energy minimised over the three out-of-plane strains (faces free: sigma_zz = sigma_yz =
        sigma_xz = 0); clamped ions, so the result must equal 1/2 e.Q.e times the volume.
        """
        from scipy.optimize import minimize
        from MartiniFuncs.crystals import mechanics
        with tempfile.TemporaryDirectory() as tmp:
            crystal = cif.read_cif(write_cif_text(benzene_cif(), tmp))
        calc = ToyMolecularCalculator()
        # a stress-free reference: under residual stress sigma_0 the energy curvature and the
        # stress-strain slope differ by terms of order sigma_0 / C
        crystal, _ = bulk.relax_bulk(crystal, calc, fmax=5e-3, steps=3000, symmetrize=False)
        el = bulk.elastic_constants(crystal, calc, deltas=(0.001,), relax=False)
        self.assertLess(el["asymmetry"], 0.01)
        slab = slabs.build_slab(crystal, (1, 0, 1), layers=1)
        R = mechanics.slab_rotation(crystal, slab)
        base = crystal.atoms.copy()
        base.positions = base.positions @ R.T
        base.set_cell(base.cell.array @ R.T, scale_atoms=False)

        def energy(eps2, x):
            F = np.eye(3)
            F[:2, :2] += eps2
            F[2, 2] += x[0]
            F[1, 2] = F[2, 1] = x[1] / 2
            F[0, 2] = F[2, 0] = x[2] / 2
            a = base.copy()
            a.set_cell(a.cell.array @ F, scale_atoms=True)
            a.calc = calc
            return a.get_potential_energy()

        def relaxed_energy(eps2):
            return minimize(lambda x: energy(eps2, x), np.zeros(3), method="Nelder-Mead",
                            options={"xatol": 1e-7, "fatol": 1e-10, "maxiter": 4000}).fun

        eps = np.array([[0.002, 0.0008], [0.0008, -0.0012]])
        direct = (relaxed_energy(eps) + relaxed_energy(-eps) - 2 * relaxed_energy(0 * eps)) / 2
        Q = mechanics.inplane_stiffness(mechanics.rotate_stiffness(el["C_GPa"], R))
        pred = mechanics.strain_energy_density(Q, eps) * base.get_volume() * 1e-30 / 1.602176634e-19
        self.assertGreater(direct, 0)
        self.assertLess(abs(direct - pred) / pred, 0.05, (direct, pred))
        # and clamping the faces instead (no out-of-plane relaxation) must cost more
        clamped = (energy(eps, np.zeros(3)) + energy(-eps, np.zeros(3)) - 2 * energy(0 * eps, np.zeros(3))) / 2
        self.assertGreater(clamped, direct)


class PropertyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            cls.crystal = cif.read_cif(write_cif_text(benzene_cif(), tmp))
        cls.calc = ToyMolecularCalculator()

    def test_toy_stress_matches_finite_differences(self):
        atoms = self.crystal.atoms.copy()
        atoms.calc = self.calc
        from ase.calculators.fd import calculate_numerical_forces, calculate_numerical_stress
        np.testing.assert_allclose(atoms.get_stress(), calculate_numerical_stress(atoms, eps=1e-5), atol=1e-6)
        np.testing.assert_allclose(atoms.get_forces(), calculate_numerical_forces(atoms, eps=1e-5), atol=1e-6)

    def test_gas_reference_carries_no_charge_or_spin_by_default(self):
        # UMA reads atoms.info charge/spin; the crystal has none, so the gas molecule must not either
        mol, _ = bulk.relax_molecule(self.crystal.molecule(0), self.calc, fmax=0.1, steps=20)
        self.assertNotIn("spin", mol.info)
        self.assertNotIn("charge", mol.info)
        mol, _ = bulk.relax_molecule(self.crystal.molecule(0), self.calc, fmax=0.1, steps=20, charge=0, spin=1)
        self.assertEqual((mol.info["charge"], mol.info["spin"]), (0, 1))

    def test_lattice_energy_bookkeeping(self):
        result = bulk.lattice_energy(self.crystal, crystal_energy=-4.0, gas_energies={"C6H6": 0.5})
        self.assertAlmostEqual(result["lattice_energy_eV"], -1.5)
        self.assertAlmostEqual(result["lattice_energy_kJ_mol"], -1.5 * 96.4853, places=2)

    def test_relax_and_surface_energy(self):
        relaxed, info = bulk.relax_bulk(self.crystal, self.calc, fmax=0.02, steps=300, symmetrize=False)
        self.assertEqual(relaxed.n_molecules, 4)
        slab = slabs.build_slab(relaxed, (0, 0, 1), layers=2)
        r = surfaces.surface_energy(slab, self.calc, info["energy_per_molecule"], relax=False, crystal=relaxed)
        self.assertGreater(r["gamma_J_m2"], 0)

    def test_attachment_energies_and_growth_shape(self):
        relaxed, info = bulk.relax_bulk(self.crystal, self.calc, fmax=0.02, steps=300, symmetrize=False)
        e_bulk = info["energy_per_molecule"]
        gas = bulk.relax_molecule(relaxed.molecule(0), self.calc)[1]
        latt = bulk.lattice_energy(relaxed, info["energy"], {"C6H6": gas})["lattice_energy_eV"]
        faces = [(0, 0, 1), (0, 1, 0), (1, 0, 0)]
        rows = surfaces.attachment_energies(relaxed, self.calc, e_bulk, faces, lattice_energy=latt)
        self.assertEqual({r["hkl"] for r in rows}, set(faces))
        for r in rows:
            # attaching a slice releases energy, but never more than the lattice energy
            self.assertLess(r["attachment_energy_eV"], 0)
            self.assertGreater(r["attachment_energy_eV"], latt)
            self.assertAlmostEqual(r["slice_energy_eV"] + r["attachment_energy_eV"], latt, places=10)
            self.assertGreater(r["gamma_slice_J_m2"], 0)
            # E_att = e_bulk - e_slice, checked against a one-layer slab directly
            piece = slabs.build_slab(relaxed, r["hkl"], layers=1, termination=r["termination"])
            a = piece.atoms.copy(); a.calc = self.calc
            self.assertAlmostEqual(r["e_slice"], a.get_potential_energy() / piece.n_molecules, places=8)
        shape = morphology.attachment_energy_shape(relaxed, rows)
        self.assertAlmostEqual(sum(shape["area_fractions"].values()), 1.0, places=6)
        for h, r in shape["chosen"].items():     # the most strongly bound slice of each face is used
            self.assertEqual(abs(r["attachment_energy_eV"]),
                             min(abs(q["attachment_energy_eV"]) for q in rows if q["hkl"] == h))

    def test_molecule_removal_energy(self):
        relaxed, info = bulk.relax_bulk(self.crystal, self.calc, fmax=0.05, steps=200, symmetrize=False)
        gas = bulk.relax_molecule(relaxed.molecule(0), self.calc)[1]
        latt = bulk.lattice_energy(relaxed, info["energy"], {"C6H6": gas})["lattice_energy_eV"]
        slab = slabs.build_slab(relaxed, (0, 0, 1), layers=3, min_lengths=12)
        r = surfaces.molecule_removal_energy(slab, self.calc, {"C6H6": gas}, relax=True, fmax=0.1, steps=100,
                                             lattice_energy=latt)
        # the removed molecule is the outermost one and leaves one molecule's worth of atoms behind
        self.assertEqual(r["molecule"], surfaces.surface_molecule(slab))
        self.assertEqual(len(r["vacancy_atoms"]), len(slab.atoms) - 12)
        # pulling a molecule out of a bound surface costs energy, less than from the bulk (2 |E_latt|)
        self.assertGreater(r["vertical_eV"], 0)
        self.assertGreater(r["adiabatic_eV"], 0)
        self.assertGreater(r["vertical_relaxed_eV"], 0)
        self.assertLess(r["vertical_over_lattice"], 2.0)
        self.assertEqual(len(r["slab_atoms"]), len(slab.atoms))
        # vertical = intermolecular binding: E(vacancy) + E(frozen) - E(slab), checked directly
        a = slab.atoms.copy(); a.calc = self.calc
        gone = a.arrays["mol_id"] == r["molecule"]
        v = a[~gone]; v.calc = self.calc
        m = a[gone]; m.set_cell(None); m.pbc = False; del m.arrays["mol_id"]; del m.arrays["layer"]; m.calc = self.calc
        self.assertAlmostEqual(r["vertical_eV"], v.get_potential_energy() + m.get_potential_energy()
                               - a.get_potential_energy(), places=8)
        # the same check for the vertical energy on the relaxed slab that the function returns
        rs = r["slab_atoms"].copy(); rs.calc = self.calc
        rv = rs[~gone]; rv.calc = self.calc
        rm = rs[gone]; rm.set_cell(None); rm.pbc = False; del rm.arrays["mol_id"]; del rm.arrays["layer"]; rm.calc = self.calc
        self.assertAlmostEqual(r["vertical_relaxed_eV"], rv.get_potential_energy() + rm.get_potential_energy()
                               - rs.get_potential_energy(), places=6)
        with self.assertWarnsRegex(UserWarning, "periodic images"):
            surfaces.molecule_removal_energy(slabs.build_slab(relaxed, (0, 0, 1), layers=2), self.calc, gas,
                                             relax=False)

    def test_surface_sites_and_per_site_removal(self):
        relaxed, info = bulk.relax_bulk(self.crystal, self.calc, fmax=0.05, steps=200, symmetrize=False)
        gas = bulk.relax_molecule(relaxed.molecule(0), self.calc)[1]
        slab = slabs.build_slab(relaxed, (0, 0, 1), layers=3, min_lengths=12)
        n_cells = round(abs(np.linalg.det(slab.inplane)))
        sites = surfaces.surface_sites(slab, depth=3.0)
        self.assertGreaterEqual(len(sites), 1)
        # every site holds one copy per primitive surface cell, and no molecule is in two sites
        self.assertTrue(all(len(s["members"]) == n_cells for s in sites))
        members = [m for s in sites for m in s["members"]]
        self.assertEqual(len(members), len(set(members)))
        self.assertEqual(sites[0]["atom_depth"], 0.0)            # the outermost atom belongs to site 0
        # a deeper criterion can only add sites
        self.assertGreaterEqual(len(surfaces.surface_sites(slab, depth=6.0)), len(sites))
        out = surfaces.site_removal_energies(slab, self.calc, {"C6H6": gas}, relax=True, fmax=0.1, steps=60)
        self.assertEqual(len(out["sites"]), len(sites))
        self.assertTrue(all(r["vertical_eV"] > 0 and r["adiabatic_eV"] > 0 for r in out["sites"]))
        self.assertEqual(set(out["vacancies"]), {s["site"] for s in sites})
        # site 0 by the single-molecule function (same representative) gives the same vertical energy
        single = surfaces.molecule_removal_energy(slab, self.calc, gas, molecule=sites[0]["molecule"], relax=False)
        self.assertAlmostEqual(single["vertical_eV"], out["sites"][0]["vertical_eV"], places=8)

    def test_workflow_end_to_end(self):
        from MartiniFuncs.crystals.workflow import run_crystal_workflow
        with tempfile.TemporaryDirectory() as tmp:
            path = write_cif_text(benzene_cif(), tmp)
            results = run_crystal_workflow(path, self.calc, Path(tmp) / "out", faces=[(1, 0, 0), (0, 1, 0), (0, 0, 1)],
                                           n_terminations=1,
                                           layers=2, min_lengths=None, bulk_fmax=0.05, bulk_stress_tol=None, slab_fmax=0.1,
                                           compute_eos=False, symmetrize=False, log=lambda *a: None)
            saved = json.loads((Path(tmp) / "out" / "results.json").read_text())
            self.assertEqual(len(saved["surfaces"]), 3)
            self.assertAlmostEqual(sum(results["wulff"]["area_fractions"].values()), 1.0, places=6)
            self.assertTrue((Path(tmp) / "out" / "bulk_relaxed.cif").exists())
            self.assertNotIn("removal", saved)
            # two face families cannot close a Wulff shape: reported, not raised
            partial = run_crystal_workflow(path, self.calc, Path(tmp) / "out2", faces=[(0, 1, 0), (0, 0, 1)],
                                           n_terminations=1, layers=2, min_lengths=None, bulk_fmax=0.05,
                                           bulk_stress_tol=None, slab_fmax=0.1, compute_eos=False, symmetrize=False, log=lambda *a: None)
            self.assertIn("error", partial["wulff"])


class AmorphousTests(unittest.TestCase):
    @staticmethod
    def templates():
        from ase.build import molecule
        return [molecule("C6H6"), molecule("CH4")]

    def test_packing_keeps_molecules_apart_and_whole(self):
        from MartiniFuncs.crystals import amorphous as am
        t = self.templates()
        blob = am.pack_blob(t, [6, 4], seed=3, density_g_cm3=0.3, min_distance=2.0, names=["benzene", "methane"])
        box = am.pack_box(t, [6, 4], seed=3, density_g_cm3=0.3, min_distance=2.0, names=["benzene", "methane"])
        for a in (blob, box):
            mol = a.arrays["mol_id"]
            self.assertEqual(len(np.unique(mol)), 10)
            self.assertEqual(len(a), 6 * 12 + 4 * 5)
            self.assertEqual(sorted(set(a.arrays["species"])), ["benzene", "methane"])
            d = a.get_all_distances(mic=bool(a.pbc.any()))
            inter = mol[:, None] != mol[None, :]
            self.assertGreaterEqual(d[inter].min(), 2.0 - 1e-9)
            for m in np.unique(mol):                    # bonded geometry unchanged (whole molecules)
                idx = mol == m
                self.assertLess(a[idx].get_all_distances().max(), 5.5)   # benzene para H-H is 5.0 A
        com = blob.get_center_of_mass()
        self.assertLess(np.linalg.norm(blob.positions - com, axis=1).max(), blob.info["sphere_radius"] + 5)

    def test_exposure_isolated_and_buried(self):
        from ase.build import molecule
        from MartiniFuncs.crystals import amorphous as am
        iso = am.isolated_sasa(molecule("CH4"))
        self.assertGreater(iso, 50)
        a = am.pack_box([molecule("CH4")], [27], seed=1, density_g_cm3=0.3, min_distance=2.2, names=["methane"])
        exp = am.molecule_exposure(a, isolated={"methane": iso})
        fr = np.array([r["fraction"] for r in exp.values()])
        self.assertTrue(np.all((fr >= 0) & (fr <= 1 + 1e-9)))
        self.assertLess(fr.mean(), 0.9)                    # neighbours cover part of each molecule
        b = am.pack_blob([molecule("CH4")], [1], seed=0, names=["methane"])
        self.assertAlmostEqual(am.molecule_exposure(b, isolated={"methane": iso})[0]["fraction"], 1.0, delta=0.01)   # point sampling: rotation changes the area by ~0.1 %

    def test_melt_quench_runs_for_blob_and_box(self):
        from ase.calculators.emt import EMT
        from MartiniFuncs.crystals import amorphous as am
        t = self.templates()
        blob = am.pack_blob(t, [2, 2], seed=0, density_g_cm3=0.3, names=["benzene", "methane"])
        out, info = am.melt_quench(blob, EMT(), t_high=300, heat_ps=0.005, hold_ps=0.005, cool_ps=0.005,
                                   fmax=0.5, steps=20, every_ps=0.005)
        self.assertFalse(info["periodic"])
        self.assertEqual(len(out), len(blob))
        np.testing.assert_allclose(out.get_masses(), blob.get_masses())     # deuterated MD masses restored
        self.assertTrue(len(info["md"]) >= 3)
        box = am.pack_box(t, [2, 2], seed=0, density_g_cm3=0.3, names=["benzene", "methane"])
        out2, info2 = am.melt_quench(box, EMT(), t_high=300, heat_ps=0.005, hold_ps=0.005, cool_ps=0.005,
                                     fmax=0.5, steps=20, every_ps=0.005)
        self.assertTrue(info2["periodic"])
        out3, info3 = am.melt_quench(box, EMT(), t_high=300, heat_ps=0.005, hold_ps=0.005, cool_ps=0.005,
                                     fmax=0.5, steps=20, every_ps=0.005, hot_pressure_bar=1000.0)
        p = [row["P_target_bar"] for row in info3["md"]]
        self.assertAlmostEqual(p[0], 1000.0)                  # held while hot ...
        self.assertAlmostEqual(p[-1], 1.0)                    # ... lowered to 1 bar by the end of cooling
        self.assertIn("density_g_cm3", info2)
        slab = am.amorphous_slab(out2, vacuum=10.0)
        self.assertAlmostEqual(slab.cell.lengths()[2], out2.cell.lengths()[2] + 10.0, places=6)
        z = slab.positions[:, 2]
        self.assertTrue(z.min() > 0 and z.max() < slab.cell.lengths()[2])

    def test_box_packing_loosens_when_too_dense(self):
        from MartiniFuncs.crystals import amorphous as am
        t = self.templates()
        box = am.pack_box(t, [6, 4], seed=3, density_g_cm3=1.2, min_distance=2.0, names=["benzene", "methane"])
        self.assertGreater(box.info["expansions"], 0)
        self.assertLess(box.info["packing_density"], 1.2)
        self.assertEqual(len(np.unique(box.arrays["mol_id"])), 10)

    def test_melt_quench_checkpoint_resume(self):
        import tempfile
        from pathlib import Path
        from ase.calculators.emt import EMT
        from MartiniFuncs.crystals import amorphous as am
        t = self.templates()
        box = am.pack_box(t, [2, 2], seed=0, density_g_cm3=0.3, names=["benzene", "methane"])
        kw = dict(t_high=300, heat_ps=0.004, hold_ps=0.004, cool_ps=0.004, fmax=0.5, steps=5, every_ps=0.002,
                  hot_pressure_bar=1000.0)
        with tempfile.TemporaryDirectory() as d:
            ck = Path(d) / "md.npz"
            full, info_full = am.melt_quench(box, EMT(), checkpoint=ck, **kw)
            self.assertTrue(ck.exists())
            self.assertNotIn("md_resumed_at_step", info_full)
            with np.load(ck) as f:
                self.assertEqual(int(f["step"]), int(f["total"]))
            ck.unlink()
            calls = []

            def log(msg):                            # stop after the 4th MD report, as a time limit would
                if msg.startswith("MD "):
                    calls.append(msg)
                    if len(calls) == 4:
                        raise KeyboardInterrupt
            with self.assertRaises(KeyboardInterrupt):
                am.melt_quench(box, EMT(), checkpoint=ck, log=log, **kw)
            with np.load(ck) as f:
                self.assertEqual(int(f["step"]), 8)       # 4 reports x 2 fs
            out, info = am.melt_quench(box, EMT(), checkpoint=ck, **kw)
            self.assertEqual(info["md_resumed_at_step"], 8)
            self.assertEqual([r["t_ps"] for r in info["md"]], [r["t_ps"] for r in info_full["md"]])
            self.assertEqual(len(out), len(box))

    def test_pull_off_energy_bookkeeping(self):
        from ase.calculators.emt import EMT
        from MartiniFuncs.crystals import amorphous as am
        t = self.templates()
        a = am.pack_blob(t, [2, 2], seed=2, density_g_cm3=0.4, names=["benzene", "methane"])
        calc = EMT()
        gas = {}
        for m in t:
            mm = m.copy()
            mm.calc = calc
            gas[mm.get_chemical_formula(mode="hill")] = float(mm.get_potential_energy())
        rows = am.pull_off_energies(a, calc, gas, [0], free_radius=0.0, fmax=0.5, steps=5)
        r = rows[0]
        mol = a.arrays["mol_id"]
        e = lambda x: (lambda y: (setattr(y, "calc", calc), float(y.get_potential_energy()))[1])(x.copy())
        frozen = a[mol == 0].copy()
        frozen.arrays.pop("mol_id")
        frozen.arrays.pop("species")
        e0, rest, mf = e(a), e(a[mol != 0]), e(frozen)
        self.assertAlmostEqual(r["vertical_eV"], rest + mf - e0, places=8)
        self.assertEqual(r["n_free_molecules"], 0)                # free_radius 0: nothing relaxes
        self.assertAlmostEqual(r["adiabatic_eV"], rest + gas[r["formula"]] - e0, places=8)
        self.assertAlmostEqual(r["max_displacement_A"], 0.0, places=10)
        # reinsertion: with nothing else free, the molecule goes back into an unchanged hole, so the reinserted
        # intact energy is the original's (or lower, after the molecule's own relaxation), and the reference
        # adiabatic energy is taken against the lower of the two
        self.assertIn("reinserted_energy_eV", r)
        self.assertLessEqual(r["basin_shift_eV"], 1e-6)
        self.assertGreater(r["reinsert_min_distance_start_A"], 1.6)
        if r["reinsert_ok"]:
            self.assertAlmostEqual(r["adiabatic_reinserted_eV"], rest + gas[r["formula"]] - min(e0, r["reinserted_energy_eV"]), places=8)
        r2 = am.pull_off_energies(a, calc, gas, [0], free_radius=0.0, fmax=0.5, steps=5, reinsert=False)[0]
        self.assertNotIn("reinserted_energy_eV", r2)


if __name__ == "__main__":
    unittest.main()
