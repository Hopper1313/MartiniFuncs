"""MartiniFuncs.reactions: reference mapping, pair input, charge/spin proxy and cmcc force bookkeeping.

ASE's EMT calculator stands in for UMA. The internal-force tests need cmcc-reactions
(the external/cmcc-reactions submodule, installed or on PYTHONPATH) with
Psience/McUtils; they are skipped otherwise.
"""
import importlib.util
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT

from MartiniFuncs.chemistry.anthracene_ma.build import reference_structure
from MartiniFuncs.reactions.force_modified import ChargeSpinProxy, pair_input
from MartiniFuncs.reactions.mapping import map_reference

HAS_CMCC = importlib.util.find_spec("cmcc_reactions") is not None and importlib.util.find_spec("Psience") is not None


def exported(atoms, forces, permutation):
    """A decomposed export of atoms (pair_role kept) in shuffled row order, with environment_forces."""
    out = Atoms(np.asarray(atoms.get_chemical_symbols())[permutation].tolist(), positions=atoms.positions[permutation])
    out.new_array("pair_role", np.asarray(atoms.arrays["pair_role"])[permutation])
    out.new_array("environment_forces", forces[permutation])
    return out


class Recorder(Calculator):
    """Records atoms.info of each call; zero energy and forces."""
    implemented_properties = ["energy", "forces"]
    seen = []

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        Recorder.seen.append(dict(atoms.info))
        self.results = {"energy": 0.0, "forces": np.zeros((len(atoms), 3))}


class MappingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ts = reference_structure("transition_state")
        cls.complex = reference_structure("reactant_complex")
        cls.labels = ("ANT", "MA")

    def test_reference_onto_shuffled_pair(self):
        permutation = np.random.default_rng(5).permutation(len(self.complex))
        pair = exported(self.complex, np.zeros((len(self.complex), 3)), permutation)
        order, rmsd = map_reference(pair, self.ts, role_labels=self.labels)
        assert_array_equal(permutation[order], np.arange(len(self.complex)))
        self.assertLess(rmsd, 0.5)

    def test_symmetry_choice_is_the_best_superposition(self):
        # The TS onto itself: of the symmetry-equivalent matchings the identity fits exactly.
        order, rmsd = map_reference(self.ts, self.ts, role_labels=self.labels)
        self.assertLess(rmsd, 1e-6)
        assert_array_equal(order, np.arange(len(self.ts)))

    def test_mismatched_members_are_rejected(self):
        wrong = self.complex.copy()
        roles = np.asarray(wrong.arrays["pair_role"]).copy()
        roles[np.flatnonzero(roles == "ANT")[0]] = "MA"
        wrong.arrays["pair_role"] = roles
        with self.assertRaisesRegex(ValueError, "atoms in the pair"):
            map_reference(wrong, self.ts, role_labels=self.labels)

    def test_pair_input_reorders_symbols_positions_and_forces(self):
        permutation = np.random.default_rng(11).permutation(len(self.complex))
        forces = np.random.default_rng(2).normal(size=(len(self.complex), 3))
        pair = pair_input(exported(self.complex, forces, permutation), self.ts, role_labels=self.labels)
        self.assertEqual(pair.atoms.get_chemical_symbols(), self.ts.get_chemical_symbols())
        assert_allclose(pair.atoms.positions, self.complex.positions)
        assert_allclose(pair.external_forces, forces)
        assert_array_equal(permutation[pair.rows], np.arange(len(self.complex)))

    def test_pair_input_needs_the_decomposition(self):
        structure = self.complex.copy()
        with self.assertRaisesRegex(ValueError, "environment_forces"):
            pair_input(structure, self.ts, role_labels=self.labels)


class ProxyTests(unittest.TestCase):
    def test_charge_and_spin_always_reach_the_calculator(self):
        Recorder.seen = []
        atoms = Atoms("H2O", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
        atoms.calc = ChargeSpinProxy(Recorder(), charge=-1, spin=2)
        atoms.get_forces()
        self.assertEqual((Recorder.seen[-1]["charge"], Recorder.seen[-1]["spin"]), (-1, 2))
        self.assertNotIn("charge", atoms.info)          # the caller's atoms are not modified

    def test_float32_model_forces_come_back_as_float64(self):
        from ase.constraints import FixBondLengths

        class Float32EMT(EMT):
            def calculate(self, *args, **kwargs):
                super().calculate(*args, **kwargs)
                self.results["forces"] = self.results["forces"].astype(np.float32)

        atoms = Atoms("CCOH", positions=[[0, 0, 0], [1.5, 0, 0], [0, 1.4, 0], [2.0, 1.0, 0.3]])
        atoms.calc = ChargeSpinProxy(Float32EMT())
        self.assertEqual(atoms.get_forces().dtype, np.float64)
        atoms.set_constraint(FixBondLengths([(1, 3)]))
        atoms.get_forces()                              # converges (float32 forces made FixBondLengths fail)

    def test_constraints_are_applied_once_by_the_caller(self):
        from ase.constraints import FixAtoms, FixBondLengths
        atoms = Atoms("CCOH", positions=[[0, 0, 0], [1.5, 0, 0], [0, 1.4, 0], [2.0, 1.0, 0.3]])
        atoms.calc = EMT()
        raw = atoms.get_forces()
        atoms.calc = ChargeSpinProxy(EMT())
        atoms.set_constraint([FixAtoms(indices=[0]), FixBondLengths([(1, 3)])])
        assert_allclose(atoms.get_forces(apply_constraint=False), raw, atol=1e-12)   # the proxy gives raw forces
        constrained = atoms.get_forces()
        assert_allclose(constrained[0], 0.0, atol=1e-12)
        bond = atoms.positions[3] - atoms.positions[1]
        m = atoms.get_masses()
        self.assertAlmostEqual(float((constrained[3] / m[3] - constrained[1] / m[1]) @ bond), 0.0, places=8)


@unittest.skipUnless(HAS_CMCC, "cmcc-reactions / Psience not importable")
class InternalForceTests(unittest.TestCase):
    """F_ext as generalized forces on the pair's internal coordinates, and cmcc applying them."""

    @classmethod
    def setUpClass(cls):
        from MartiniFuncs.reactions.force_modified import InternalForce, pair_internal_coordinates
        cls.ts = reference_structure("transition_state")
        complex_ = reference_structure("reactant_complex")
        cls.forces = np.random.default_rng(4).normal(scale=0.1, size=(len(complex_), 3))   # net force and torque
        cls.pair = pair_input(exported(complex_, cls.forces, np.arange(len(complex_))), cls.ts,
                              role_labels=("ANT", "MA"))
        cls.specs = pair_internal_coordinates(cls.ts, role_labels=("ANT", "MA"))
        cls.force = InternalForce.from_cartesian(cls.specs, cls.pair.atoms.positions, cls.pair.external_forces)

    def projected(self, positions, forces):
        from cmcc_reactions.optimal_directions import cartesian_transrot_projector
        masses = self.pair.atoms.get_masses()
        return (cartesian_transrot_projector(positions, masses) @ forces.ravel()).reshape(-1, 3)

    def test_coordinates_span_the_internal_space(self):
        from MartiniFuncs.reactions.force_modified import internal_values_and_derivatives
        _, bt = internal_values_and_derivatives(self.pair.atoms.positions, self.specs)
        self.assertEqual(np.linalg.matrix_rank(bt, tol=1e-6), 3 * len(self.ts) - 6)
        self.assertIn((6, 5), self.specs)              # a forming bond of the reference TS

    def test_derivatives_match_finite_differences_of_the_values(self):
        from MartiniFuncs.reactions.force_modified import internal_values_and_derivatives
        x = self.ts.positions
        _, bt = internal_values_and_derivatives(x, self.specs)
        for k in range(0, x.size, 7):
            step = np.zeros(x.size)
            step[k] = 1e-6
            plus, _ = internal_values_and_derivatives(x + step.reshape(-1, 3), self.specs)
            minus, _ = internal_values_and_derivatives(x - step.reshape(-1, 3), self.specs)
            delta = (plus - minus + np.pi) % (2 * np.pi) - np.pi      # dihedrals wrap at 0 / 2 pi
            assert_allclose(delta / 2e-6, bt[k], atol=1e-5, err_msg=f"coordinate x_{k}")

    def test_cartesian_force_is_f_ext_without_net_force_and_torque(self):
        x = self.pair.atoms.positions
        assert_allclose(self.force.cartesian(x), self.projected(x, self.forces), atol=1e-10)

    def test_force_turns_with_the_molecule(self):
        from scipy.spatial.transform import Rotation
        x = self.ts.positions
        base = self.force.cartesian(x)
        for seed in range(3):
            rotation = Rotation.random(random_state=seed).as_matrix()
            assert_allclose(self.force.cartesian(x @ rotation.T + 3.0), base @ rotation.T, atol=1e-10)

    def test_work_is_the_line_integral_of_the_applied_force(self):
        start, end = self.pair.atoms.positions, self.ts.positions
        path = np.linspace(0, 1, 401)
        integrand = [np.sum(self.force.cartesian(start + t * (end - start)) * (end - start)) for t in path]
        self.assertAlmostEqual(self.force.work(start, end), np.trapezoid(integrand, path), places=5)

    def test_cmcc_applies_the_force_unchanged(self):
        from cmcc_reactions.optimal_directions import ForceOptimizer
        from MartiniFuncs.reactions.force_modified import _units, cmcc_evaluator, psience_molecule
        bohr, hartree = _units()
        evaluator = cmcc_evaluator(self.ts.get_chemical_symbols(), EMT())
        optimizer = ForceOptimizer(psience_molecule(self.pair.atoms, evaluator), psience_molecule(self.ts, evaluator),
                                   reembed=True, precompute_modes=False,
                                   transition_state_hessian=np.eye(3 * len(self.ts)))
        function, _ = optimizer.mode_force_function(
            0, magnitude=hartree / bohr,
            displacements=lambda _ref, c: self.force.cartesian(np.reshape(c, (-1, 3)) / bohr).reshape(1, -1),
            reembed_displacements=False, remove_transrot=False, remove_orientation=False)
        coords = np.asarray(optimizer.rs.coords)
        applied = -np.asarray(function(coords.ravel(), np.zeros(coords.size))).reshape(-1, 3) / (hartree / bohr)
        assert_allclose(applied, self.force.cartesian(coords / bohr), atol=1e-10)


@unittest.skipUnless(HAS_CMCC, "cmcc-reactions / Psience not importable")
class FragmentShearProjectorTests(unittest.TestCase):
    """Of the two fragments' rigid motions only the squeeze survives; forces within each fragment are kept."""

    @classmethod
    def setUpClass(cls):
        from MartiniFuncs.reactions.force_modified import fragment_shear_projector
        complex_ = reference_structure("reactant_complex")
        roles = np.asarray(complex_.arrays["pair_role"]).astype(str)
        cls.x, cls.m = complex_.positions, complex_.get_masses()
        cls.a, cls.b = np.flatnonzero(roles == "ANT"), np.flatnonzero(roles == "MA")
        cls.forces = np.random.default_rng(7).normal(scale=0.3, size=(len(complex_), 3))
        cls.projector = fragment_shear_projector(cls.x, cls.m, cls.a, cls.b)
        cls.projected = (cls.projector @ cls.forces.ravel()).reshape(-1, 3)
        ca = (cls.m[cls.a, None] * cls.x[cls.a]).sum(0) / cls.m[cls.a].sum()
        cb = (cls.m[cls.b, None] * cls.x[cls.b]).sum(0) / cls.m[cls.b].sum()
        cls.centres = {"a": ca, "b": cb}
        cls.axis = (cb - ca) / np.linalg.norm(cb - ca)

    def squeeze(self, forces):
        ma, mb = self.m[self.a].sum(), self.m[self.b].sum()
        return float(self.axis @ (ma * forces[self.b].sum(0) - mb * forces[self.a].sum(0)) / (ma + mb))

    def test_no_net_force_or_torque(self):
        centre = (self.m[:, None] * self.x).sum(0) / self.m.sum()
        assert_allclose(self.projected.sum(0), 0, atol=1e-10)
        assert_allclose(np.cross(self.x - centre, self.projected).sum(0), 0, atol=1e-10)

    def test_no_shear_or_torque_on_either_fragment(self):
        for key, rows in (("a", self.a), ("b", self.b)):
            net = self.projected[rows].sum(0)
            assert_allclose(net - (net @ self.axis) * self.axis, 0, atol=1e-10, err_msg=f"shear on {key}")
            torque = np.cross(self.x[rows] - self.centres[key], self.projected[rows]).sum(0)
            assert_allclose(torque, 0, atol=1e-10, err_msg=f"torque on {key}")

    def test_squeeze_is_kept(self):
        self.assertAlmostEqual(self.squeeze(self.projected), self.squeeze(self.forces), places=10)
        self.assertGreater(abs(self.squeeze(self.forces)), 1e-3)

    def test_vibrations_within_each_fragment_keep_their_force(self):
        from MartiniFuncs.reactions.force_modified import _whole_rigid_displacements
        w = np.repeat(self.m, 3)
        rng = np.random.default_rng(11)
        for rows in (self.a, self.b):
            rigid = np.zeros((self.x.size, 6))
            block = _whole_rigid_displacements(self.x[rows], self.m[rows])
            idx = (3 * rows[:, None] + np.arange(3)).ravel()
            rigid[idx] = block
            v = np.zeros(self.x.size)
            v[idx] = rng.normal(size=idx.size)
            v -= rigid @ np.linalg.solve(rigid.T @ (w[:, None] * rigid), rigid.T @ (w * v))    # pure vibration
            self.assertAlmostEqual(v @ self.projected.ravel(), v @ self.forces.ravel(), places=10)

    def projected_force(self):
        from MartiniFuncs.reactions.force_modified import (InternalForce, ProjectedInternalForce,
                                                           pair_internal_coordinates)
        specs = pair_internal_coordinates(reference_structure("transition_state"), role_labels=("ANT", "MA"))
        return ProjectedInternalForce(InternalForce.from_cartesian(specs, self.x, self.projected), self.m, self.a,
                                      self.b)

    def test_reprojected_force_has_no_shear_at_other_geometries(self):
        force = self.projected_force()
        x = reference_structure("transition_state").positions         # far from where f_q was fitted
        f = force.cartesian(x)
        centre = (self.m[:, None] * x).sum(0) / self.m.sum()
        assert_allclose(f.sum(0), 0, atol=1e-10)
        assert_allclose(np.cross(x - centre, f).sum(0), 0, atol=1e-10)
        ca = (self.m[self.a, None] * x[self.a]).sum(0) / self.m[self.a].sum()
        cb = (self.m[self.b, None] * x[self.b]).sum(0) / self.m[self.b].sum()
        axis = (cb - ca) / np.linalg.norm(cb - ca)
        for rows, c in ((self.a, ca), (self.b, cb)):
            net = f[rows].sum(0)
            assert_allclose(net - (net @ axis) * axis, 0, atol=1e-10)
            assert_allclose(np.cross(x[rows] - c, f[rows]).sum(0), 0, atol=1e-10)
        unprojected = force.base.cartesian(x)                        # the constant f_q alone does shear here
        net = unprojected[self.b].sum(0)
        self.assertGreater(np.linalg.norm(net - (net @ axis) * axis), 1e-3)

    def test_reprojected_force_turns_with_the_molecule(self):
        from scipy.spatial.transform import Rotation
        force = self.projected_force()
        x = reference_structure("transition_state").positions
        rotation = Rotation.random(random_state=3).as_matrix()
        assert_allclose(force.cartesian(x @ rotation.T + 2.0), force.cartesian(x) @ rotation.T, atol=1e-10)

    def test_reprojected_force_is_the_fitted_force_where_it_was_fitted(self):
        assert_allclose(self.projected_force().cartesian(self.x), self.projected, atol=1e-9)

    def test_work_is_unchanged_by_moving_an_end_point_rigidly(self):
        from scipy.spatial.transform import Rotation
        force = self.projected_force()
        ts = reference_structure("transition_state").positions
        turned = ts @ Rotation.random(random_state=5).as_matrix().T + 3.0
        self.assertAlmostEqual(force.work(self.x, ts), force.work(self.x, turned), places=8)

    def test_batched_derivatives_equal_mcutils(self):
        from MartiniFuncs.reactions.force_modified import (batched_values_and_derivatives,
                                                           internal_values_and_derivatives, pair_internal_coordinates)
        ts = reference_structure("transition_state")
        specs = pair_internal_coordinates(ts, role_labels=("ANT", "MA"))
        noisy = ts.positions + np.random.default_rng(0).normal(scale=0.1, size=ts.positions.shape)
        x = np.array([ts.positions, noisy, self.x])
        for k, (q, bt) in enumerate(zip(*batched_values_and_derivatives(x, specs))):
            expected_q, expected_bt = internal_values_and_derivatives(x[k], specs)
            assert_allclose(np.cos(q - expected_q), 1.0, atol=1e-12)       # dihedrals up to 2 pi
            assert_allclose(bt, expected_bt, atol=1e-10)

    def test_work_is_the_line_integral_along_the_body_path(self):
        from MartiniFuncs.reactions.force_modified import _aligned, body_path, path_work
        force = self.projected_force()
        ts, _ = _aligned(reference_structure("transition_state").positions, self.x, self.m)
        path = body_path(self.x, ts, self.m, self.a, self.b, force.path_points)
        self.assertAlmostEqual(force.work(self.x, ts), path_work([force.cartesian(x) for x in path], path), places=9)

    def test_work_reverses_with_the_path(self):
        force = self.projected_force()
        ts = reference_structure("transition_state").positions
        self.assertAlmostEqual(force.work(self.x, ts), -force.work(ts, self.x), places=8)

    def test_internal_force_reproduces_the_projected_force(self):
        from MartiniFuncs.reactions.force_modified import InternalForce, pair_internal_coordinates
        ts = reference_structure("transition_state")
        specs = pair_internal_coordinates(ts, role_labels=("ANT", "MA"))
        force = InternalForce.from_cartesian(specs, self.x, self.projected)
        assert_allclose(force.cartesian(self.x), self.projected, atol=1e-9)


class BodyPathTests(unittest.TestCase):
    """On the path for the work, each molecule turns and slides as a body."""

    def setUp(self):
        from scipy.spatial.transform import Rotation
        ts = reference_structure("transition_state")
        roles = np.asarray(ts.arrays["pair_role"]).astype(str)
        self.a, self.b = np.flatnonzero(roles == "ANT"), np.flatnonzero(roles == "MA")
        self.start, self.m = ts.positions.copy(), ts.get_masses()
        self.end = self.start.copy()
        c = self.m[self.b] @ self.start[self.b] / self.m[self.b].sum()
        turn = Rotation.from_rotvec(np.radians(170) * np.array([0.0, 0.6, 0.8]))
        self.end[self.b] = turn.apply(self.start[self.b] - c) + c + [0.0, 0.5, 1.0]

    def path(self, points=21):
        from MartiniFuncs.reactions.force_modified import body_path
        return body_path(self.start, self.end, self.m, self.a, self.b, points)

    def test_ends_are_exact(self):
        path = self.path()
        assert_allclose(path[0], self.start, atol=1e-10)
        assert_allclose(path[-1], self.end, atol=1e-10)

    def test_a_turning_molecule_keeps_its_shape(self):
        def shape(x):
            return np.linalg.norm(x[self.b][:, None] - x[self.b][None], axis=-1)
        for x in self.path():
            assert_allclose(shape(x), shape(self.start), atol=1e-9)
        halfway = 0.5 * (self.start + self.end)                       # the straight-line path squashes it
        self.assertGreater(np.abs(shape(halfway) - shape(self.start)).max(), 1.0)

    def test_centres_move_on_straight_lines(self):
        w = self.m[self.b] / self.m[self.b].sum()
        centres = np.array([w @ x[self.b] for x in self.path(5)])
        assert_allclose(np.diff(centres, axis=0), np.tile([0.0, 0.125, 0.25], (4, 1)), atol=1e-10)

    def test_shape_changes_are_blended_in(self):
        self.end[self.a] = self.start[self.a] * [1.02, 1.0, 1.0]
        path = self.path(3)
        d = [np.linalg.norm(x[self.a[0]] - x[self.a[5]]) for x in path]
        self.assertTrue(min(d[0], d[2]) - 1e-9 <= d[1] <= max(d[0], d[2]) + 1e-9)

    def test_work_of_a_gradient_is_the_energy_difference(self):
        from MartiniFuncs.reactions.force_modified import path_work
        centre = self.start.mean(0)
        path = self.path(401)
        work = path_work([-(x - centre) for x in path], path)          # F = -grad of |x - centre|^2 / 2
        expected = 0.5 * (((self.start - centre) ** 2).sum() - ((self.end - centre) ** 2).sum())
        self.assertAlmostEqual(work, expected, places=6)


class RemappedPairTests(unittest.TestCase):
    def setUp(self):
        self.ts = reference_structure("transition_state")
        self.forces = np.random.default_rng(2).normal(size=(len(self.ts), 3))
        decomposed = exported(self.ts, self.forces, np.random.default_rng(1).permutation(len(self.ts)))
        self.pair = pair_input(decomposed, self.ts, role_labels=("ANT", "MA"))

    def flipped(self):
        """The pair and a reactant labelled by a wrong symmetry-equivalent matching of MA."""
        from MartiniFuncs.reactions.force_modified import PairInput
        from MartiniFuncs.reactions.mapping import _bond_graph, _matchings
        rows = np.flatnonzero(np.asarray(self.ts.arrays["pair_role"]).astype(str) == "MA")
        symbols = np.asarray(self.ts.get_chemical_symbols())
        graph = _bond_graph(symbols[rows], self.ts.positions[rows], 1.3)
        swap = next(m for m in _matchings(graph, graph) if m != list(range(len(rows))))
        order = np.arange(len(self.ts))
        order[rows] = rows[swap]
        reactant = self.ts.copy()
        reactant.positions = self.ts.positions[order]
        atoms = self.pair.atoms[order]
        return PairInput(atoms, self.pair.external_forces[order], self.pair.rows[order], 0.0), reactant

    def test_a_fitting_label_is_left_alone(self):
        from MartiniFuncs.reactions.force_modified import remapped_pair
        self.assertIsNone(remapped_pair(self.pair, self.ts, self.ts, role_labels=("ANT", "MA")))

    def test_a_flipped_label_is_corrected(self):
        from MartiniFuncs.reactions.force_modified import remapped_pair
        pair, reactant = self.flipped()
        fixed = remapped_pair(pair, reactant, self.ts, role_labels=("ANT", "MA"))
        assert_array_equal(fixed.rows, self.pair.rows)
        assert_allclose(fixed.atoms.positions, self.pair.atoms.positions)
        assert_allclose(fixed.external_forces, self.pair.external_forces)

    def test_a_separated_pair_is_left_alone(self):
        from MartiniFuncs.reactions.force_modified import remapped_pair
        pair, reactant = self.flipped()
        reactant.positions[np.asarray(self.ts.arrays["pair_role"]).astype(str) == "MA"] += 20.0
        self.assertIsNone(remapped_pair(pair, reactant, self.ts, role_labels=("ANT", "MA")))


@unittest.skipUnless(HAS_CMCC, "cmcc-reactions / Psience not importable")
class TransitionStateCheckTests(unittest.TestCase):
    """Force-modified Hessian and the one-imaginary-mode / concerted-bond-formation test."""

    @classmethod
    def setUpClass(cls):
        from MartiniFuncs.reactions.force_modified import InternalForce, pair_internal_coordinates
        cls.ts = reference_structure("transition_state")
        cls.specs = pair_internal_coordinates(cls.ts, role_labels=("ANT", "MA"))
        forces = np.random.default_rng(8).normal(scale=0.1, size=(len(cls.ts), 3))
        cls.force = InternalForce.from_cartesian(cls.specs, cls.ts.positions, forces)
        cls.zero = cls.force.scaled(0.0)

    def test_forming_bonds_are_the_shortest_intermolecular_distances(self):
        from MartiniFuncs.reactions.force_modified import forming_bonds
        bonds = forming_bonds(self.ts, role_labels=("ANT", "MA"))
        self.assertEqual({tuple(sorted(b)) for b in bonds}, {(5, 6), (13, 20)})
        for i, j in bonds:
            self.assertLess(self.ts.get_distance(i, j), 2.3)

    def test_hessian_is_the_derivative_of_model_plus_applied_force(self):
        from MartiniFuncs.reactions.force_modified import force_modified_hessian
        symbols = self.ts.get_chemical_symbols()
        x = reference_structure("reactant_complex").positions
        matrix, _ = force_modified_hessian(symbols, x, EMT(), self.force, step=1e-4)

        def total(positions):
            atoms = Atoms(symbols, positions=positions)
            atoms.calc = EMT()
            return (atoms.get_forces() + self.force.cartesian(positions)).ravel()

        for k in range(0, x.size, 11):
            shift = np.zeros(x.size)
            shift[k] = 1e-4
            column = -(total(x + shift.reshape(-1, 3)) - total(x - shift.reshape(-1, 3))) / 2e-4
            assert_allclose(matrix[:, k], column, atol=2e-3 * np.abs(column).max())

    def classify(self, pattern, extra_negative=False):
        """check_transition_state with a constructed model Hessian whose softest mode is pattern."""
        from unittest.mock import patch
        from MartiniFuncs.optimize import engine
        from MartiniFuncs.reactions.force_modified import check_transition_state
        x, masses = self.ts.positions, self.ts.get_masses()
        root = np.repeat(np.sqrt(masses), 3)
        weighted = [(pattern * np.sqrt(masses)[:, None]).ravel()]
        if extra_negative:
            other = np.zeros_like(x)
            other[0], other[1] = (1, 0, 0), (-1, 0, 0)
            weighted.append((other * np.sqrt(masses)[:, None]).ravel())
        basis, _ = np.linalg.qr(np.array(weighted).T)
        h_weighted = 0.5 * np.eye(x.size)
        for k in range(basis.shape[1]):
            h_weighted -= (0.5 + 0.2 * (k + 1)) * np.outer(basis[:, k], basis[:, k])
        model = h_weighted * np.outer(root, root)
        with patch.object(engine, "hessian", return_value=(model, {"method": "test"})):
            return check_transition_state(self.ts.get_chemical_symbols(), x, None, self.zero, ((6, 5), (13, 20)))

    def bond_pattern(self, signs):
        x = self.ts.positions
        pattern = np.zeros_like(x)
        for (i, j), sign in zip(((6, 5), (13, 20)), signs):
            unit = (x[i] - x[j]) / np.linalg.norm(x[i] - x[j])
            pattern[i] -= sign * unit
            pattern[j] += sign * unit
        return pattern

    def test_concerted_single_imaginary_mode_is_valid(self):
        check = self.classify(self.bond_pattern((1, 1)))
        self.assertEqual(check.n_imaginary, 1)
        self.assertTrue(check.valid)
        self.assertEqual(np.sign(check.projections[0]), np.sign(check.projections[1]))

    def test_opposite_bond_motion_is_not_valid(self):
        check = self.classify(self.bond_pattern((1, -1)))
        self.assertEqual(check.n_imaginary, 1)
        self.assertFalse(check.valid)

    def test_two_imaginary_modes_are_not_valid(self):
        check = self.classify(self.bond_pattern((1, 1)), extra_negative=True)
        self.assertEqual(check.n_imaginary, 2)
        self.assertFalse(check.valid)


if __name__ == "__main__":
    unittest.main()
