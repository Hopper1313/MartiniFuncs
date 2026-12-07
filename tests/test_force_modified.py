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
